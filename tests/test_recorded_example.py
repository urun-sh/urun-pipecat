#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deterministic end-to-end fixture for the recorded example.

The recorded example is a full three-service voice pipeline, so its test
runs the whole pipeline — transport, VAD, STT session, LLM context with a
tool, TTS streaming, interruption — against local fakes of uRun's three
lanes, all under the hub's wire rules:

- the realtime transcription fake from ``test_stt_service.py`` (scripted
  utterances, one per commit);
- an HTTP fake here serving both ``/v1/chat/completions`` (SSE, one
  scripted completion per request, reusing the encoding from
  ``test_llm_service.py``) and ``/v1/audio/speech`` (chunked PCM, one
  scripted reply per request), so one base URL targets it like a real
  deployment;
- a deterministic VAD: the recording encodes utterances as loud tones
  separated by digital silence, and any chunk whose peak amplitude
  crosses the threshold is speech.

The scenario scripts a two-turn conversation whose second utterance lands
while the first answer is still playing: the interruption must cut the
first answer mid-speech, exactly as it would through a live transport.

A separate live seam (``URUN_E2E_DEV=1``) runs the identical example flow
against a real deployment — never in CI, and only when explicitly
requested, since it dials the endpoint and can incur charges.
"""

import json
import math
import os
import struct
from dataclasses import dataclass

import pytest
from aiohttp import web
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame
from pipecat.tests.utils import run_test

# tests/ sits on sys.path under pytest (no __init__.py), so the sibling
# modules' fakes are importable directly.
from test_llm_service import CompletionScript, ToolCall, _sse
from test_stt_service import FakeUrunRealtimeServer
from urun_pipecat import DEFAULT_URUN_STT_MODEL, UrunTTSService
from urun_pipecat.examples import recorded
from urun_pipecat.examples.config import ExampleConfig

TEST_KEY = "urun_sk_test"
REASONING = "The user asked about Paris weather."


@dataclass
class SpeechReply:
    """One scripted TTS reply: its length, and a distinct byte pattern so
    the recorded output can attribute played audio to the right reply."""

    seconds: float
    marker: int


class ThresholdVAD(VADAnalyzer):
    """A deterministic VAD: a chunk whose peak amplitude crosses the
    threshold is speech. No model is involved, so turn boundaries land at
    fixed times in the recording."""

    def __init__(self, *, threshold: int = 1000, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def num_frames_required(self) -> int:
        # One 20 ms window of mono PCM16: the chunks the recorded example
        # feeds the pipeline, so each analysis covers exactly one chunk.
        return recorded.CHUNK_SAMPLES

    def voice_confidence(self, buffer: bytes) -> float:
        count = len(buffer) // 2
        if count == 0:
            return 0.0
        samples = struct.unpack_from(f"<{count}h", buffer)
        return 1.0 if max(abs(s) for s in samples) >= self.threshold else 0.0


def _sine(seconds: float, *, amplitude: int = 12000, frequency: int = 220) -> bytes:
    """A loud tone standing in for speech: far above the VAD threshold."""
    rate = recorded.SAMPLE_RATE
    samples = (
        int(amplitude * math.sin(2 * math.pi * frequency * i / rate))
        for i in range(int(seconds * rate))
    )
    return b"".join(struct.pack("<h", s) for s in samples)


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(seconds * recorded.SAMPLE_RATE)


class CascadeServer:
    """A local fake of a uRun deployment's two HTTP lanes.

    One port serves both ``/v1/chat/completions`` (SSE, one scripted
    completion per request) and ``/v1/audio/speech`` (chunked PCM16, one
    scripted reply per request), so a single ``ExampleConfig.base_url``
    targets it exactly like the real thing. The wrong bearer key is
    refused with the lane's 401 envelope, like the hosted endpoint.
    """

    def __init__(self, *, api_key: str):
        self.api_key = api_key
        self.llm_requests: list[dict] = []
        self.tts_requests: list[dict] = []
        self.scripts: list[CompletionScript] = []
        self.replies: list[SpeechReply] = []
        self._runner: web.AppRunner | None = None
        self._port = 0

    async def start(self) -> "CascadeServer":
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._chat)
        app.router.add_post("/v1/audio/speech", self._speech)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self._port = self._runner.addresses[0][1]
        return self

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}/v1"

    async def close(self) -> None:
        if self._runner:
            await self._runner.cleanup()

    async def _refuse_wrong_key(self, request) -> web.Response | None:
        if request.headers.get("Authorization") != f"Bearer {self.api_key}":
            return web.json_response(
                {
                    "error": {
                        "message": "Invalid API key provided.",
                        "type": "invalid_request_error",
                    }
                },
                status=401,
            )
        return None

    async def _chat(self, request: web.Request) -> web.Response:
        refused = await self._refuse_wrong_key(request)
        if refused:
            return refused
        self.llm_requests.append(await request.json())
        script = self.scripts.pop(0)
        return web.Response(body=_sse(*script.payloads()), content_type="text/event-stream")

    async def _speech(self, request: web.Request) -> web.StreamResponse:
        refused = await self._refuse_wrong_key(request)
        if refused:
            return refused
        self.tts_requests.append(await request.json())
        reply = self.replies.pop(0)
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        # Stream like the hosted lane: 20 ms chunks of the 24 kHz speech,
        # the client emits one audio frame per chunk.
        chunk_len = int(recorded.SAMPLE_RATE * 0.02) * 2
        remaining = int(reply.seconds * recorded.SAMPLE_RATE * 2)
        while remaining:
            n = min(chunk_len, remaining)
            await response.write(bytes([reply.marker]) * n)
            remaining -= n
        await response.write_eof()
        return response


@dataclass
class CascadeFixture:
    """The assembled scripted deployment, for the tests below."""

    config: ExampleConfig
    server: CascadeServer
    stt: FakeUrunRealtimeServer

    @property
    def base_url(self) -> str:
        return self.server.base_url

    @property
    def llm_requests(self) -> list[dict]:
        return self.server.llm_requests

    @property
    def tts_requests(self) -> list[dict]:
        return self.server.tts_requests

    @property
    def stt_url(self) -> str:
        return self.stt.url

    @property
    def stt_commits(self) -> int:
        return self.stt.commits


@pytest.fixture
async def cascade():
    """A scripted two-turn conversation across all three lanes.

    - Turn 1: "What's the weather in Paris?" — the LLM reasons, calls the
      weather tool, then answers; the answer is 3 s of speech.
    - Turn 2: "What about London?" arrives while that answer is still
      playing and must interrupt it; the second answer is 2 s.
    """
    stt = await FakeUrunRealtimeServer(model=DEFAULT_URUN_STT_MODEL, api_key=TEST_KEY).start()
    stt.utterances = [
        (["What's the", " weather in", " Paris?"], "What's the weather in Paris?"),
        (["What about", " London?"], "What about London?"),
    ]

    server = await CascadeServer(api_key=TEST_KEY).start()
    server.scripts.extend(
        [
            CompletionScript(reasoning=[REASONING], tool_call=ToolCall()),
            CompletionScript(content=["It's sunny in Paris."]),
            CompletionScript(content=["It's raining in London."]),
        ]
    )
    server.replies.extend(
        [
            SpeechReply(seconds=3.0, marker=0x11),
            SpeechReply(seconds=2.0, marker=0x22),
        ]
    )

    config = ExampleConfig(api_key=TEST_KEY, base_url=server.base_url, stt_base_url=stt.url)
    yield CascadeFixture(config=config, server=server, stt=stt)

    await server.close()
    await stt.close()


def _two_turn_input() -> bytes:
    """The scripted conversation as a recording: utterance 1, a gap the bot
    answers into, utterance 2 (which interrupts), and a quiet tail."""
    return _sine(1.0) + _silence(2.2) + _sine(1.0) + _silence(1.2)


def _vad() -> ThresholdVAD:
    # start_secs/stop_secs are kept close to Silero's defaults so the
    # fixture measures the same boundaries the shipped example does. The
    # VAD analyzes the pipeline's input lane, which runs at the resampled
    # input rate, not the recording's rate.
    return ThresholdVAD(
        sample_rate=recorded.INPUT_SAMPLE_RATE,
        params=VADParams(confidence=0.5, start_secs=0.16, stop_secs=0.24, min_volume=0.0),
    )


class TestRecordedCascade:
    async def test_spoken_turn_tool_round_trip_and_interruption(self, cascade):
        conversation = await recorded.run_recorded(
            _two_turn_input(), cascade.config, vad_analyzer=_vad()
        )

        # Both turns were heard, committed, and transcribed.
        assert conversation.user_transcripts == [
            "What's the weather in Paris?",
            "What about London?",
        ]
        assert conversation.assistant_responses == [
            "It's sunny in Paris.",
            "It's raining in London.",
        ]
        # Turn 1, turn 2, and the recording's end (the trailing quiet
        # audio is committed so nothing is lost).
        assert cascade.stt_commits == 3

        # The tool round trip: the weather result reached the follow-up
        # completion, and the second question carried the whole context.
        assert len(cascade.llm_requests) == 3
        tool_messages = [
            m for m in cascade.llm_requests[1]["messages"] if m.get("role") == "tool"
        ]
        assert tool_messages and "sunny in Paris" in tool_messages[0]["content"]
        context3 = json.dumps(cascade.llm_requests[2]["messages"])
        assert "What about London?" in context3

        # Reasoning stayed thoughts: it surfaced to observers as thought
        # frames — never spoken, never round-tripped into a later request
        # (the hub's OpenAI-compatible chat API takes no thought messages).
        assert conversation.assistant_thoughts == [REASONING]
        assert all(REASONING not in json.dumps(r) for r in cascade.llm_requests)
        assert all(REASONING not in json.dumps(b) for b in cascade.tts_requests)

        # Both answers were spoken, the right text on the right request.
        assert [b["input"] for b in cascade.tts_requests] == [
            "It's sunny in Paris.",
            "It's raining in London.",
        ]

        # The interruption cut the first answer mid-speech: at true input
        # pacing the second utterance is detected roughly a quarter of the
        # way into the 3 s answer, so the bounds pin only that the answer
        # had begun (not nothing) and was cut (not all of it). The second
        # answer, spoken after the user finished, played in full.
        played_first = conversation.recorded_audio.count(bytes([0x11]))
        played_second = conversation.recorded_audio.count(bytes([0x22]))
        full_first = int(3.0 * recorded.SAMPLE_RATE * 2)
        full_second = int(2.0 * recorded.SAMPLE_RATE * 2)
        assert played_second == full_second
        assert 0.2 * full_first < played_first < 0.85 * full_first

    async def test_single_turn_answers_without_interruption(self, cascade):
        """One utterance and a quiet tail: the answer plays in full, the
        control for the interruption cut above."""
        conversation = await recorded.run_recorded(
            _sine(1.0) + _silence(1.2), cascade.config, vad_analyzer=_vad()
        )

        assert conversation.user_transcripts == ["What's the weather in Paris?"]
        assert conversation.assistant_responses == ["It's sunny in Paris."]
        played_first = conversation.recorded_audio.count(bytes([0x11]))
        assert played_first == int(3.0 * recorded.SAMPLE_RATE * 2)

    async def test_recording_cut_mid_speech_still_gets_its_answer(self, cascade):
        """A recording that ends mid-speech still gets its final: the VAD
        controller force-stops speech once no audio has arrived for its
        idle timeout, so the last utterance still ends as a turn — the
        transcript and the answer arrive, and the run settles normally
        instead of waiting for the failsafe."""
        conversation = await recorded.run_recorded(_sine(1.0), cascade.config, vad_analyzer=_vad())

        assert conversation.user_transcripts == ["What's the weather in Paris?"]
        assert conversation.assistant_responses == ["It's sunny in Paris."]
        played_first = conversation.recorded_audio.count(bytes([0x11]))
        assert played_first == int(3.0 * recorded.SAMPLE_RATE * 2)

    async def test_unsettled_run_raises_timeout_not_a_truncated_result(self, cascade, monkeypatch):
        """A run that hits the failsafe deadline — here the deadline fires
        while the bot is still answering — is a failed run:
        run_recorded raises TimeoutError instead of returning the
        truncated conversation as a success."""
        monkeypatch.setattr(recorded, "END_FAILSAFE_SECS", 0.3)
        with pytest.raises(TimeoutError, match="did not settle"):
            await recorded.run_recorded(
                _sine(1.0) + _silence(1.2), cascade.config, vad_analyzer=_vad()
            )

    async def test_wrong_api_key_is_refused_by_every_lane(self, cascade):
        """A wrong key fails loudly and quickly: every lane refuses before
        any conversation happens."""
        config = ExampleConfig(
            api_key="urun_sk_wrong", base_url=cascade.base_url, stt_base_url=cascade.stt_url
        )
        with pytest.raises(Exception) as raised:
            await recorded.run_recorded(_sine(1.0) + _silence(1.0), config, vad_analyzer=_vad())
        assert "urun_sk_wrong" not in str(raised.value)


LIVE_BASE_URL = "https://hub.sea2.dev.cloud.urun.sh/v1"
LIVE_STT_BASE_URL = "wss://hub.sea2.dev.cloud.urun.sh/v1/realtime"


@pytest.mark.skipif(
    not os.environ.get("URUN_E2E_DEV"),
    reason="set URUN_E2E_DEV=1 (plus URUN_API_KEY) to dial a real deployment; never runs in CI",
)
async def test_live_dev_hub_cascade():
    """The live seam: the same example flow against a real deployment.

    The input is real speech, synthesized live with the TTS lane itself
    and spoken into the pipeline like a recording, so the transcription
    session hears actual speech. Assertions stay loose — the offline
    fixture pins the behavior; this proves the dials work.
    """
    api_key = os.environ["URUN_API_KEY"]
    config = ExampleConfig(
        api_key=api_key,
        base_url=os.environ.get("URUN_E2E_BASE_URL") or LIVE_BASE_URL,
        stt_base_url=os.environ.get("URUN_E2E_STT_BASE_URL") or LIVE_STT_BASE_URL,
    )

    tts = UrunTTSService(api_key=api_key, base_url=config.base_url)
    question = TTSSpeakFrame(text="What's the weather in Paris?", append_to_context=False)
    down, _ = await run_test(
        tts,
        frames_to_send=[question],
        send_end_frame=True,
        start_timeout=30.0,
    )
    speech = b"".join(f.audio for f in down if isinstance(f, TTSAudioRawFrame))
    assert speech, "the TTS lane produced no speech"

    conversation = await recorded.run_recorded(speech, config)
    assert conversation.user_transcripts, "the transcription session heard nothing"
    assert conversation.assistant_responses, "the LLM produced no answer"
    assert conversation.recorded_audio, "the bot spoke no reply"
