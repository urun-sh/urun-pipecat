#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for UrunColocated and UrunColocatedSession.

The wrap-time contract: a recognized STT → LLM → TTS pipeline whose three
services name colocatable uRun models on one host wraps into a pipeline
running one session; every refusal is a typed ``UrunColocationError``
that leaves the original pipeline untouched, and the application owns
the fallback.

The session's wire contract, against a real local ``websockets`` server
speaking the GPT-Live protocol: the Bearer-authenticated upgrade, the
``session.start`` (with the pool dial in ``session.model``) as the first
frame, audio held back until ``session.started`` and then appended,
transcript and speech events mapped to Pipecat frames, the graceful
``session.close`` → ``session.closed`` handshake, and typed failures
surfacing as errors — never as silence.

The wrapped pipeline end to end: the same pipeline a caller built runs
on one session, the shared aggregators keep the app's ``LLMContext``
bookkeeping, and the consumed services never dial their lanes.
"""

import asyncio
import base64
import json
import math
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from loguru import logger
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_mute.always_user_mute_strategy import AlwaysUserMuteStrategy
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from websockets.asyncio.server import serve as websocket_serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from urun_pipecat import (
    URUN_S2S_POOL,
    UrunColocated,
    UrunColocatedSession,
    UrunColocationError,
    UrunLLMService,
    UrunSTTService,
    UrunTTSService,
)
from urun_pipecat.colocated import (
    _PENDING_AUDIO_MAX_BYTES,
    _sessions_url_from_base,
)
from urun_pipecat.examples import colocated as colocated_example

TEST_KEY = "urun_sk_colocated"
STT_MODEL = "parakeet-tdt-0.6b-v3:bf16"
LLM_MODEL = "qwen3.8-27b:nvfp4"
TTS_MODEL = "qwen3-tts-customvoice:bf16"
DIAL = f"{URUN_S2S_POOL}/parakeet-tdt-0.6b-v3/qwen3.8-27b/qwen3-tts-1.7b-base"

SAMPLE_RATE = 24000
CHUNK_SAMPLES = int(SAMPLE_RATE * 0.02)


class _Passthrough(FrameProcessor):
    """A transport stand-in: every frame flows through unchanged."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class ThresholdVAD(VADAnalyzer):
    """A deterministic VAD: a chunk whose peak amplitude crosses the
    threshold is speech. No model is involved, so turn boundaries land at
    fixed times in the audio."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.threshold = 1000

    def num_frames_required(self) -> int:
        # One 20 ms window of mono PCM16: the chunks the tests feed the
        # pipeline, so each analysis covers exactly one chunk.
        return CHUNK_SAMPLES

    def voice_confidence(self, buffer: bytes) -> float:
        count = len(buffer) // 2
        if count == 0:
            return 0.0
        samples = struct.unpack_from(f"<{count}h", buffer)
        return 1.0 if max(abs(s) for s in samples) >= self.threshold else 0.0


def _tone(seconds: float, *, amplitude: int = 12000, frequency: int = 220) -> bytes:
    """A loud tone standing in for speech: far above the VAD threshold."""
    samples = (
        int(amplitude * math.sin(2 * math.pi * frequency * i / SAMPLE_RATE))
        for i in range(int(seconds * SAMPLE_RATE))
    )
    return b"".join(struct.pack("<h", s) for s in samples)


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(seconds * SAMPLE_RATE)


def _chunks(audio: bytes) -> list[bytes]:
    """Split audio into the 20 ms chunks a transport delivers."""
    size = CHUNK_SAMPLES * 2
    return [audio[i : i + size] for i in range(0, len(audio), size)]


def _build_voice_pipeline(
    *,
    host_base: str,
    api_key: str = TEST_KEY,
    stt_base_url: str | None = None,
    stt_model: str | None = None,
    llm_model: str | None = None,
    tts_model: str | None = None,
    context: LLMContext | None = None,
    vad_analyzer: VADAnalyzer | None = None,
    mute_strategies: list | None = None,
    realtime_service_mode: bool | None = None,
):
    """Build the standalone voice pipeline an application builds.

    The transport processors are passthroughs and the LLM is the stock
    OpenAI service — the wrap must recognize behaviour (models, hosts),
    never class names, and the stock service is exactly the porting
    story. Returns the pipeline and the pieces the tests assert on.
    """
    stt = UrunSTTService(
        api_key=api_key,
        base_url=stt_base_url or f"ws://{host_base}/v1/realtime",
        settings=UrunSTTService.Settings(model=stt_model or STT_MODEL),
    )
    llm = OpenAILLMService(
        api_key=api_key,
        base_url=f"http://{host_base}/v1",
        settings=OpenAILLMService.Settings(model=llm_model or LLM_MODEL),
    )
    tts = UrunTTSService(
        api_key=api_key,
        base_url=f"http://{host_base}/v1",
        settings=UrunTTSService.Settings(model=tts_model or TTS_MODEL, voice="Ryan"),
    )
    context = context or LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # The deterministic VAD the repo's recorded example test
            # uses, so turn boundaries land at fixed times in the audio.
            vad_analyzer=vad_analyzer
            or ThresholdVAD(
                sample_rate=SAMPLE_RATE,
                params=VADParams(confidence=0.5, start_secs=0.16, stop_secs=0.24, min_volume=0.0),
            ),
            # End the user's turn on the VAD's stop event plus a fixed
            # silence window, instead of the default smart-turn ONNX
            # analyzer (the recorded example's pattern): deterministic
            # in tests, and no model download on the test path.
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.6)]
            ),
            user_mute_strategies=mute_strategies or [],
        ),
        realtime_service_mode=realtime_service_mode,
    )
    pipeline = Pipeline(
        [
            _Passthrough(),
            stt,
            user_aggregator,
            llm,
            tts,
            _Passthrough(),
            assistant_aggregator,
        ]
    )
    return pipeline, stt, llm, tts, context, user_aggregator, assistant_aggregator


def _original_intact(pipeline: Pipeline, stt, llm, tts, user_aggregator, assistant_aggregator):
    """Assert the wrap left the original pipeline exactly as it was."""
    names = [type(p).__name__ for p in pipeline.processors]
    assert names == [
        "PipelineSource",
        "_Passthrough",
        "UrunSTTService",
        "LLMUserAggregator",
        "OpenAILLMService",
        "UrunTTSService",
        "_Passthrough",
        "LLMAssistantAggregator",
        "PipelineSink",
    ]
    assert pipeline.processors[2] is stt
    assert pipeline.processors[4] is llm
    assert pipeline.processors[5] is tts
    assert pipeline.processors[3] is user_aggregator
    assert pipeline.processors[7] is assistant_aggregator


def _links(pipeline: Pipeline) -> list:
    """Snapshot the processors' graph wiring (``link()``'s ``_next``/``_prev``).

    A refusal must leave this untouched too, not just the processor
    list: the links are the runnable part of the pipeline, and a matcher
    bug that rewired them would leave the "untouched" original unable
    to run as built.
    """
    return [(id(p), id(p._next), id(p._prev)) for p in pipeline.processors]


@dataclass
class ScriptedTurn:
    """One scripted conversation turn the fake session serves.

    ``eos_delay`` models the server's end-of-speech decision before the
    reply starts, and ``reply_duration`` the reply's spoken duration
    before the usage beat closes the response — the two beats the
    client-side turn commit races against on the real wire. Both default
    to a burst (``0.0``); the wrapped-pipeline test paces its turn
    realistically so the context order it asserts is the one the hosted
    surface produces.
    """

    input_deltas: list[str]
    output_deltas: list[str]
    output_audio: list[bytes]
    eos_delay: float = 0.0
    reply_duration: float = 0.0


@dataclass
class FakeGPTLiveServer:
    """A real local WebSocket server speaking the GPT-Live session wire.

    The front door refuses before the upgrade completes: a bearer key
    other than the bound one answers 401 — the refusal a consumer must
    observe, never silence. A session that upgrades is driven under the
    same rules the hosted surface enforces:

    - The first client frame must be the ``session.start`` carrying the
      dial in ``session.model``; the first frame's type is recorded so a
      client that sends anything else is caught, not silently excused.
    - Audio appended before ``session.started`` is recorded as
      pre-start audio — the hosted surface drops it, and a client that
      holds early audio back must never appear here.
    - ``session.input_audio.append`` bytes accumulate; once the
      configured trigger count is reached, the next scripted turn
      streams back: input transcript deltas, output transcript deltas,
      output audio chunks, then the turn's usage beat.
    - ``session.close`` is answered with ``session.closed`` carrying
      the configured reason.
    """

    api_key: str
    upgrades: list = field(default_factory=list)
    session_starts: list = field(default_factory=list)
    appended_audio: list = field(default_factory=list)
    pre_start_audio: list = field(default_factory=list)
    closes: int = 0
    first_event_type: str | None = None
    turns: list = field(default_factory=list)
    trigger_bytes: int | None = None
    start_delay: float = 0.0
    stall_start: bool = False
    close_reason: str = "close_requested"
    error_on_start: dict | None = None
    # Close the socket right after session.started without ever
    # sending a session.closed — the server dying mid-conversation.
    silent_close_after_start: bool = False
    _server: object | None = None

    async def start(self) -> "FakeGPTLiveServer":
        self._server = await websocket_serve(
            self._session, "127.0.0.1", 0, process_request=self._admit
        )
        return self

    @property
    def host(self) -> str:
        host, port = self._server.sockets[0].getsockname()[:2]
        return f"{host}:{port}"

    @property
    def url(self) -> str:
        return f"ws://{self.host}/v1/live/sessions"

    async def close(self) -> None:
        if self._server is not None:
            # close() only schedules the shutdown; wait for the listener
            # and the connection handlers (including after a failed
            # test) so the teardown cannot leave them running behind the
            # fixture.
            self._server.close()
            await self._server.wait_closed()

    async def _admit(self, connection, request) -> Response | None:
        """The front door: record the upgrade attempt, refuse the bad ones."""
        auth = request.headers.get("Authorization")
        self.upgrades.append({"auth": auth, "path": request.path})
        if auth != f"Bearer {self.api_key}":
            return Response(401, "Unauthorized", Headers(), b"{}")
        return None

    async def _observe_while_start_withheld(self, websocket) -> None:
        """Keep reading through a start_delay, recording pre-start audio.

        The delay must not deafen the server: a client that sends
        audio before session.started has to be caught in the act and
        recorded as pre-start audio, not left unread in the socket to
        be misclassified as post-confirmation traffic once the delay
        ends. No turn accounting here — a session that has not started
        cannot complete a turn.
        """
        loop = asyncio.get_event_loop()
        deadline = loop.time() + self.start_delay
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            try:
                raw = await asyncio.wait_for(websocket.recv(), timeout=remaining)
            except TimeoutError:
                return
            event = json.loads(raw)
            if event.get("type") == "session.input_audio.append":
                self.pre_start_audio.append(base64.b64decode(event["audio"]))

    async def _session(self, websocket) -> None:
        started = False
        since_turn = 0
        async for raw in websocket:
            event = json.loads(raw)
            kind = event.get("type")
            if self.first_event_type is None:
                self.first_event_type = kind
            if kind == "session.start":
                self.session_starts.append(event)
                if self.stall_start:
                    continue
                if self.start_delay:
                    await self._observe_while_start_withheld(websocket)
                await websocket.send(
                    json.dumps({"type": "session.started", "session": {"id": "sess_fake"}})
                )
                started = True
                if self.error_on_start:
                    error = json.dumps({"type": "error", "error": self.error_on_start})
                    await websocket.send(error)
                if self.silent_close_after_start:
                    await websocket.close()
                    return
            elif kind == "session.input_audio.append":
                audio = base64.b64decode(event["audio"])
                (self.pre_start_audio if not started else self.appended_audio).append(audio)
                since_turn += len(audio)
                if (
                    self.trigger_bytes is not None
                    and since_turn >= self.trigger_bytes
                    and self.turns
                ):
                    since_turn = 0
                    await self._fire_turn(websocket, self.turns.pop(0))
            elif kind == "session.close":
                self.closes += 1
                await websocket.send(
                    json.dumps(
                        {
                            "type": "session.closed",
                            "reason": self.close_reason,
                            "usage": {"seconds": 1},
                            "session": {"id": "sess_fake"},
                        }
                    )
                )

    async def _fire_turn(self, websocket, turn: ScriptedTurn) -> None:
        # The user's transcript streams while they speak.
        for delta in turn.input_deltas:
            await websocket.send(
                json.dumps(
                    {
                        "type": "session.input_transcript.delta",
                        "delta": delta,
                        "start_ms": 0,
                        "end_ms": 100,
                    }
                )
            )
        # The server's end-of-speech decision gates the reply.
        if turn.eos_delay:
            await asyncio.sleep(turn.eos_delay)
        for delta in turn.output_deltas:
            await websocket.send(
                json.dumps(
                    {
                        "type": "session.output_transcript.delta",
                        "delta": delta,
                        "start_ms": 0,
                        "end_ms": 100,
                    }
                )
            )
        for chunk in turn.output_audio:
            await websocket.send(
                json.dumps(
                    {
                        "type": "session.output_audio.delta",
                        "delta": base64.b64encode(chunk).decode("utf-8"),
                    }
                )
            )
        # The reply's spoken duration, then the usage beat closes it.
        if turn.reply_duration:
            await asyncio.sleep(turn.reply_duration)
        await websocket.send(
            json.dumps({"type": "session.usage.updated", "usage": {"seconds": 1}})
        )


@pytest.fixture
async def live_server():
    """The GPT-Live session surface, as a real local WebSocket server."""
    server = await FakeGPTLiveServer(api_key=TEST_KEY).start()
    yield server
    await server.close()


def _capture_pushed_error_frames(service, monkeypatch) -> list:
    """Record ErrorFrames as ``push_error_frame`` is called, before teardown.

    An ErrorFrame pushed around teardown can lose the race to a
    collector at the pipeline's edge; wrapping the push itself records
    synchronously — the deterministic place to assert the frame left
    the service.
    """
    pushed = []
    original = service.push_error_frame

    async def record(error, *args, **kwargs):
        pushed.append(error)
        return await original(error, *args, **kwargs)

    monkeypatch.setattr(service, "push_error_frame", record)
    return pushed


async def _wait_until(predicate, tries: int = 40, delay: float = 0.05) -> None:
    """Give the server's coroutine a beat to record what it received."""
    for _ in range(tries):
        if predicate():
            return
        await asyncio.sleep(delay)


class TestSessionsUrlDerivation:
    def test_versioned_base_appends_live_sessions(self):
        assert (
            _sessions_url_from_base("https://inference.urun.sh/v1")
            == "wss://inference.urun.sh/v1/live/sessions"
        )
        assert (
            _sessions_url_from_base("http://127.0.0.1:8000/v1/")
            == "ws://127.0.0.1:8000/v1/live/sessions"
        )

    def test_unversioned_base_appends_the_full_path(self):
        assert (
            _sessions_url_from_base("https://inference.urun.sh")
            == "wss://inference.urun.sh/v1/live/sessions"
        )

    def test_proxied_path_rides_along(self):
        assert (
            _sessions_url_from_base("https://proxy.example.com/custom/v1")
            == "wss://proxy.example.com/custom/v1/live/sessions"
        )

    def test_junk_yields_none(self):
        assert _sessions_url_from_base("not a url") is None
        assert _sessions_url_from_base("") is None
        assert _sessions_url_from_base(None) is None


class TestWrapContract:
    """The wrap-time matcher: recognition, refusals, and no mutations."""

    def test_happy_path_wraps_into_one_session(self):
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        wrapped = UrunColocated(pipeline)

        # The wrapped pipeline is [source, input, session, user
        # aggregator, output, assistant aggregator, sink] — the three
        # services replaced by one session, the rest carried over.
        assert [type(p).__name__ for p in wrapped.processors] == [
            "PipelineSource",
            "_Passthrough",
            "UrunColocatedSession",
            "LLMUserAggregator",
            "_Passthrough",
            "LLMAssistantAggregator",
            "PipelineSink",
        ]
        session = wrapped.processors[2]
        assert isinstance(session, UrunColocatedSession)
        assert session._settings.model == DIAL
        # The scheme rides along with the deployment's base URL (an
        # http:// dev base dials ws://; production https:// dials wss://).
        assert session._sessions_url == "ws://inference.urun.sh:443/v1/live/sessions"

    def test_quant_suffixes_and_the_tts_family_map_to_their_slots(self):
        # The dial names slot tokens: quant suffixes strip, and the
        # voice-bearing qwen3 TTS cards colocate onto the base card's
        # slot.
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        wrapped = UrunColocated(pipeline)
        assert wrapped.processors[2]._settings.model == DIAL

    def test_aggregators_and_context_carry_over(self):
        pipeline, stt, llm, tts, context, user_agg, assistant_agg = _build_voice_pipeline(
            host_base="inference.urun.sh:443"
        )
        wrapped = UrunColocated(pipeline)
        # The aggregators are the same objects, so the app's LLMContext
        # keeps its bookkeeping across the wrap.
        assert wrapped.processors[3] is user_agg
        assert wrapped.processors[5] is assistant_agg
        assert user_agg._context is context

    def test_a_successful_wrap_relinks_the_original_processors_into_a_new_graph(self):
        pipeline, stt, llm, tts, context, user_agg, assistant_agg = _build_voice_pipeline(
            host_base="inference.urun.sh:443"
        )
        original = pipeline.processors
        wrapped = UrunColocated(pipeline)

        # The original pipeline object keeps its processor list exactly
        # as built — but the wrap RELINKS the processors it reuses into
        # the wrapped graph (that is how Pipeline.__init__ works), so
        # "untouched" can only mean the list here; the runnable graph is
        # the wrapped pipeline's. The consumed services (STT, LLM, TTS)
        # are left out of it entirely.
        _original_intact(pipeline, stt, llm, tts, user_agg, assistant_agg)

        # The wrapped graph reuses the original's transport processors
        # and aggregators — the same objects, in order — around the one
        # session.
        assert [id(p) for p in wrapped.processors] == [
            id(wrapped.processors[0]),  # a fresh source
            id(original[1]),  # transport input
            id(wrapped.processors[2]),  # the session
            id(original[3]),  # user aggregator
            id(original[6]),  # transport output
            id(original[7]),  # assistant aggregator
            id(wrapped.processors[6]),  # a fresh sink
        ]
        assert isinstance(wrapped.processors[2], UrunColocatedSession)

        # And the wrapped graph is one chain: every processor links to
        # its neighbours, in list order, both ways.
        for upstream, downstream in zip(wrapped.processors, wrapped.processors[1:]):
            assert upstream._next is downstream
            assert downstream._prev is upstream

    def test_package_services_and_stock_services_wrap_alike(self):
        # Behaviour, not class names: the package's own LLM service
        # wraps exactly like the stock OpenAI one.
        stt = UrunSTTService(
            api_key=TEST_KEY,
            base_url="wss://inference.urun.sh/v1/realtime",
            settings=UrunSTTService.Settings(model=STT_MODEL),
        )
        llm = UrunLLMService(
            api_key=TEST_KEY,
            base_url="https://inference.urun.sh/v1",
            settings=UrunLLMService.Settings(model=LLM_MODEL),
        )
        tts = UrunTTSService(
            api_key=TEST_KEY,
            base_url="https://inference.urun.sh/v1",
            settings=UrunTTSService.Settings(model=TTS_MODEL),
        )
        context = LLMContext()
        user_agg, assistant_agg = LLMContextAggregatorPair(context)
        pipeline = Pipeline(
            [_Passthrough(), stt, user_agg, llm, tts, _Passthrough(), assistant_agg]
        )
        wrapped = UrunColocated(pipeline)
        assert isinstance(wrapped.processors[2], UrunColocatedSession)

    def test_system_instruction_is_forwarded_on_the_session(self):
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        # The stock service keeps the instruction in its settings.
        pipeline.processors[4]._settings.system_instruction = "Be brief."
        wrapped = UrunColocated(pipeline)
        assert wrapped.processors[2]._instructions == "Be brief."

    def test_wrapping_a_non_pipeline_refuses(self):
        with pytest.raises(UrunColocationError, match="wraps a pipecat Pipeline, got list"):
            UrunColocated([])

    def test_double_wrap_refuses(self):
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        wrapped = UrunColocated(pipeline)
        with pytest.raises(UrunColocationError, match="already colocated"):
            UrunColocated(wrapped)

    def test_wrapping_a_started_pipeline_refuses(self):
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        # A processor that has run is marked by its setup; the wrap
        # refuses so the worker cannot keep running the original.
        pipeline.processors[2]._setup = object()
        with pytest.raises(UrunColocationError, match="already been started"):
            UrunColocated(pipeline)

    def test_wrong_shape_refuses(self):
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        llm = OpenAILLMService(
            api_key=TEST_KEY,
            base_url="https://inference.urun.sh/v1",
            settings=OpenAILLMService.Settings(model=LLM_MODEL),
        )
        delocal = Pipeline(pipeline.processors[1:8] + [llm])
        with pytest.raises(UrunColocationError, match="voice-pipeline shape"):
            UrunColocated(delocal)

    def test_uncolocatable_stt_model_refuses_naming_the_colocatable_set(self):
        pipeline, *_ = _build_voice_pipeline(
            host_base="inference.urun.sh:443", stt_model="nemotron-3.5-asr:fp16"
        )
        with pytest.raises(UrunColocationError, match="parakeet-tdt-0.6b-v3"):
            UrunColocated(pipeline)
        assert len(pipeline.processors) == 9

    def test_uncolocatable_llm_model_refuses(self):
        pipeline, *_ = _build_voice_pipeline(
            host_base="inference.urun.sh:443", llm_model="nemotron-3-ultra-550b-a55b"
        )
        with pytest.raises(UrunColocationError, match="qwen3.8-27b"):
            UrunColocated(pipeline)

    def test_uncolocatable_tts_model_refuses(self):
        pipeline, *_ = _build_voice_pipeline(
            host_base="inference.urun.sh:443", tts_model="nemotron-tts:fp16"
        )
        with pytest.raises(UrunColocationError, match="qwen3-tts-1.7b-base"):
            UrunColocated(pipeline)

    def test_services_on_different_hosts_refuse(self):
        pipeline, *_ = _build_voice_pipeline(
            host_base="inference.urun.sh:443",
            stt_base_url="ws://elsewhere.example.com/v1/realtime",
        )
        with pytest.raises(UrunColocationError, match="one uRun deployment"):
            UrunColocated(pipeline)

    def test_missing_api_key_refuses(self, monkeypatch):
        monkeypatch.delenv("URUN_API_KEY", raising=False)
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        # The wrap reads the key from the LLM service's client; a custom
        # OpenAI-compatible service whose client carries none, with no
        # URUN_API_KEY to back it, is a refusal.
        pipeline.processors[4]._client = SimpleNamespace(
            api_key=None, base_url="http://inference.urun.sh:443/v1"
        )
        with pytest.raises(UrunColocationError, match="no uRun API key"):
            UrunColocated(pipeline)

    def test_environment_key_backs_a_keyless_service(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", TEST_KEY)
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        pipeline.processors[4]._client = SimpleNamespace(
            api_key=None, base_url="http://inference.urun.sh:443/v1"
        )
        wrapped = UrunColocated(pipeline)
        assert wrapped.processors[2]._api_key == TEST_KEY

    def test_every_refusal_leaves_the_original_pipeline_untouched(self):
        cases = [
            ("stt_model", "nemotron-3.5-asr:fp16"),
            ("llm_model", "nemotron-3-ultra-550b-a55b"),
            ("tts_model", "nemotron-tts:fp16"),
        ]
        for field_name, model in cases:
            pipeline, stt, llm, tts, _, user_agg, assistant_agg = _build_voice_pipeline(
                host_base="inference.urun.sh:443", **{field_name: model}
            )
            before_links = _links(pipeline)
            with pytest.raises(UrunColocationError):
                UrunColocated(pipeline)
            _original_intact(pipeline, stt, llm, tts, user_agg, assistant_agg)
            # Untouched means runnable: the graph wiring too, not just
            # the processor list.
            assert _links(pipeline) == before_links

    def test_hand_built_aggregators_refuse(self):
        # The pair's assistant→user handoff is what commits the user's
        # message before the assistant's reply; halves built outside an
        # LLMContextAggregatorPair carry no handoff, so they are
        # refused rather than run misordered.
        stt = UrunSTTService(
            api_key=TEST_KEY,
            base_url="ws://inference.urun.sh:443/v1/realtime",
            settings=UrunSTTService.Settings(model=STT_MODEL),
        )
        llm = OpenAILLMService(
            api_key=TEST_KEY,
            base_url="http://inference.urun.sh:443/v1",
            settings=OpenAILLMService.Settings(model=LLM_MODEL),
        )
        tts = UrunTTSService(
            api_key=TEST_KEY,
            base_url="http://inference.urun.sh:443/v1",
            settings=UrunTTSService.Settings(model=TTS_MODEL),
        )
        context = LLMContext()
        user_agg = LLMUserAggregator(context)
        assistant_agg = LLMAssistantAggregator(context)
        pipeline = Pipeline(
            [_Passthrough(), stt, user_agg, llm, tts, _Passthrough(), assistant_agg]
        )
        before_links = _links(pipeline)
        with pytest.raises(UrunColocationError, match="not the halves of one"):
            UrunColocated(pipeline)
        assert _links(pipeline) == before_links

    def test_user_mute_strategies_refuse(self):
        # Muting has no surface on the colocated wire: the session keeps
        # hearing the audio while the transcripts are suppressed, so a
        # pipeline that asks for muting is refused, not half-honored.
        pipeline, *_ = _build_voice_pipeline(
            host_base="inference.urun.sh:443",
            mute_strategies=[AlwaysUserMuteStrategy()],
        )
        before_links = _links(pipeline)
        with pytest.raises(UrunColocationError, match="user mute strategies"):
            UrunColocated(pipeline)
        assert _links(pipeline) == before_links

    def test_realtime_mode_opt_out_refuses(self):
        # An explicit realtime_service_mode=False disables the very
        # handoff the colocated session relies on; Pipecat would raise
        # at StartFrame on the realtime announcement — outside the
        # application's try/except — so the wrap refuses instead.
        pipeline, *_ = _build_voice_pipeline(
            host_base="inference.urun.sh:443", realtime_service_mode=False
        )
        before_links = _links(pipeline)
        with pytest.raises(UrunColocationError, match="realtime service mode"):
            UrunColocated(pipeline)
        assert _links(pipeline) == before_links

    def test_an_http_sessions_url_override_refuses(self):
        # The session surface dials WebSocket: an http(s) URL — the
        # chat lane's base, copy-pasted — is a wrap-time refusal, not
        # an obscure upgrade error when the pipeline runs.
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        before_links = _links(pipeline)
        with pytest.raises(UrunColocationError, match="not a WebSocket URL"):
            UrunColocated(pipeline, sessions_url="https://inference.urun.sh/v1/live/sessions")
        assert _links(pipeline) == before_links

    def test_junk_sessions_url_override_refuses(self):
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        with pytest.raises(UrunColocationError, match="not a WebSocket URL"):
            UrunColocated(pipeline, sessions_url="inference.urun.sh:443")

    def test_an_unparsable_sessions_url_override_refuses(self):
        # urlparse itself raises ValueError on some malformed URLs (an
        # unterminated bracketed host, say); the wrap turns that into a
        # refusal the application can catch and fall back from, not a
        # stack trace out of the standard library.
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        before_links = _links(pipeline)
        with pytest.raises(UrunColocationError, match="cannot be parsed"):
            UrunColocated(pipeline, sessions_url="wss://[broken/v1/live/sessions")
        assert _links(pipeline) == before_links

    def test_an_empty_sessions_url_override_refuses(self):
        # An explicit empty override is a refusal the validator makes —
        # it must not silently fall through to the URL derived from the
        # matched services, or a typo'd override goes unnoticed.
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        before_links = _links(pipeline)
        with pytest.raises(UrunColocationError, match="is empty"):
            UrunColocated(pipeline, sessions_url="")
        assert _links(pipeline) == before_links

    def test_post_wrap_mutation_fails_the_guard_loudly(self):
        pipeline, *_ = _build_voice_pipeline(host_base="inference.urun.sh:443")
        wrapped = UrunColocated(pipeline)
        session = wrapped.processors[2]
        # The dial was minted from the snapshot; a service changed after
        # the wrap is a divergence the session refuses to carry.
        llm = pipeline.processors[4]
        llm._settings.model = "gemma-4-12b"
        with pytest.raises(UrunColocationError, match="changed after"):
            for consumed in session._consumed:
                consumed.check_unchanged()


class TestSessionWire:
    """The colocated session against a real local GPT-Live server."""

    def test_no_final_transcript_wait_is_declared(self):
        # The server owns turn boundaries on this wire and transcripts
        # stream as pieces that never finalize, so the session must
        # declare there is no speech-end → final-transcript interval:
        # Pipecat's SpeechTimeoutUserTurnStopStrategy would otherwise
        # stall every user turn on the default P99 latency that this
        # wire can never satisfy.
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url="wss://example.invalid/v1/live/sessions", dial=DIAL
        )
        assert session.supports_ttfs is False
        assert session.service_metadata_frame().ttfs_p99_latency == 0.0

    async def test_handshake_audio_turn_and_close(self, live_server):
        audio = _tone(0.1)
        reply_pcm = bytes([0x11]) * 480
        live_server.turns = [
            ScriptedTurn(
                input_deltas=["Hello", " there"],
                output_deltas=["Hi", " there!"],
                output_audio=[reply_pcm],
            )
        ]
        live_server.trigger_bytes = len(audio)
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )

        down, up = await run_test(
            session,
            frames_to_send=[
                InputAudioRawFrame(audio=audio, sample_rate=SAMPLE_RATE, num_channels=1),
                # A beat for the scripted turn's events to reach the
                # receive loop before EndFrame tears the pipeline down.
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        # The upgrade carried the org key as a bearer.
        (attempt,) = live_server.upgrades
        assert attempt["auth"] == f"Bearer {TEST_KEY}"
        assert attempt["path"] == "/v1/live/sessions"

        # The first frame on the socket was the session.start, and it
        # named the dial and the session's audio contract.
        assert live_server.first_event_type == "session.start"
        (start,) = live_server.session_starts
        assert start["type"] == "session.start"
        session_spec = start["session"]
        assert session_spec["model"] == DIAL
        assert session_spec["instructions"] == ""
        assert session_spec["input"] == []
        assert session_spec["audio"] == {"format": {"type": "audio/pcm", "rate": 24000}}
        assert session_spec["delegation"] == {"type": "client"}
        assert session_spec["store"] is False

        # The audio reached the server — only after the session
        # confirmed, in order, and the graceful close was acked.
        assert live_server.appended_audio == [audio]
        assert live_server.pre_start_audio == []
        assert live_server.closes == 1

        # The scripted turn surfaced as Pipecat frames: transcript
        # pieces, the LLM response pair with its text pieces, the audio.
        assert [f.text for f in down if isinstance(f, TranscriptionFrame)] == [
            "Hello",
            " there",
        ]
        assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Hi", " there!"]
        assert sum(isinstance(f, LLMFullResponseStartFrame) for f in down) == 1
        assert sum(isinstance(f, LLMFullResponseEndFrame) for f in down) == 1
        audio_out = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_out] == [reply_pcm]
        assert (audio_out[0].sample_rate, audio_out[0].num_channels) == (24000, 1)

        # The reply's speech bookends the audio: TTSStartedFrame before
        # the first TTSAudioRawFrame (the transport starts playout on
        # it) and TTSStoppedFrame after the response closes (the
        # transport flushes its trailing chunks on it) — the pair a
        # bare STT never emits, without which a reply's last audio
        # never reaches the user.
        assert sum(isinstance(f, TTSStartedFrame) for f in down) == 1
        assert sum(isinstance(f, TTSStoppedFrame) for f in down) == 1
        started_at = next(i for i, f in enumerate(down) if isinstance(f, TTSStartedFrame))
        first_audio_at = next(i for i, f in enumerate(down) if isinstance(f, TTSAudioRawFrame))
        response_end_at = next(
            i for i, f in enumerate(down) if isinstance(f, LLMFullResponseEndFrame)
        )
        stopped_at = next(i for i, f in enumerate(down) if isinstance(f, TTSStoppedFrame))
        assert started_at < first_audio_at
        assert stopped_at > response_end_at

        # A clean run surfaces no error upstream.
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_early_audio_is_held_back_until_the_session_confirms(
        self, live_server, monkeypatch
    ):
        # The server delays its session.started; the client's first
        # audio chunks arrive before it. They must be held back — the
        # hosted surface drops pre-start audio — and released in order
        # once the session confirms. The first append is slowed so the
        # third chunk lands while the backlog is still draining: it
        # must queue behind the backlog, not jump straight onto the
        # socket and speak ahead of the user's own earlier words.
        live_server.start_delay = 0.3
        audio_a = _tone(0.05, amplitude=2000)
        audio_b = _tone(0.05, amplitude=4000)
        audio_c = _tone(0.05, amplitude=6000)
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        original_ws_send = session._ws_send
        first_append = True

        async def slow_first_append(message: dict):
            nonlocal first_append
            if first_append and message.get("type") == "session.input_audio.append":
                first_append = False
                await asyncio.sleep(0.3)
            return await original_ws_send(message)

        monkeypatch.setattr(session, "_ws_send", slow_first_append)

        await run_test(
            session,
            frames_to_send=[
                InputAudioRawFrame(audio=audio_a, sample_rate=SAMPLE_RATE, num_channels=1),
                InputAudioRawFrame(audio=audio_b, sample_rate=SAMPLE_RATE, num_channels=1),
                # The chunk below lands at ~0.5 s: the session confirmed
                # at ~0.3 s, but the backlog's first append is held
                # until ~0.6 s, so this chunk arrives mid-drain.
                SleepFrame(sleep=0.5),
                InputAudioRawFrame(audio=audio_c, sample_rate=SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert live_server.pre_start_audio == []
        assert live_server.appended_audio == [audio_a, audio_b, audio_c]

    async def test_idle_silence_goes_out_as_session_audio(self, live_server):
        # The parent's keepalive would write raw PCM bytes straight onto
        # a JSON wire; this session's silence travels the same way
        # speech does — a session.input_audio.append of resampled
        # zeros — and only after the session confirmed. The
        # confirmation is withheld for a second: keepalives keep firing
        # at the unconfirmed session, and none of that silence may
        # reach the socket or the held-back backlog first.
        live_server.start_delay = 1.0
        session = UrunColocatedSession(
            api_key=TEST_KEY,
            sessions_url=live_server.url,
            dial=DIAL,
            keepalive_timeout=0.05,
            keepalive_interval=0.02,
        )
        held = {}

        async def snapshot_while_unconfirmed():
            # Deep inside the unconfirmed window, after many keepalive
            # ticks: nothing on the wire, nothing banked against the
            # session that has not confirmed.
            await asyncio.sleep(0.3)
            held["pre_start_audio"] = list(live_server.pre_start_audio)
            held["appended_audio"] = list(live_server.appended_audio)
            held["pending_audio_bytes"] = session._pending_audio_bytes

        snapshot = asyncio.create_task(snapshot_while_unconfirmed())
        down, up = await run_test(
            session,
            frames_to_send=[SleepFrame(sleep=1.5)],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )
        await snapshot

        # The keepalives that fired before the confirmation were held
        # back entirely — the readiness gate checked session_started.
        assert held["pre_start_audio"] == []
        assert held["appended_audio"] == []
        assert held["pending_audio_bytes"] == 0

        silences = [c for c in live_server.appended_audio if c and set(c) == {0}]
        assert silences
        assert live_server.pre_start_audio == []
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_a_session_that_never_confirms_fails_loudly(self, live_server, monkeypatch):
        # Ten seconds of speech banked against a dead session is a
        # failure, not a backlog: the held-back cap raises, and the
        # pipeline surfaces it as an error naming the state — never as
        # silence.
        live_server.stall_start = True
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)
        chunk = b"\x01\x00" * CHUNK_SAMPLES
        frames = [
            InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1)
            for _ in range(_PENDING_AUDIO_MAX_BYTES // len(chunk) + 1)
        ]
        await run_test(
            session,
            frames_to_send=frames,
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )
        assert any("held back" in e.error and "never confirmed" in e.error for e in errors)
        # The failure is terminal, not a growing backlog: the session is
        # torn down and unusable, and the banked speech is dropped with
        # it rather than silently shipped to a late-confirming zombie.
        assert not session.is_usable
        assert session._pending_audio_bytes == 0

    async def test_a_session_that_never_confirms_times_out(self, live_server, monkeypatch):
        # The cap only fires when speech keeps arriving; a session that
        # never confirms at all fails on its own clock instead. The
        # deadline arms when the session.start leaves and fails the
        # session if no session.started lands within the window — dead,
        # not slow — dropping the speech held against it.
        monkeypatch.setattr("urun_pipecat.colocated._STARTUP_CONFIRM_TIMEOUT", 0.3)
        live_server.stall_start = True
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)
        chunk = b"\x02\x00" * CHUNK_SAMPLES
        await run_test(
            session,
            frames_to_send=[
                InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1),
                InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=1.0),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert any("session.started" in e.error and "dead, not slow" in e.error for e in errors)
        assert not session.is_usable
        assert session._pending_audio_bytes == 0

    async def test_typed_error_fails_the_session(self, live_server, monkeypatch):
        # A typed error event is terminal on this wire — there is no
        # reconnection to hide behind — so it surfaces as an ErrorFrame
        # naming the code, and the session does not come back usable.
        live_server.error_on_start = {
            "type": "invalid_request_error",
            "code": "unknown_model",
            "message": "no such pool slot",
        }
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)

        await run_test(
            session,
            frames_to_send=[SleepFrame(sleep=0.5)],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert errors
        assert any("unknown_model" in e.error for e in errors)
        # The receive loop is gone and the session marked unusable: a
        # terminal error must not leave a half-alive service behind.
        assert not session.is_usable

    async def test_a_silent_socket_close_fails_the_session(self, live_server, monkeypatch):
        # The parent's receive loop treats a cleanly-closed socket with
        # no session.closed ack as a non-event; on this wire it is
        # indistinguishable from a dead backend — the app would wait on
        # a session that will never speak again — so the session fails
        # itself terminally: one error naming the missing ack.
        live_server.silent_close_after_start = True
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)

        await run_test(
            session,
            frames_to_send=[SleepFrame(sleep=0.5)],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert any("session.closed" in e.error for e in errors)
        assert not session.is_usable
        # The client never sent its graceful close — the server went
        # dark first — and the stop after the failure has no session
        # left to close.
        assert live_server.closes == 0

    async def test_the_dead_session_report_survives_a_cancelled_close(self, monkeypatch):
        # The report must not live behind the socket close: a shutdown
        # that cancels the failing task mid-close — exactly the window
        # EndFrame teardown runs in — must still have delivered the
        # application's one permanent error, not a silent stall.
        session = UrunColocatedSession(api_key=TEST_KEY, sessions_url="ws://x", dial=DIAL)
        errors = _capture_pushed_error_frames(session, monkeypatch)

        class SocketWhoseCloseIsCancelled:
            async def close(self):
                raise asyncio.CancelledError()

        session._websocket = SocketWhoseCloseIsCancelled()
        try:
            await session._fail_session("test: the session died")
        except asyncio.CancelledError:
            pass  # the simulated shutdown cancel; the report is out

        assert errors and "test: the session died" in errors[0].error
        assert not session.is_usable

    async def test_audio_after_a_terminal_failure_is_dropped_not_banked(
        self, live_server, monkeypatch
    ):
        # Audio that lands after a terminal failure — the server went
        # dark mid-conversation, chunks still in flight — is dropped
        # with the session, never banked against the detached socket
        # in a backlog that nothing will ever drain.
        live_server.silent_close_after_start = True
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)
        chunk = b"\x01\x00" * CHUNK_SAMPLES

        await run_test(
            session,
            frames_to_send=[
                # The server closes and the session fails terminally;
                # the chunks that follow arrive inside teardown's window.
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1),
                InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=0.2),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert any("session.closed" in e.error for e in errors)
        assert not session.is_usable
        assert session._pending_audio_bytes == 0
        assert live_server.appended_audio == []
        assert live_server.pre_start_audio == []

    async def test_a_teardown_during_the_backlog_drain_cannot_revive_the_session(
        self, live_server, monkeypatch
    ):
        # The backlog drain is the one moment a failure can strike while
        # the session is mid-flight: a chunk tearing the session down
        # mid-drain (an over-cap frame, say) must not let the drain's
        # epilogue mark the session live over a detached socket.
        live_server.start_delay = 0.3
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)
        original_ws_send = session._ws_send
        torn_down_mid_drain = False

        async def tear_down_on_first_append(message):
            nonlocal torn_down_mid_drain
            if message.get("type") == "session.input_audio.append" and not torn_down_mid_drain:
                torn_down_mid_drain = True
                await session._fail_session("test: the session died mid-drain")
            return await original_ws_send(message)

        monkeypatch.setattr(session, "_ws_send", tear_down_on_first_append)
        chunk = b"\x03\x00" * CHUNK_SAMPLES

        await run_test(
            session,
            frames_to_send=[
                # Banked before the confirmation, drained into a session
                # that dies on the first drained chunk.
                InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1),
                InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=1.0),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert torn_down_mid_drain
        assert any("mid-drain" in e.error for e in errors)
        assert not session.is_usable
        assert session._session_started is False

    async def test_unexpected_close_reason_surfaces_as_an_error(
        self, live_server, monkeypatch
    ):
        # The server ending the session out from under the pipeline —
        # expiry, content refusal, a hangup — must not read as a clean
        # end: it is pushed as an error naming the reason.
        live_server.close_reason = "expired"
        session = UrunColocatedSession(
            api_key=TEST_KEY, sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)

        await run_test(
            session,
            frames_to_send=[SleepFrame(sleep=0.5)],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert any("expired" in e.error for e in errors)

    async def test_a_refused_key_fails_at_setup(self, live_server, monkeypatch):
        session = UrunColocatedSession(
            api_key="urun_sk_wrong", sessions_url=live_server.url, dial=DIAL
        )
        errors = _capture_pushed_error_frames(session, monkeypatch)

        await run_test(
            session,
            frames_to_send=[SleepFrame(sleep=0.1)],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        # The refused upgrade failed the session's setup before any
        # audio flowed: the deployment saw the bad bearer, the error
        # naming the refusal surfaced, and the session — its setup
        # incomplete — is not usable.
        (attempt,) = live_server.upgrades
        assert attempt["auth"] == "Bearer urun_sk_wrong"
        assert any("colocated session connect" in e.error and "401" in e.error for e in errors)
        assert not session.is_usable
        assert live_server.appended_audio == []


class TestWrappedPipeline:
    """The wrapped pipeline end to end: one session, shared bookkeeping."""

    async def test_speech_in_frames_out_and_context_kept(self, live_server):
        speech = _tone(0.4)
        tail = _silence(0.4)
        reply_pcm = bytes([0x22]) * 960
        live_server.turns = [
            ScriptedTurn(
                input_deltas=["Hello", " there"],
                output_deltas=["Hi", " there!"],
                output_audio=[reply_pcm],
                # The hosted surface paces a turn: the transcript streams
                # while the user speaks, the reply starts after the
                # server's end-of-speech decision, and the usage beat
                # closes the response only after the reply has been
                # spoken. The burst defaults would land the assistant's
                # commit before the user turn's, a context order the
                # hosted surface never produces.
                eos_delay=0.5,
                reply_duration=0.8,
            )
        ]
        live_server.trigger_bytes = len(speech)

        pipeline, *_ = _build_voice_pipeline(host_base=live_server.host)
        wrapped = UrunColocated(pipeline)
        context = wrapped.processors[3]._context

        frames = [
            InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1)
            for chunk in _chunks(speech + tail)
        ]
        down, up = await run_test(
            wrapped,
            # The sleep spans the turn's whole lifecycle: the user
            # turn's VAD stop (0.24 s) plus the speech-timeout window
            # (0.6 s) that commits it, then the reply's end-of-speech
            # delay and spoken duration that close the assistant turn.
            frames_to_send=[*frames, SleepFrame(sleep=2.0)],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        # One session served the conversation: the upgrade, the
        # session.start with the dial, the audio, the close.
        assert len(live_server.upgrades) == 1
        (start,) = live_server.session_starts
        assert start["session"]["model"] == DIAL
        assert b"".join(live_server.appended_audio) == speech + tail
        assert live_server.closes == 1
        assert live_server.pre_start_audio == []

        # The turn's speech reached the pipeline's output edge — the
        # transport sees the reply audio (transcript and text frames
        # are consumed by the two aggregators on their way, by design:
        # the context assertions below prove those flows landed).
        audio_out = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_out] == [reply_pcm]

        # The shared aggregators kept the app's context: the user's
        # turn (from the input transcript deltas, committed by the
        # deterministic stop strategy) and the assistant's reply (from
        # the output transcript deltas, closed by the usage beat).
        texts = [
            (m.get("role"), m.get("content"))
            for m in context.messages
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ]
        assert texts == [("user", "Hello there"), ("assistant", "Hi there!")]

        # No error surfaced upstream, and the consumed services never
        # dialed their lanes: the only upgrade the deployment saw was
        # the colocated session's.
        assert not any(isinstance(f, ErrorFrame) for f in up)
        assert len(live_server.upgrades) == 1

    async def test_a_burst_reply_lands_after_the_user_turn_it_answers(self, live_server):
        # The hosted surface streams a turn's events back-to-back — no
        # pacing between the transcript, the reply, and the usage beat —
        # so the reply can beat the user aggregator's own VAD-clock
        # commit. The session answers that by announcing itself as a
        # realtime LLM service, which makes the assistant aggregator
        # hand the user turn's commit to its response frames: the user's
        # message lands in the context first, however fast the reply
        # arrives. Without the announcement this exact burst writes the
        # assistant's reply before the user's own words.
        speech = _tone(0.4)
        reply_pcm = bytes([0x22]) * 960
        live_server.turns = [
            ScriptedTurn(
                input_deltas=["Hello", " there"],
                output_deltas=["Hi", " there!"],
                output_audio=[reply_pcm],
            )
        ]
        live_server.trigger_bytes = len(speech)

        pipeline, _, _, _, context, user_agg, assistant_agg = _build_voice_pipeline(
            host_base=live_server.host
        )
        wrapped = UrunColocated(pipeline)

        frames = [
            InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1)
            for chunk in _chunks(speech)
        ]
        await run_test(
            wrapped,
            frames_to_send=[*frames, SleepFrame(sleep=2.0)],
            pipeline_params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
            send_end_frame=True,
            start_timeout=5.0,
        )

        texts = [
            (m.get("role"), m.get("content"))
            for m in context.messages
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ]
        assert texts == [("user", "Hello there"), ("assistant", "Hi there!")]
        # The announcement flipped the pair into realtime mode — the
        # handoff above is what these flags gate in Pipecat — on both
        # halves of the same pair the wrap reused.
        assert user_agg._realtime_service_mode is True
        assert assistant_agg._realtime_service_mode is True


def _worker_pipeline(worker) -> Pipeline:
    """The application pipeline the worker runs.

    The worker nests it inside its own source/sink pipeline (optionally
    behind an RTVI processor), so walk one level in.
    """
    return next(p for p in worker._pipeline.processors if isinstance(p, Pipeline))


@contextmanager
def _capture_warnings() -> Iterator[list[str]]:
    """Capture loguru WARNING-level messages emitted inside the block."""
    records: list[str] = []
    sink_id = logger.add(records.append, level="WARNING")
    try:
        yield records
    finally:
        logger.remove(sink_id)


class TestExamplePattern:
    """The shipped example's wrap-and-fallback pattern, as spec in code."""

    @pytest.fixture(autouse=True)
    def _hermetic_env(self, monkeypatch):
        # The example's config reads the URUN_* environment; a
        # developer's shell must not leak into what these tests assert
        # (a shell URUN_TTS_MODEL would silently change which pipeline
        # the "canonical trio" test builds, or make the rejection test
        # reject for the wrong reason).
        for name in (
            "URUN_API_KEY",
            "URUN_MODEL",
            "URUN_STT_MODEL",
            "URUN_TTS_MODEL",
            "URUN_BASE_URL",
            "URUN_STT_BASE_URL",
        ):
            monkeypatch.delenv(name, raising=False)

    def test_colocated_example_wraps_the_canonical_trio(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_dummy")
        config = colocated_example.colocated_config()
        assert config.chat_model == colocated_example.CANONICAL_LLM_MODEL
        assert config.stt_model == colocated_example.CANONICAL_STT_MODEL
        assert config.tts_model == colocated_example.CANONICAL_TTS_MODEL

        transport, worker, context = colocated_example.build_pipeline(
            config, "https://example.daily.co/room", None, vad_analyzer=ThresholdVAD()
        )
        # The worker runs the wrapped pipeline: one colocated session
        # where the three services were.
        processors = _worker_pipeline(worker).processors
        session = [p for p in processors if isinstance(p, UrunColocatedSession)]
        assert len(session) == 1
        assert session[0]._settings.model == DIAL

    def test_rejection_logs_and_falls_back_to_the_standalone_pipeline(
        self, monkeypatch
    ):
        # The example's fallback is application code, driven here by an
        # uncolocatable model override: the wrap refuses, the app logs
        # the downgrade loudly, and the standalone pipeline keeps
        # serving the same three models.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_dummy")
        monkeypatch.setenv("URUN_STT_MODEL", "nemotron-3.5-asr:fp16")
        with _capture_warnings() as warnings:
            config = colocated_example.colocated_config()
            transport, worker, context = colocated_example.build_pipeline(
                config, "https://example.daily.co/room", None, vad_analyzer=ThresholdVAD()
            )
        assert any("colocation rejected" in w for w in warnings)

        processors = _worker_pipeline(worker).processors
        assert not any(isinstance(p, UrunColocatedSession) for p in processors)
        # The untouched standalone graph: the three services stand
        # where the application put them.
        assert any(isinstance(p, UrunSTTService) for p in processors)
        assert any(isinstance(p, UrunLLMService) for p in processors)
        assert any(isinstance(p, UrunTTSService) for p in processors)
