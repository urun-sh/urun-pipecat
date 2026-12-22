#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Smoke tests for the local microphone example: import and construct offline.

The example runs against a real microphone and speaker, so these tests pin
the parts a consumer can check without hardware: the example imports, the
pipeline is the three-processor shape with the voice-agent service in the
middle, the application code opens no inference WebSocket itself, and a
failing mic capture ends the pipeline against a local fake session.
``TestSessionFlow`` runs the example's own ``run_session`` wiring end to end
with a synthetic mic (silence and tone, no hardware) and an in-memory sink:
capture reaches the session, the reply reaches the sink, and the bounded
end shuts everything down — including the cases where the session never
replies or never connects. ``TestSessionCaptions`` pins the user captions
that ride the same voice session's input transcription.
"""

import asyncio
import importlib.util
import io
import json
import os
import struct
import sys
import time
from pathlib import Path

import pytest
from pipecat.frames.frames import OutputAudioRawFrame, TTSAudioRawFrame, TTSTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports import base_output
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from test_voice_service import (
    INPUT_TEXT,
    QUEUE_TIMEOUT_EVENT,
    TEST_KEY,
    TURN_AUDIO,
    TURN_TEXT,
    FakeUrunVoiceServer,
    _wait_until,
)
from urun_pipecat import (
    DEFAULT_URUN_VOICE_MODEL,
    UrunRealtimeVoiceService,
)

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "voice-agent-mic"


@pytest.fixture
async def voice_server():
    """uRun's voice-agent realtime session, as a real local WebSocket server."""
    server = await FakeUrunVoiceServer(model=DEFAULT_URUN_VOICE_MODEL, api_key=TEST_KEY).start()
    yield server
    await server.close()


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def pipecat_mic():
    # The example imports its sibling mic picker by name, so its directory
    # must be importable; the picker itself loads PortAudio lazily, so the
    # import is offline-safe.
    sys.path.insert(0, str(EXAMPLE_DIR))
    try:
        yield _load("pipecat_mic", EXAMPLE_DIR / "pipecat_mic.py")
    finally:
        sys.path.remove(str(EXAMPLE_DIR))


class TestPipelineShape:
    """The example's pipeline: the three-processor shape, offline."""

    def test_build_pipeline_offline(self, pipecat_mic, monkeypatch):
        # The service requires a key at construction, so the keyless CI
        # environment gets a dummy one — the pipeline links without dialing.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_dummy")
        # A real mic picker (never started) and a plain processor standing in
        # for the speaker output — the pipeline links without hardware.
        mic = pipecat_mic.MicStream("auto")
        speaker = FrameProcessor()
        pipeline = pipecat_mic.build_pipeline(mic, speaker)
        # The pipeline's own source and sink bookend the example's three
        # processors.
        processors = pipeline.processors[1:-1]
        assert len(processors) == 3
        transport_input, service, transport_output = processors
        assert isinstance(transport_input, pipecat_mic.MicInputTransport)
        assert isinstance(transport_input._mic, pipecat_mic.MicStream)
        assert isinstance(service, UrunRealtimeVoiceService)
        assert service._settings.model == "voice-agent"
        assert transport_output is speaker

    def test_example_opens_no_inference_websocket(self, pipecat_mic):
        # The library owns the realtime session; the application code never
        # dials one itself.
        source = (EXAMPLE_DIR / "pipecat_mic.py").read_text()
        for module in ("aiohttp", "websockets"):
            assert f"import {module}" not in source
            assert f"from {module}" not in source

    def test_conversation_requires_a_key(self, pipecat_mic, monkeypatch):
        # The conversation path constructs the service, so it fails loudly
        # without a key; the --check-mic path never constructs one.
        monkeypatch.delenv("URUN_API_KEY", raising=False)
        mic = pipecat_mic.MicStream("auto")
        with pytest.raises(ValueError, match="api_key"):
            pipecat_mic.build_pipeline(mic, FrameProcessor())


class TestCaptureFailure:
    """A mic that fails to capture must end the pipeline, not idle out."""

    async def test_capture_failure_ends_the_pipeline(self, pipecat_mic):
        # The capture failure queues the EndFrame through the worker, so the
        # pipeline closes even while its start is still settling — and the
        # transport's stop closes the mic. Without the queue, the EndFrame
        # pushed downstream would stop the transport without ending the
        # pipeline, and the mic would stay open until the runner's start
        # timeout (tens of seconds) gave up.
        class FailingMic(pipecat_mic.MicStream):
            def __init__(self, device):
                super().__init__(device)
                self.stopped = False

            async def start(self):
                pass

            async def chunks(self):
                raise pipecat_mic.MicrophoneError("capture failed")
                yield b""  # pragma: no cover

            async def stop(self):
                self.stopped = True

        class ForwardingSink(FrameProcessor):
            """Stands in for the speaker output, which forwards frames."""

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)

        server = await FakeUrunVoiceServer(
            model=DEFAULT_URUN_VOICE_MODEL, api_key=TEST_KEY
        ).start()
        try:
            mic = FailingMic("auto")
            worker = PipelineWorker(
                Pipeline(
                    [
                        pipecat_mic.MicInputTransport(mic, pipecat_mic.TRANSPORT_PARAMS),
                        UrunRealtimeVoiceService(
                            api_key=TEST_KEY, base_url=server.url
                        ),
                        ForwardingSink(),
                    ]
                ),
                params=PipelineParams(
                    audio_in_sample_rate=24000, audio_out_sample_rate=24000
                ),
            )
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            await asyncio.wait_for(runner.run(), timeout=10.0)
            assert mic.stopped
        finally:
            await server.close()


def _synthetic_mic_class(pipecat_mic):
    """A MicStream subclass bound to the loaded example module."""

    # The chunk size and rate live in the example's mic picker module.
    import microphone

    class SyntheticMic(pipecat_mic.MicStream):
        """Tone then silence, paced like capture; no hardware, no pw-record."""

        def __init__(self, device, *, speak_chunks=3):
            super().__init__(device)
            self.speak_chunks = speak_chunks
            self.stopped = False

        async def start(self):
            pass

        async def stop(self):
            self.stopped = True

        async def chunks(self):
            index = 0
            while True:
                amp = 8000 if index < self.speak_chunks else 0
                yield struct.pack(
                    f"<{microphone.BLOCKSIZE}h",
                    *[amp * (i % 2) for i in range(microphone.BLOCKSIZE)],
                )
                index += 1
                await asyncio.sleep(microphone.BLOCKSIZE / microphone.SAMPLE_RATE)

    return SyntheticMic


class RecordingSink(FrameProcessor):
    """In-memory stand-in for the speaker: records what it receives."""

    def __init__(self):
        super().__init__()
        self.received = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, (TTSAudioRawFrame, TTSTextFrame)):
            self.received.append(frame)
        await self.push_frame(frame, direction)


class SilentServer(FakeUrunVoiceServer):
    """Accepts audio but never answers: the server VAD hearing nothing."""

    async def _emit_turn(self, websocket, audio=None):
        pass


class TestSessionFlow:
    """The example's run_session wiring, end to end, with no hardware."""

    async def _run(self, pipecat_mic, mic, sink, *, base_url, capsys, seconds=2.0):
        await pipecat_mic.run_session(
            mic, sink, api_key=TEST_KEY, base_url=base_url, session_seconds=seconds
        )
        return capsys.readouterr().out

    async def test_capture_reaches_the_session_and_reply_reaches_the_sink(
        self, pipecat_mic, voice_server, capsys
    ):
        mic = _synthetic_mic_class(pipecat_mic)("auto")
        sink = RecordingSink()
        out = await self._run(
            pipecat_mic, mic, sink, base_url=voice_server.url, capsys=capsys
        )
        # The mic's audio reached the session, tone then silence.
        assert len(voice_server.appended_audio) > 3
        assert voice_server.session_updates
        # The agent's reply reached the in-memory sink. The fake answers
        # every append with a scripted turn, so the transcript repeats.
        audio = b"".join(f.audio for f in sink.received if isinstance(f, TTSAudioRawFrame))
        text = "".join(f.text for f in sink.received if isinstance(f, TTSTextFrame))
        assert TURN_AUDIO in audio
        assert text.startswith(TURN_TEXT)
        # The bounded session shut the capture and the session down.
        assert mic.stopped
        await _wait_until(lambda: voice_server.closed)
        assert voice_server.closed
        # The milestones read, in order, as concise lines. The reply's
        # status comes from its playout, which this fake does not drive —
        # the reply's text is evidenced in the sink instead.
        assert (
            out.index("mic: streaming")
            < out.index("mic: signal")
            < out.index("limit reached, ending")
        )
        assert "agent: reply" not in out

    async def test_silence_with_no_reply_still_ends_bounded(self, pipecat_mic, capsys):
        server = await SilentServer(model=DEFAULT_URUN_VOICE_MODEL, api_key=TEST_KEY).start()
        try:
            mic = _synthetic_mic_class(pipecat_mic)("auto", speak_chunks=0)
            sink = RecordingSink()
            out = await self._run(
                pipecat_mic, mic, sink, base_url=server.url, capsys=capsys
            )
            # Silence reached the session and nothing came back.
            assert server.appended_audio
            assert not sink.received
            # The bounded session still ended, and shut everything down.
            assert mic.stopped
            await _wait_until(lambda: server.closed)
            assert server.closed
            assert "mic: streaming" in out
            assert "mic: signal" not in out
            assert "agent: reply" not in out
            assert "limit reached, ending" in out
        finally:
            await server.close()

    async def test_an_expired_queue_wait_shows_the_reason_and_ends(self, pipecat_mic, capsys):
        class ExpiringQueueServer(FakeUrunVoiceServer):
            """Queues the dial, then expires the wait the way uRun does."""

            async def _session(self, websocket):
                await websocket.send(json.dumps({"type": "session.queued"}))
                await asyncio.sleep(0.2)
                await websocket.send(QUEUE_TIMEOUT_EVENT)
                await websocket.close(4000, "queue_timeout: high demand")

        server = await ExpiringQueueServer(
            model=DEFAULT_URUN_VOICE_MODEL, api_key=TEST_KEY
        ).start()
        try:
            mic = _synthetic_mic_class(pipecat_mic)("auto", speak_chunks=0)
            # Far below the session bound: the failure itself ends the run.
            out = await asyncio.wait_for(
                self._run(
                    pipecat_mic,
                    mic,
                    RecordingSink(),
                    base_url=server.url,
                    capsys=capsys,
                    seconds=60,
                ),
                timeout=10,
            )
            assert "session: queued" in out
            assert "session admission failed: This model is in high demand" in out
            assert "session: admission failed, ending" in out
            assert mic.stopped
        finally:
            await server.close()

    async def test_a_dead_endpoint_reports_its_error(self, pipecat_mic, capsys):
        mic = _synthetic_mic_class(pipecat_mic)("auto", speak_chunks=0)
        sink = RecordingSink()
        out = await self._run(
            pipecat_mic,
            mic,
            sink,
            base_url="ws://127.0.0.1:9/v1/realtime",
            capsys=capsys,
            seconds=1.5,
        )
        # The failed dial is on the console, and the session still ended.
        assert "error: Error connecting" in out
        assert "limit reached, ending" in out
        assert mic.stopped


def _recording_terminal_class(pipecat_mic):
    """A terminal that records every user caption the wiring delivers."""

    class RecordingTerminal(pipecat_mic.VoiceTerminal):
        def __init__(self, stream):
            super().__init__(stream=stream, is_tty=False)
            self.user_captions: list[tuple[str, bool]] = []

        def on_user_caption(self, text: str, final: bool):
            self.user_captions.append((text, final))
            super().on_user_caption(text, final)

    return RecordingTerminal


class TestSessionCaptions:
    """User captions come from the voice session's own input transcription.

    The session update carries the transcription config when captions are
    on and nothing when they are off; the endpoint's interim deltas
    accumulate into the running partial the terminal replaces in place; the
    completed transcript commits exactly once — however often the endpoint
    repeats it — and a turn the endpoint never completes leaves no stale
    partial behind for the next one.
    """

    async def _run(self, pipecat_mic, server, *, pattern=None, seconds=4.0, **kwargs):
        """Run a bounded session, with silence leading so the session update
        — and with it the transcription config — lands before the first
        loud append can trigger a turn."""
        mic = PatternMic(pipecat_mic, pattern or [(False, 40), (True, 5)])
        terminal = _recording_terminal_class(pipecat_mic)(io.StringIO())
        sink = RecordingSink()
        await pipecat_mic.run_session(
            mic,
            sink,
            api_key=TEST_KEY,
            base_url=server.url,
            terminal=terminal,
            session_seconds=seconds,
            **kwargs,
        )
        return terminal, sink

    async def test_restaurant_advertises_cart_tools_with_captions(self, pipecat_mic, voice_server):
        from urun_pipecat.examples.restaurant import restaurant_pipeline

        await self._run(pipecat_mic, voice_server, pipeline_factory=restaurant_pipeline)
        session = voice_server.session_updates[0]["session"]
        assert session["audio"]["input"]["transcription"] == {}
        assert {tool["name"] for tool in session["tools"]} == {"update_cart", "get_cart"}
        assert "update_cart" in session["instructions"]

    async def test_the_session_update_configures_input_transcription(
        self, pipecat_mic, voice_server
    ):
        terminal, _ = await self._run(pipecat_mic, voice_server)
        (update,) = voice_server.session_updates
        # The wire payload is the model-free empty object: the session
        # transcribes with the model it is bound to, and the endpoint
        # refuses an update naming another one.
        assert update["session"]["audio"]["input"]["transcription"] == {}
        assert voice_server.transcription_config == {}
        assert voice_server.transcription_configured is True
        # The user's turn committed once, from the session's transcription.
        out = terminal._stream.getvalue()
        assert out.count(f"you: {INPUT_TEXT}") == 1, out

    async def test_partials_accumulate_into_the_running_text(
        self, pipecat_mic, voice_server
    ):
        terminal, _ = await self._run(pipecat_mic, voice_server)
        events = terminal.user_captions
        interims = [text for text, final in events if not final]
        finals = [text for text, final in events if final]
        # The endpoint's deltas are fragments; the wiring accumulates them,
        # so each interim carries the running text so far and the terminal
        # can replace its line in place.
        assert interims == ["What is ", "What is two plus", INPUT_TEXT], interims
        # The final is the turn's complete text, delivered once.
        assert finals == [INPUT_TEXT], finals

    async def test_a_repeated_final_commits_once(self, pipecat_mic, voice_server):
        # The endpoint repeating a turn's completed transcript must not
        # commit the turn twice.
        voice_server.input_transcript_mode = "final_twice"
        terminal, _ = await self._run(pipecat_mic, voice_server)
        out = terminal._stream.getvalue()
        assert out.count(f"you: {INPUT_TEXT}") == 1, out

    async def test_a_final_without_partials_commits_alone(
        self, pipecat_mic, voice_server
    ):
        # A turn whose transcript arrives as the completed event only — no
        # interim deltas — still commits, once.
        voice_server.input_transcript_mode = "final_only"
        terminal, _ = await self._run(pipecat_mic, voice_server)
        assert terminal.user_captions == [(INPUT_TEXT, True)], terminal.user_captions

    async def test_a_stale_partial_never_leaks_into_the_next_turn(
        self, pipecat_mic, voice_server
    ):
        # A turn the endpoint never completed must not fold its unfinalized
        # text into the next turn's partial.
        voice_server.input_transcript_mode = "deltas_no_final"
        voice_server.turns = [
            {"chunks": [_turn_chunk(i) for i in range(2)], "transcript": "First reply",
             "input_transcript": "first words"},
            {"chunks": [_turn_chunk(10 + i) for i in range(2)], "transcript": "Second reply",
             "input_transcript": "second try"},
        ]
        pattern = [(False, 40), (True, 5), (False, 60), (True, 5)]
        terminal, _ = await self._run(pipecat_mic, voice_server, pattern=pattern, seconds=6.0)
        interims = [text for text, final in terminal.user_captions if not final]
        # Each turn's deltas are fragments; the second turn's first interim
        # carries none of the first turn's unfinalized text.
        assert interims == [
            "firs",
            "first wo",
            "first words",
            "seco",
            "second t",
            "second try",
        ], interims
        assert not [text for text, final in terminal.user_captions if final]

    async def test_no_captions_sends_no_transcription_config(
        self, pipecat_mic, voice_server
    ):
        # --no-captions: the session update carries no transcription config,
        # the endpoint transcribes nothing, and no user caption renders —
        # while the agent's reply is unaffected. The preview opt-in rides
        # the transcript lane, so it is implied off too.
        terminal, sink = await self._run(
            pipecat_mic, voice_server, user_captions=False
        )
        (update,) = voice_server.session_updates
        assert "audio" not in update["session"]
        assert voice_server.transcription_config is None
        assert voice_server.transcription_configured is False
        assert voice_server.input_transcription_events == 0
        assert voice_server.preview_opt_ins == []
        assert not terminal.user_captions
        assert "you:" not in terminal._stream.getvalue()
        # The voice path is untouched.
        audio = b"".join(f.audio for f in sink.received if isinstance(f, TTSAudioRawFrame))
        assert TURN_AUDIO in audio

    async def test_preview_revisions_replace_the_running_partial(
        self, pipecat_mic, voice_server
    ):
        # The opted-in endpoint streams the whole hypothesis per revision;
        # the wiring REPLACES the interim caption with each one instead of
        # accumulating, ignores the committed fragments while the
        # hypothesis drives, and the completed transcript still commits the
        # turn exactly once — after it, a straggling revision cannot
        # re-open the closed display.
        voice_server.preview_script = [
            {"start_ms": 0, "rev": 1, "text": "What is"},
            {"start_ms": 0, "rev": 2, "text": "What is two plus"},
            {"start_ms": 0, "rev": 3, "text": "What is two plus three?"},
        ]
        voice_server.preview_straggler = {
            "start_ms": 0,
            "rev": 4,
            "text": "What is two plus three?!",
        }
        terminal, _ = await self._run(pipecat_mic, voice_server)
        assert voice_server.preview_opt_ins == [
            {"type": "urun.transcript_preview", "enabled": True}
        ]
        assert terminal.user_captions == [
            ("What is", False),
            ("What is two plus", False),
            ("What is two plus three?", False),
            (INPUT_TEXT, True),
        ], terminal.user_captions

    async def test_no_preview_keeps_the_delta_accumulation_and_the_same_commit(
        self, pipecat_mic, voice_server
    ):
        # --no-preview: no opt-in on the wire, and the captions behave
        # exactly as without the feature — fragments accumulate, the final
        # commits once. The committed caption is IDENTICAL to the
        # previewed run's: the display path never touches the commit. The
        # server still carries its scripted revisions, so the unopted
        # session proves it ignores preview events it never asked for.
        voice_server.preview_script = [
            {"start_ms": 0, "rev": 1, "text": "What is"},
            {"start_ms": 0, "rev": 2, "text": "What is two plus"},
        ]
        previewed_terminal, _ = await self._run(pipecat_mic, voice_server)
        assert voice_server.preview_opt_ins == [
            {"type": "urun.transcript_preview", "enabled": True}
        ]
        voice_server.preview_opt_ins.clear()
        plain_terminal, _ = await self._run(pipecat_mic, voice_server, user_previews=False)
        assert voice_server.preview_opt_ins == []
        previewed_finals = [text for text, final in previewed_terminal.user_captions if final]
        plain_finals = [text for text, final in plain_terminal.user_captions if final]
        assert plain_finals == previewed_finals == [INPUT_TEXT]
        plain_interims = [text for text, final in plain_terminal.user_captions if not final]
        # Without previews the deltas accumulate as always — no revision
        # ever replaced the running partial.
        assert plain_interims == ["What is ", "What is two plus", INPUT_TEXT], plain_interims


# --- Reply playout and turn lifecycle ---------------------------------------


def _turn_chunk(index: int) -> bytes:
    """One unique 0.4s audio chunk (24 kHz mono 16-bit): a ramp that is
    unique per index and nonzero in every sample, so a test can prove the
    transport played it exactly once by counting it in the played stream."""
    samples = [100 + ((index + 1) * 700 + i) % 29000 for i in range(9600)]
    return struct.pack(f"<{len(samples)}h", *samples)


class PatternMic:
    """Builds a MicStream bound to the example module from a loud/silent
    pattern: ``[(loud: bool, chunks: int), ...]``, then silence forever."""

    def __new__(cls, pipecat_mic, pattern):
        import microphone

        class _Mic(pipecat_mic.MicStream):
            def __init__(self, device):
                super().__init__(device)
                self.pattern = pattern
                self.stopped = False

            async def start(self):
                pass

            async def stop(self):
                self.stopped = True

            async def chunks(self):
                for loud, count in self.pattern:
                    amp = 8000 if loud else 0
                    for _ in range(count):
                        yield struct.pack(
                            f"<{microphone.BLOCKSIZE}h",
                            *[amp * (i % 2) for i in range(microphone.BLOCKSIZE)],
                        )
                        await asyncio.sleep(microphone.BLOCKSIZE / microphone.SAMPLE_RATE)
                silence = bytes(microphone.BLOCKSIZE * 2)
                while True:
                    yield silence
                    await asyncio.sleep(microphone.BLOCKSIZE / microphone.SAMPLE_RATE)

        return _Mic("auto")


def _playout_transport_class(pipecat_mic):
    """A real ``BaseOutputTransport`` whose device is a list: every chunk
    the playout queue releases is written here — in order, at playout
    pace (one awaited delay per write, like a real device taking time) —
    so a test sees exactly what the speaker would play and when."""

    class MemoryPlayoutTransport(BaseOutputTransport):
        def __init__(self, *, writes: list, write_delay: float = 0.0):
            # The example's TRANSPORT_PARAMS describe the mic input; the
            # playout fake needs its own output configuration.
            super().__init__(
                TransportParams(audio_out_enabled=True, audio_out_sample_rate=24000)
            )
            self._writes = writes
            self._write_delay = write_delay

        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

        async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
            if self._write_delay:
                await asyncio.sleep(self._write_delay)
            self._writes.append((time.monotonic(), frame.audio))
            return True

    return MemoryPlayoutTransport


def _playout_terminal_class(pipecat_mic):
    """A terminal that records when each lifecycle event reached it."""

    class PlayoutTerminal(pipecat_mic.VoiceTerminal):
        def __init__(self, stream):
            super().__init__(stream=stream, is_tty=False)
            self.marks: list[tuple[float, str]] = []

        def _mark(self, label: str):
            self.marks.append((time.monotonic(), label))

        def on_agent_reply(self):
            self._mark("speaking")
            super().on_agent_reply()

        def on_agent_transcript_final(self):
            self._mark("transcript-final")
            super().on_agent_transcript_final()

        def on_agent_playout_ended(self):
            self._mark("playout-ended")
            super().on_agent_playout_ended()

    return PlayoutTerminal


class TestReplyPlayout:
    """The reply's display follows the real playout path: the output
    transport's speaking events drive the status, the transcript commits
    independently of playback, and every generated audio chunk is played
    exactly once — the pipeline neither duplicates audio nor asks the
    endpoint for unsolicited extra generation."""

    async def _run(self, pipecat_mic, voice_server, *, turns, pattern, seconds):
        writes: list[tuple[float, bytes]] = []
        speaker = _playout_transport_class(pipecat_mic)(writes=writes, write_delay=0.05)
        terminal = _playout_terminal_class(pipecat_mic)(io.StringIO())
        mic = PatternMic(pipecat_mic, pattern)
        await pipecat_mic.run_session(
            mic,
            speaker,
            api_key=TEST_KEY,
            base_url=voice_server.url,
            terminal=terminal,
            session_seconds=seconds,
        )
        return speaker, terminal, writes

    async def test_two_turns_play_each_chunk_once_with_correct_timing(
        self, pipecat_mic, voice_server, monkeypatch
    ):
        # Turn 1: a transcript, generation fast, playback slow — at
        # response.done the transport still holds queued audio, and the
        # status must not return to listening until it has played.
        # Turn 2: audio only — no transcript, the fallback line commits
        # once when the playout ends. Turn 3: a transcript whose done is
        # held back past the playout's end — the reverse completion order.
        turn_specs = [
            {"chunks": [_turn_chunk(i) for i in range(4)], "transcript": "Hello there"},
            {"chunks": [_turn_chunk(10 + i) for i in range(2)], "transcript": None},
            {
                "chunks": [_turn_chunk(20 + i) for i in range(2)],
                "transcript": "See you soon",
                # Held back past the transport's empty-queue fallback, so
                # the playout's end is declared before the transcript
                # finalizes — the reverse completion order.
                "done_delay": 1.6,
            },
        ]
        voice_server.turns = turn_specs
        # The transport declares "stopped speaking" from the queued
        # TTSStoppedFrame (which arrives with response.done) or, when the
        # queue has sat empty longer than this fallback, on its own. Turn
        # 3 holds response.done past the shrunken fallback so the reverse
        # completion order is deterministic.
        monkeypatch.setattr(base_output, "BOT_VAD_STOP_FALLBACK_SECS", 0.3)
        # Chunk ≈ 40 ms. Loud bursts trigger the server's turns; the gaps
        # of silence keep the runs apart (the first turn's playout, slowed
        # to 2.0 s by the write delay, drains before turn 2's audio).
        pattern = [(True, 5), (False, 55), (True, 5), (False, 55), (True, 5)]
        _, terminal, writes = await self._run(
            pipecat_mic, voice_server, turns=turn_specs, pattern=pattern, seconds=7.5
        )

        # The server generated exactly the scripted turns and the client
        # asked for nothing extra.
        assert voice_server.turns_emitted == 3, voice_server.turns_emitted
        assert voice_server.response_creates == 0, voice_server.response_creates

        # Every unique chunk reached the speaker exactly once, in order.
        stream = b"".join(audio for _, audio in writes)
        for spec in turn_specs:
            for chunk in spec["chunks"]:
                assert stream.count(chunk) == 1, (
                    f"a {len(chunk)}-byte chunk played "
                    f"{stream.count(chunk)} times — duplicated or lost audio"
                )
        assert stream.find(_turn_chunk(0)) < stream.find(_turn_chunk(1)), "played out of order"

        # The lifecycle events: one speaking run per turn, no duplicates.
        marks = [label for _, label in terminal.marks]
        assert marks.count("speaking") == 3, marks
        assert marks.count("playout-ended") == 3, marks
        assert marks.count("transcript-final") == 3, marks

        def mark_time(label: str, occurrence: int) -> float:
            return [t for t, name in terminal.marks if name == label][occurrence]

        def written_by(t: float) -> int:
            return sum(len(audio) for when, audio in writes if when <= t)

        # Turn 1: the transcript finalized while chunks were still queued
        # for playback — the old code declared the turn over right then.
        t1_final = mark_time("transcript-final", 0)
        t1_end = mark_time("playout-ended", 0)
        t1_bytes = sum(len(c) for c in turn_specs[0]["chunks"])
        assert t1_final < t1_end, "transcript finalized after its playout ended (unexpected)"
        assert written_by(t1_final) < t1_bytes, (
            "no audio remained queued when the turn's transcript finalized"
        )
        # Turn 2 (audio-only) began only after turn 1's playout had ended:
        # the status returned to listening in between and speaking started
        # again for the second turn.
        assert mark_time("speaking", 1) > t1_end
        # Turn 3: the held-back transcript.done finalized after the
        # playout had already ended — the reverse order still commits once.
        t3_final = mark_time("transcript-final", 2)
        t3_end = mark_time("playout-ended", 2)
        assert t3_end < t3_final, "expected playout to end before turn 3's transcript finalized"

        # Exactly one committed line per turn, in order — including the
        # audio-only fallback for the turn with no transcript.
        out = terminal._stream.getvalue()
        assert out.count("agent: Hello there") == 1, out
        assert out.count("agent: audio only") == 1, out
        assert out.count("agent: See you soon") == 1, out
        assert out.index("agent: Hello there") < out.index("agent: audio only") < out.index(
            "agent: See you soon"
        )



# --- The example's own speaker ----------------------------------------------


class TestSpeakerPlayback:
    """The example plays through its own speaker transport, no PyAudio."""

    async def test_the_reply_reaches_the_pw_play_speaker(
        self, pipecat_mic, voice_server, capsys, tmp_path, monkeypatch
    ):
        # A fake pw-play on PATH: the Linux speaker's device write is a file
        # here, so the test sees exactly the bytes the example plays.
        recording = tmp_path / "speaker.raw"
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        pw_play = fake_bin / "pw-play"
        pw_play.write_text('#!/bin/sh\nexec cat > "$SPEAKER_TEST_OUT"\n')
        pw_play.chmod(0o755)
        monkeypatch.setenv("SPEAKER_TEST_OUT", str(recording))
        monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")

        mic = _synthetic_mic_class(pipecat_mic)("auto")
        await pipecat_mic.run_session(
            mic,
            pipecat_mic.SpeakerOutput(),
            api_key=TEST_KEY,
            base_url=voice_server.url,
            session_seconds=2.0,
        )
        out = capsys.readouterr().out
        # The reply's audio went through the real output transport to the
        # device write — this file, not a test sink.
        assert TURN_AUDIO in recording.read_bytes()
        # The playout lifecycle still brackets the reply, and the bounded
        # session shut the capture and the speaker down.
        assert (
            out.index("mic: signal")
            < out.index("agent: reply")
            < out.index("limit reached, ending")
        )
        assert mic.stopped


def test_conversation_demands_the_key_before_capture(pipecat_mic, monkeypatch):
    # The service demands its key at construction, which happens after the
    # mic opens; main() checks the key first so a missing key does not
    # waste a capture session.
    monkeypatch.delenv("URUN_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["pipecat_mic"])
    with pytest.raises(SystemExit, match="URUN_API_KEY"):
        pipecat_mic.main()
