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
replies or never connects.
"""

import asyncio
import importlib.util
import io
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
from pipecat.workers.runner import WorkerRunner

from test_voice_service import (
    TEST_KEY,
    TURN_AUDIO,
    TURN_TEXT,
    FakeUrunVoiceServer,
    _wait_until,
)
from urun_pipecat import (
    DEFAULT_URUN_STT_MODEL,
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


class TestProbeSuppression:
    """The PyAudio probe silences only the known chatter, and replays the
    rest even when the probed initialization raises — the fd-2 swap must
    never swallow a diagnostic the operator needs."""

    KNOWN_CHATTER = b"ALSA lib pcm probe line\nJackShmReadWritePtr::Init\n"
    REAL_DIAGNOSTIC = b"a real diagnostic the operator must see\n"

    def _make_noise(self):
        os.write(2, self.KNOWN_CHATTER + self.REAL_DIAGNOSTIC)

    def test_known_chatter_is_filtered(self, pipecat_mic, capfd):
        with pipecat_mic.quiet_portaudio_probe():
            self._make_noise()
        err = capfd.readouterr().err
        assert "ALSA lib" not in err
        assert "JackShmReadWritePtr" not in err
        assert self.REAL_DIAGNOSTIC.decode() in err

    def test_diagnostics_replay_when_initialization_raises(self, pipecat_mic, capfd):
        class Boom(Exception):
            pass

        with pytest.raises(Boom):
            with pipecat_mic.quiet_portaudio_probe():
                self._make_noise()
                raise Boom("speaker initialization failed")
        # The replay lives in the finally: the unrecognized diagnostic the
        # captured window held must surface even though the body raised.
        assert self.REAL_DIAGNOSTIC.decode() in capfd.readouterr().err


class FakeCaptions:
    """The caption session's contract, as the wiring consumes it: a
    synchronous non-blocking feed, a fire-and-forget start, a bounded stop,
    and interim/final callbacks — with the dial itself happening in the
    background, like the real module's."""

    def __init__(self, *, on_event, on_error=None, dial_seconds=30.0):
        self.on_event = on_event
        self.on_error = on_error
        self.dial_seconds = dial_seconds
        self.fed: list[bytes] = []
        self.started = False
        self.stopped = False

    def feed(self, chunk: bytes):
        self.fed.append(chunk)

    async def start(self):
        self.started = True
        # The real module dials the STT endpoint in a background task and
        # returns immediately; this hang stands in for an unresponsive one.
        self._dial = asyncio.create_task(asyncio.sleep(self.dial_seconds))

    async def stop(self):
        self.stopped = True
        self._dial.cancel()


class TestCaptionsWiring:
    """The caption lane hangs off the same capture, off the voice path."""

    async def test_captured_chunks_fan_out_to_the_caption_feed(
        self, pipecat_mic, voice_server, capsys
    ):
        events: list[tuple[str, bool]] = []
        captions = FakeCaptions(on_event=lambda text, final: events.append((text, final)))
        mic = _synthetic_mic_class(pipecat_mic)("auto")
        terminal = pipecat_mic.VoiceTerminal(stream=io.StringIO(), is_tty=False)
        await pipecat_mic.run_session(
            mic,
            RecordingSink(),
            api_key=TEST_KEY,
            base_url=voice_server.url,
            terminal=terminal,
            captions=captions,
            session_seconds=1.0,
        )
        # The same capture fed both lanes...
        assert voice_server.appended_audio
        assert captions.fed == voice_server.appended_audio
        # ...the caption lane started without blocking and was stopped.
        assert captions.started and captions.stopped

    async def test_no_captions_means_no_tap_and_no_feed(
        self, pipecat_mic, voice_server, capsys
    ):
        mic = _synthetic_mic_class(pipecat_mic)("auto")
        await pipecat_mic.run_session(
            mic,
            RecordingSink(),
            api_key=TEST_KEY,
            base_url=voice_server.url,
            session_seconds=0.8,
        )
        transport = _pipeline_transport(pipecat_mic)
        assert transport._tap is None

    async def test_an_unresponsive_caption_lane_never_delays_the_voice_reply(
        self, pipecat_mic, voice_server, capsys
    ):
        # The caption module dials in the background; even a dial that
        # hangs for the whole session must not delay the voice session's
        # readiness or its reply.
        captions = FakeCaptions(on_event=lambda text, final: None, dial_seconds=60.0)
        mic = _synthetic_mic_class(pipecat_mic)("auto")
        sink = RecordingSink()
        await pipecat_mic.run_session(
            mic,
            sink,
            api_key=TEST_KEY,
            base_url=voice_server.url,
            captions=captions,
            session_seconds=1.0,
        )
        audio = b"".join(f.audio for f in sink.received if isinstance(f, TTSAudioRawFrame))
        assert TURN_AUDIO in audio
        assert captions.fed

    async def test_captions_and_session_states_reach_the_terminal(
        self, pipecat_mic, voice_server, capsys
    ):
        buffer = io.StringIO()
        terminal = pipecat_mic.VoiceTerminal(stream=buffer, is_tty=False)
        captions = FakeCaptions(
            on_event=lambda text, final: terminal.on_user_caption(text, final)
        )
        mic = _synthetic_mic_class(pipecat_mic)("auto", speak_chunks=0)
        await pipecat_mic.run_session(
            mic,
            RecordingSink(),
            api_key=TEST_KEY,
            base_url=voice_server.url,
            terminal=terminal,
            captions=captions,
            session_seconds=1.0,
        )
        out = buffer.getvalue()
        # The voice session's status line. The mic stays silent, so the
        # session's ready state is reached and printed before anything
        # supersedes it.
        assert "session: ready" in out
        assert "limit reached, ending" in out
        # ...and the caption lane's user turn, as the wiring delivered it.
        captions.on_event("What is two plus three?", True)
        assert "you: What is two plus three?" in buffer.getvalue()

    async def test_the_real_caption_lane_never_touches_the_voice_path(
        self, pipecat_mic, voice_server, capsys
    ):
        # The real captions module — the one the wheel ships — wired the
        # way main() wires it, against a dial that can never connect. The
        # voice session must neither wait on it nor fail with it, and the
        # bounded stop must come back.
        captions_mod = _load("captions_module", EXAMPLE_DIR / "captions.py")
        events: list[tuple[str, bool]] = []
        errors: list[str] = []
        captions = captions_mod.build_captions(
            api_key=TEST_KEY,
            base_url="ws://127.0.0.1:1/v1/realtime",
            on_event=lambda text, final: events.append((text, final)),
            on_error=errors.append,
        )
        mic = _synthetic_mic_class(pipecat_mic)("auto")
        sink = RecordingSink()
        await pipecat_mic.run_session(
            mic,
            sink,
            api_key=TEST_KEY,
            base_url=voice_server.url,
            captions=captions,
            session_seconds=1.0,
        )
        audio = b"".join(f.audio for f in sink.received if isinstance(f, TTSAudioRawFrame))
        assert TURN_AUDIO in audio
        # The wiring stopped the lane, which never raised past the
        # session: single-shot closed, no task left running.
        assert captions._closed and captions._task is None
        # Whatever the dead dial reported stayed on the caption lane's
        # own error callback, pre-labeled: the lane owns the "captions:"
        # label for everything it forwards, so the terminal can show its
        # notes as caption-lane notes.
        assert all(message.startswith("captions:") for message in errors)

    async def test_an_http_402_disables_captions_on_the_first_refusal(
        self, pipecat_mic, voice_server, capsys
    ):
        # A payment/quota refusal must not retry: captions disable on the
        # first refusal — one STT upgrade, one actionable notice — and the
        # voice session runs to its bounded end untouched.
        import test_stt_service

        stt = await test_stt_service.FakeUrunRealtimeServer(
            model=DEFAULT_URUN_STT_MODEL, api_key=TEST_KEY, refuse_with=402
        ).start()
        try:
            captions_mod = _load("captions_module", EXAMPLE_DIR / "captions.py")
            events: list[tuple[str, bool]] = []
            errors: list[str] = []
            terminal = pipecat_mic.VoiceTerminal(stream=io.StringIO(), is_tty=False)

            def on_caption_error(message: str):
                errors.append(message)
                terminal.on_caption_error(message)

            captions = captions_mod.build_captions(
                api_key=TEST_KEY,
                base_url=stt.url,
                on_event=lambda text, final: events.append((text, final)),
                on_error=on_caption_error,
            )
            mic = _synthetic_mic_class(pipecat_mic)("auto")
            sink = RecordingSink()
            await pipecat_mic.run_session(
                mic,
                sink,
                api_key=TEST_KEY,
                base_url=voice_server.url,
                terminal=terminal,
                captions=captions,
                session_seconds=1.0,
            )
            audio = b"".join(
                f.audio for f in sink.received if isinstance(f, TTSAudioRawFrame)
            )
            assert TURN_AUDIO in audio, "a refused caption lane broke the voice session"
            # One refusal, not a retry loop: one upgrade reached the server.
            assert len(stt.upgrades) == 1, stt.upgrades
            # Exactly one actionable notice, and nothing else.
            assert len(errors) == 1, errors
            assert errors[0].startswith("captions"), errors
            assert "402" in errors[0], errors
            # The lane is closed for good: feeding it afterwards is a no-op.
            assert captions._closed and captions._task is None
            out = terminal._stream.getvalue()
            assert out.count("captions disabled") == 1, out
            assert "limit reached, ending" in out
        finally:
            await stt.close()

    async def test_a_queued_dial_shows_in_the_terminal(self, pipecat_mic, capsys):
        server = await FakeUrunVoiceServer(
            model=DEFAULT_URUN_VOICE_MODEL, api_key=TEST_KEY
        ).start()
        server.admission = {
            "type": "urun.admission",
            "event_id": "srv_admission",
            "status": "waiting",
            "reason": "capacity",
        }
        try:
            buffer = io.StringIO()
            terminal = pipecat_mic.VoiceTerminal(stream=buffer, is_tty=False)
            mic = _synthetic_mic_class(pipecat_mic)("auto", speak_chunks=0)
            await pipecat_mic.run_session(
                mic,
                RecordingSink(),
                api_key=TEST_KEY,
                base_url=server.url,
                terminal=terminal,
                session_seconds=1.0,
            )
            out = buffer.getvalue()
            assert "session: queued (capacity)" in out
            assert "session: ready" in out
        finally:
            await server.close()


def _pipeline_transport(pipecat_mic):
    """The MicInputTransport of a freshly built pipeline, for wiring checks."""
    mic = pipecat_mic.MicStream("auto")
    pipeline = pipecat_mic.build_pipeline(mic, FrameProcessor(), api_key="urun_sk_dummy")
    (transport_input,) = [
        p for p in pipeline.processors if isinstance(p, pipecat_mic.MicInputTransport)
    ]
    return transport_input


class TestQuietLogs:
    """Quiet by default: caption-lane STT chatter stays off the console,
    voice diagnostics stay on."""

    def test_caption_lane_noise_is_dropped_and_voice_kept(self, pipecat_mic):
        drop = pipecat_mic._drop_caption_lane_logs
        # The caption lane's records all name STT: its service, its
        # refusals, its retries, its drains.
        for message in (
            "UrunSTTService#0 connection lasted only 0.0s (1/3 consecutive quick failures)",
            "UrunSTTService#0 reconnecting, attempt 2",
            "Error connecting to OpenAI Realtime STT: rejected: HTTP 402",
            "PipelineWorker#1: ErrorFrame#1(error: ...Realtime STT: HTTP 402)",
        ):
            assert drop({"message": message}) is False, message
        # The voice session's records never mention STT.
        for message in (
            "UrunRealtimeVoiceService#1 websocket reconnection failed verification",
            "Error connecting to OpenAI Realtime voice: rejected: HTTP 500",
        ):
            assert drop({"message": message}) is True, message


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
            super().__init__(pipecat_mic.TRANSPORT_PARAMS)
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

