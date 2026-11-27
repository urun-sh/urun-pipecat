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
import os
import struct
import sys
from pathlib import Path

import pytest
from pipecat.frames.frames import TTSAudioRawFrame, TTSTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from test_voice_service import (
    TEST_KEY,
    TURN_AUDIO,
    TURN_TEXT,
    FakeUrunVoiceServer,
    _wait_until,
)
from urun_pipecat import DEFAULT_URUN_VOICE_MODEL, UrunRealtimeVoiceService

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

    async def _emit_turn(self, websocket):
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
        # The milestones read, in order, as concise lines.
        assert (
            out.index("mic: streaming")
            < out.index("mic: signal")
            < out.index("agent: reply")
            < out.index("limit reached, ending")
        )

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

