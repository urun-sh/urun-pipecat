#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Smoke tests for the local microphone example: import and construct offline.

The example runs against a real microphone and speaker, so these tests pin
the parts a consumer can check without hardware: the example imports, the
pipeline is the three-processor shape with the voice-agent service in the
middle, the application code opens no inference WebSocket itself, and a
failing mic capture ends the pipeline against a local fake session.
"""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from test_voice_service import TEST_KEY, FakeUrunVoiceServer
from urun_pipecat import DEFAULT_URUN_VOICE_MODEL, UrunRealtimeVoiceService

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "voice-agent-mic"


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
