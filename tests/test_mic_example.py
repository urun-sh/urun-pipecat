#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Smoke tests for the local microphone example: import and construct offline.

The example runs against a real microphone and speaker, so these tests pin
the parts a consumer can check without hardware: the example imports, the
pipeline is the three-processor shape with the voice-agent service in the
middle, and the application code opens no inference WebSocket itself.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
from pipecat.processors.frame_processor import FrameProcessor

from urun_pipecat import UrunRealtimeVoiceService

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

    def test_build_pipeline_offline(self, pipecat_mic):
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
