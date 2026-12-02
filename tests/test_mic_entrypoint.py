#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pins the demo's own entry point, not just the pieces it is built from.

The 0.1.1 wheel shipped a microphone example that crashed on launch with
``AttributeError: 'SpeakerOutput' object has no attribute 'output'``: the
speaker rewrite replaced the object that handed back a transport with the
transport itself, and the call site inside ``main_async`` still said
``speaker.output()``. Every other test in this file built the pipeline
directly, so nothing executed the path a customer takes first.

This test runs ``main()`` with a synthetic microphone, a stubbed session and
the real speaker transport, and asserts that what reaches ``run_session`` is
a frame processor — the speaker itself — so a call site that dereferences a
method the class does not have fails here instead of in a user's terminal.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pipecat.processors.frame_processor import FrameProcessor

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "voice-agent-mic"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def pipecat_mic():
    sys.path.insert(0, str(EXAMPLE_DIR))
    try:
        yield _load("pipecat_mic_entrypoint", EXAMPLE_DIR / "pipecat_mic.py")
    finally:
        sys.path.remove(str(EXAMPLE_DIR))


class _FakeMic:
    """Capture stand-in: starts, yields nothing, stops."""

    def __init__(self, device: str) -> None:
        self.device = device

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def chunks(self):
        if False:  # pragma: no cover - an async generator that yields nothing
            yield b""


def test_main_reaches_run_session_with_the_speaker_transport(pipecat_mic, monkeypatch):
    received = {}

    async def fake_run_session(mic, speaker, **kwargs):
        received["mic"] = mic
        received["speaker"] = speaker
        received["kwargs"] = kwargs

    monkeypatch.setenv("URUN_API_KEY", "urun_sk_test")
    monkeypatch.setattr(sys, "argv", ["pipecat_mic.py"])
    monkeypatch.setattr(pipecat_mic, "MicStream", _FakeMic)
    monkeypatch.setattr(pipecat_mic, "run_session", fake_run_session)
    monkeypatch.setattr(pipecat_mic, "VoiceTerminal", lambda: SimpleNamespace())
    monkeypatch.setattr(pipecat_mic, "select_microphone", lambda: "auto")

    pipecat_mic.main()

    speaker = received["speaker"]
    assert isinstance(speaker, FrameProcessor), (
        "run_session must receive the speaker transport itself; passing a "
        "method of it was the 0.1.1 crash"
    )
    assert isinstance(received["mic"], _FakeMic)
    assert "terminal" in received["kwargs"]
