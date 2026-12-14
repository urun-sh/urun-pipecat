#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for UrunTTSService.

Runs the service against a local aiohttp fake of uRun's
``/v1/audio/speech`` lane: PCM16 audio on success, the OpenAI error
envelope on a 400, per the uRun inference API contract.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from aiohttp import web
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import run_test

from urun_pipecat import (
    DEFAULT_URUN_TTS_MODEL,
    DEFAULT_URUN_TTS_VOICE,
    URUN_TTS_SAMPLE_RATE,
    UrunTTSService,
)

REQUEST_BODIES: list[dict] = []
"""Bodies received by the fake server, for request-shape assertions."""

AUDIO = bytes(range(256)) * 4
"""Fake 24 kHz mono PCM16 payload served on success."""

BAD_VOICE_MESSAGE = (
    "voice 'Zed' is not supported (must be one of: Aria, Brian, Ryan)"
)

FIXED_VOICE_MODEL = "qwen3-tts-1.7b-base:bf16"
"""A model whose voice is fixed at deploy time: it refuses any ``voice``."""

FIXED_VOICE_MESSAGE = (
    "this model does not accept a per-request voice; its voice is fixed at deploy time"
)


@pytest.fixture
async def urun_tts_server():
    """A local fake of the uRun ``/v1/audio/speech`` lane."""
    REQUEST_BODIES.clear()

    async def handler(request: web.Request) -> web.Response:
        REQUEST_BODIES.append(await request.json())
        if request.headers.get("Authorization") == "Bearer wrong-key":
            return web.json_response(
                {
                    "error": {
                        "message": "Invalid API key provided.",
                        "type": "invalid_request_error",
                    }
                },
                status=401,
            )
        if REQUEST_BODIES[0].get("voice") == "Zed":
            return web.Response(
                status=400,
                body=json.dumps(
                    {
                        "error": {
                            "message": BAD_VOICE_MESSAGE,
                            "type": "invalid_request_error",
                        }
                    }
                ),
                content_type="application/json",
            )
        if REQUEST_BODIES[0].get("model") == FIXED_VOICE_MODEL and "voice" in REQUEST_BODIES[0]:
            return web.json_response(
                {
                    "error": {
                        "message": FIXED_VOICE_MESSAGE,
                        "type": "invalid_request_error",
                    }
                },
                status=400,
            )
        return web.Response(body=AUDIO, content_type="audio/pcm")

    app = web.Application()
    app.router.add_post("/v1/audio/speech", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]

    class Server:
        async def speech_url(self) -> str:
            return f"http://127.0.0.1:{port}/v1"

        async def close(self) -> None:
            await runner.cleanup()

    server = Server()
    yield server
    await server.close()


async def _run_tts(service: UrunTTSService, text: str = "Hello there.") -> tuple:
    return await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text=text, append_to_context=False)],
        send_end_frame=True,
        start_timeout=5.0,
    )


@contextmanager
def _capture_warnings() -> Iterator[list[str]]:
    """Capture loguru WARNING-level messages emitted inside the block."""
    records: list[str] = []
    sink_id = logger.add(records.append, level="WARNING")
    try:
        yield records
    finally:
        logger.remove(sink_id)


class TestConstruction:
    async def test_missing_api_key_raises_at_construction(self, monkeypatch):
        monkeypatch.delenv("URUN_API_KEY", raising=False)
        with pytest.raises(ValueError, match="URUN_API_KEY"):
            UrunTTSService()

    async def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_env")
        service = UrunTTSService()
        assert service._settings.model == DEFAULT_URUN_TTS_MODEL
        assert service._settings.voice == DEFAULT_URUN_TTS_VOICE

    async def test_defaults(self):
        service = UrunTTSService(api_key="urun_sk_x")
        assert service._settings.model == DEFAULT_URUN_TTS_MODEL
        assert service._settings.voice == DEFAULT_URUN_TTS_VOICE

    async def test_settings_delta_wins_over_defaults(self):
        service = UrunTTSService(
            api_key="urun_sk_x",
            settings=UrunTTSService.Settings(voice="Aria"),
        )
        assert service._settings.model == DEFAULT_URUN_TTS_MODEL
        assert service._settings.voice == "Aria"


class TestStartRateWarning:
    async def test_start_warns_when_pipeline_rate_differs_from_lane_rate(self):
        # The explicit 24 kHz default keeps the lane's native rate instead
        # of adopting the pipeline's (the base class's behaviour), so a
        # 16 kHz pipeline would play the 24 kHz audio mis-pitched; start()
        # must warn, like the base's own guard does for its rate.
        service = UrunTTSService(api_key="urun_sk_x")
        with _capture_warnings() as warnings:
            await run_test(
                service,
                frames_to_send=[],
                send_end_frame=True,
                pipeline_params=PipelineParams(audio_out_sample_rate=16000),
                start_timeout=5.0,
            )
        assert any(
            f"{URUN_TTS_SAMPLE_RATE}Hz" in w and "16000Hz" in w for w in warnings
        )

    async def test_start_does_not_warn_at_lane_rate(self):
        service = UrunTTSService(api_key="urun_sk_x")
        with _capture_warnings() as warnings:
            await run_test(
                service,
                frames_to_send=[],
                send_end_frame=True,
                pipeline_params=PipelineParams(
                    audio_out_sample_rate=URUN_TTS_SAMPLE_RATE
                ),
                start_timeout=5.0,
            )
        assert not [w for w in warnings if "Urun TTS" in w]


class TestSynthesis:
    async def test_defaults_reach_server_and_yield_audio(self, urun_tts_server):
        service = UrunTTSService(
            api_key="urun_sk_x",
            base_url=await urun_tts_server.speech_url(),
        )

        down, _ = await _run_tts(service)

        # The request reached the server with the uRun default model and no
        # voice field: the default model's voice is fixed at deploy time.
        assert len(REQUEST_BODIES) == 1
        body = REQUEST_BODIES[0]
        assert DEFAULT_URUN_TTS_VOICE is None
        assert "voice" not in body
        assert body["model"] == DEFAULT_URUN_TTS_MODEL
        assert body["input"] == "Hello there."
        assert body["response_format"] == "pcm"

        audio = b"".join(
            f.audio for f in down if isinstance(f, TTSAudioRawFrame)
        )
        assert audio == AUDIO
        frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert frames[0].sample_rate == URUN_TTS_SAMPLE_RATE

    async def test_server_400_surfaces_as_error_frame_with_message(
        self, urun_tts_server
    ):
        service = UrunTTSService(
            api_key="urun_sk_x",
            base_url=await urun_tts_server.speech_url(),
            settings=UrunTTSService.Settings(voice="Zed"),
        )

        down, up = await _run_tts(service)

        assert REQUEST_BODIES[0]["voice"] == "Zed"
        # Error frames are pushed upstream as well as downstream; at least
        # one must carry the server's own 400 message verbatim.
        errors = [f for f in [*down, *up] if isinstance(f, ErrorFrame)]
        assert errors
        assert any(BAD_VOICE_MESSAGE in f.error for f in errors)
        assert not any(isinstance(f, TTSAudioRawFrame) for f in down)

    async def test_none_voice_omits_the_field_for_fixed_voice_models(
        self, urun_tts_server
    ):
        # A fixed-voice model refuses any voice field, so voice=None must
        # leave it out of the request rather than fail client-side.
        service = UrunTTSService(
            api_key="urun_sk_x",
            base_url=await urun_tts_server.speech_url(),
            settings=UrunTTSService.Settings(model=FIXED_VOICE_MODEL, voice=None),
        )

        down, up = await _run_tts(service)

        assert "voice" not in REQUEST_BODIES[0]
        assert not [f for f in [*down, *up] if isinstance(f, ErrorFrame)]
        audio = b"".join(f.audio for f in down if isinstance(f, TTSAudioRawFrame))
        assert audio == AUDIO

    async def test_bad_key_refusal_surfaces_error_frame(
        self, urun_tts_server
    ):
        # A refused key must surface as an ErrorFrame, never as silence and
        # never as audio.
        service = UrunTTSService(
            api_key="wrong-key",
            base_url=await urun_tts_server.speech_url(),
        )

        down, up = await _run_tts(service)

        errors = [f for f in [*down, *up] if isinstance(f, ErrorFrame)]
        assert errors, "the 401 refusal must surface as an ErrorFrame, never silence"
        assert any("401" in (f.error or "") for f in errors)
        assert not any(isinstance(f, TTSAudioRawFrame) for f in down)
