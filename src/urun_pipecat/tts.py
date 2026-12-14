#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun TTS service for Pipecat.

Provides :class:`UrunTTSService`, a thin OpenAI-compatible TTS service for
the uRun inference endpoint (``https://inference.urun.sh/v1``) whose
``/v1/audio/speech`` lane serves 24 kHz mono PCM16 audio.
"""

import os
from collections.abc import AsyncGenerator

from loguru import logger
from openai import NOT_GIVEN, BadRequestError
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.services.openai.tts import OpenAITTSService, OpenAITTSSettings
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import assert_given

from urun_pipecat.llm import URUN_API_BASE_URL

DEFAULT_URUN_TTS_MODEL = "qwen3-tts-1.7b-base:bf16"
"""Default TTS model id (Qwen3-TTS 1.7B base, whose voice is fixed at deploy time)."""

DEFAULT_URUN_TTS_VOICE: str | None = None
"""Default voice: none, so the request omits the ``voice`` field.

The default model's voice is fixed at deploy time and it refuses a
per-request voice. For a model that takes one, pass any voice string: uRun
validates voices server-side against the model's published ``voices`` list
(``GET /v1/models``) and answers a ``400`` naming the accepted set, the one
canonical validation path.
"""

URUN_TTS_SAMPLE_RATE = 24000
"""uRun TTS audio sample rate in Hz (the speech lane's native output)."""


class UrunTTSService(OpenAITTSService):
    """An OpenAI-compatible TTS service for the uRun inference endpoint.

    Extends :class:`~pipecat.services.openai.tts.OpenAITTSService` to work
    with uRun's ``/v1/audio/speech`` lane (24 kHz mono PCM16). It handles:

    - The default uRun base URL (``https://inference.urun.sh/v1``), so no
      OpenAI credentials are ever needed.
    - A loud construction-time error when no uRun API key is available,
      rather than failing on the first request.
    - Defaults matching uRun's hosted TTS: model
      ``qwen3-tts-1.7b-base:bf16``, no voice (its voice is fixed at deploy
      time), 24 kHz sample rate.
    - Any voice string. uRun validates voices server-side against the
      model's published list and answers a ``400`` naming the accepted set,
      so this service does not copy the list client-side.
    - ``voice=None`` for models whose voice is fixed at deploy time: the
      request then carries no ``voice`` field, which those models require.
    - A ``start()`` warning when the pipeline's negotiated output rate is
      not 24 kHz: the service keeps the lane's native 24 kHz (its explicit
      default disables the base's adopt-the-pipeline-rate behaviour), so
      audio would be played mis-pitched in such a pipeline. This mirrors
      the base class's rate guard, worded for uRun.
    """

    Settings = OpenAITTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = URUN_API_BASE_URL,
        sample_rate: int | None = URUN_TTS_SAMPLE_RATE,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the UrunTTSService.

        Args:
            api_key: A uRun organization API key. Falls back to the
                ``URUN_API_KEY`` environment variable. Constructing the
                service without a key raises a ``ValueError``.
            base_url: Base URL of the uRun inference endpoint. Defaults to
                the hosted endpoint, ``https://inference.urun.sh/v1``.
            sample_rate: Output audio sample rate in Hz. Defaults to 24000,
                the uRun speech lane's native rate.
            settings: Runtime-updatable settings. Defaults to the uRun
                model/voice; a provided ``settings`` delta is applied on
                top of them and wins.

        Raises:
            ValueError: If no API key is available from ``api_key`` or the
                ``URUN_API_KEY`` environment variable.
        """
        resolved_api_key = api_key or os.environ.get("URUN_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "UrunTTSService requires a uRun API key: pass api_key=... or set "
                "the URUN_API_KEY environment variable."
            )

        # 1. uRun defaults; 2. the caller's settings delta wins over them.
        default_settings = self.Settings(
            model=DEFAULT_URUN_TTS_MODEL,
            voice=DEFAULT_URUN_TTS_VOICE,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            api_key=resolved_api_key,
            base_url=base_url,
            sample_rate=sample_rate,
            settings=default_settings,
            **kwargs,
        )

    async def start(self, frame: StartFrame):
        """Start the service, warning if the pipeline's audio rate is not 24 kHz.

        The constructor's explicit 24 kHz default disables the base's
        adopt-the-pipeline-rate behaviour (the service always labels its
        audio with the lane's native rate), so a pipeline negotiated at
        another rate would play the lane's physically-24-kHz audio
        mis-pitched with no warning. The base ``OpenAITTSService.start()``
        guards its own rate the same way; this restores that warning for
        the uRun lane.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)
        pipeline_rate = self.processor_setup.audio_out_sample_rate
        if pipeline_rate != URUN_TTS_SAMPLE_RATE:
            logger.warning(
                f"Urun TTS serves {URUN_TTS_SAMPLE_RATE}Hz audio. "
                f"Current pipeline rate of {pipeline_rate}Hz may cause issues."
            )

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using uRun's ``/v1/audio/speech`` lane.

        This is the base ``OpenAITTSService.run_tts`` with two changes. The
        client-side allowlist that rejects voices outside OpenAI's
        ``alloy``/``ash``/... list before any request is made is removed:
        uRun serves its own voices (``Ryan`` among them), and validates voice
        membership server-side against the model's published list, answering
        a ``400`` that names the accepted set — the one canonical validation
        path. And a ``None`` voice omits the ``voice`` field instead of
        failing, for models whose voice is fixed at deploy time (they answer
        a ``400`` to any per-request voice). Everything else (request shape,
        streaming, error frames) matches the base implementation; a server
        ``400`` additionally surfaces the server's own message rather than a
        generic one.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames containing the synthesized speech data.
        """
        voice = assert_given(self._settings.voice)
        try:
            # Setup API parameters
            create_params = {
                "input": text,
                "model": self._settings.model,
                # NOT_GIVEN drops the field from the request body.
                "voice": NOT_GIVEN if voice is None else voice,
                "response_format": "pcm",
            }

            if self._settings.instructions:
                create_params["instructions"] = self._settings.instructions

            if self._settings.speed:
                create_params["speed"] = self._settings.speed

            async with self._client.audio.speech.with_streaming_response.create(
                **create_params
            ) as r:
                if r.status_code != 200:
                    error = await r.text()
                    logger.error(
                        f"{self} error getting audio (status: {r.status_code}, error: {error})"
                    )
                    yield ErrorFrame(
                        error=f"Error getting audio (status: {r.status_code}, error: {error})"
                    )
                    return

                await self.start_tts_usage_metrics(text)

                CHUNK_SIZE = self.chunk_size

                async for chunk in r.iter_bytes(CHUNK_SIZE):
                    if len(chunk) > 0:
                        await self.stop_ttfb_metrics()
                        frame = TTSAudioRawFrame(chunk, self.sample_rate, 1, context_id=context_id)
                        yield frame
        except BadRequestError as e:
            # The server's own message (e.g. the accepted-voice set it names
            # in a 400) is what the caller needs to see; prefer it over the
            # generic exception text.
            body = getattr(e, "body", None)
            if isinstance(body, dict) and isinstance(body.get("error"), dict):
                message = body["error"].get("message") or str(e)
            else:
                message = getattr(e, "message", None) or str(e)
            yield ErrorFrame(error=f"uRun TTS request failed: {message}")
