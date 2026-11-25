#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared configuration for the uRun Pipecat examples.

Every example builds the same three uRun services (LLM, STT, TTS) from the
same environment variables, so the resolution lives here once: this module
turns the ``URUN_*`` environment into service constructors, with every
knob overridable. That is also how the tests target the examples at local
fakes of the lanes instead of the hosted endpoint.
"""

import os
from dataclasses import dataclass

from urun_pipecat import (
    DEFAULT_URUN_MODEL,
    DEFAULT_URUN_STT_MODEL,
    DEFAULT_URUN_TTS_MODEL,
    DEFAULT_URUN_TTS_VOICE,
    URUN_API_BASE_URL,
    URUN_REALTIME_URL,
    UrunLLMService,
    UrunSTTService,
    UrunTTSService,
)

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant in a voice conversation. Your "
    "responses will be spoken aloud, so avoid emojis, bullet "
    "points, or other formatting that can't be spoken. Respond to "
    "what the user said in a creative, helpful, and brief way."
)


@dataclass
class ExampleConfig:
    """Everything an example needs to construct the three uRun services.

    ``api_key`` is required by every service. The remaining fields are
    optional overrides: ``None`` (or empty) means "use the service
    default".
    """

    api_key: str
    # Base URL of the chat and speech lanes (``https://host/v1``); one
    # deployment serves both, so one override covers LLM and TTS.
    base_url: str | None = None
    # Base URL of the realtime transcription lane (``wss://...``), when it
    # is not reachable through the chat/speech base.
    stt_base_url: str | None = None
    chat_model: str | None = None
    tts_model: str | None = None
    stt_model: str | None = None

    @classmethod
    def from_env(cls) -> "ExampleConfig":
        """Read the configuration from the environment.

        ``URUN_API_KEY`` is the only required variable; every other
        ``URUN_*`` variable is an optional override of the same name.
        """
        return cls(
            api_key=os.environ.get("URUN_API_KEY", ""),
            base_url=os.environ.get("URUN_BASE_URL") or None,
            stt_base_url=os.environ.get("URUN_STT_BASE_URL") or None,
            chat_model=os.environ.get("URUN_MODEL") or None,
            tts_model=os.environ.get("URUN_TTS_MODEL") or None,
            stt_model=os.environ.get("URUN_STT_MODEL") or None,
        )


def build_services(
    config: ExampleConfig, *, system_instruction: str | None = None
) -> tuple[UrunLLMService, UrunSTTService, UrunTTSService]:
    """Construct the three uRun services from the config.

    Offline-safe: constructing a service opens no connection; the first
    network call happens when the pipeline runs.
    """
    llm_settings = UrunLLMService.Settings(model=config.chat_model or DEFAULT_URUN_MODEL)
    if system_instruction is not None:
        llm_settings.system_instruction = system_instruction

    llm = UrunLLMService(
        api_key=config.api_key,
        base_url=config.base_url or URUN_API_BASE_URL,
        settings=llm_settings,
    )

    # uRun's realtime transcription session has no server-side VAD: turn
    # boundaries are the pipeline's local VAD's to declare, and the
    # service commits on them. Examples must keep ``turn_detection`` off
    # (the service default) and wire a VAD analyzer into the user context
    # aggregator — see ``build_user_aggregator`` users in the examples.
    stt = UrunSTTService(
        api_key=config.api_key,
        base_url=config.stt_base_url or URUN_REALTIME_URL,
        settings=UrunSTTService.Settings(
            model=config.stt_model or DEFAULT_URUN_STT_MODEL,
        ),
    )

    tts = UrunTTSService(
        api_key=config.api_key,
        base_url=config.base_url or URUN_API_BASE_URL,
        settings=UrunTTSService.Settings(
            model=config.tts_model or DEFAULT_URUN_TTS_MODEL,
            voice=DEFAULT_URUN_TTS_VOICE,
        ),
    )

    return llm, stt, tts
