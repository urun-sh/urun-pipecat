#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun LLM, STT and TTS services for Pipecat.

Provides :class:`UrunLLMService`, an OpenAI-compatible LLM service for the
uRun inference endpoint (``https://inference.urun.sh/v1``) that streams model
reasoning as Pipecat thought frames, :class:`UrunSTTService`, a streaming
speech-to-text service over uRun's realtime transcription session, and
:class:`UrunTTSService`, a thin OpenAI-compatible TTS service for the same
endpoint's ``/v1/audio/speech`` lane.
"""

from urun_pipecat.llm import (
    DEFAULT_URUN_MODEL,
    URUN_API_BASE_URL,
    URUN_VOICE_PROFILE_HEADER,
    URUN_VOICE_PROFILE_VALUE,
    UrunLLMService,
)
from urun_pipecat.stt import (
    DEFAULT_URUN_STT_MODEL,
    URUN_REALTIME_URL,
    UrunSTTService,
)
from urun_pipecat.tts import (
    DEFAULT_URUN_TTS_MODEL,
    DEFAULT_URUN_TTS_VOICE,
    URUN_TTS_SAMPLE_RATE,
    UrunTTSService,
)

__all__ = [
    "DEFAULT_URUN_MODEL",
    "DEFAULT_URUN_STT_MODEL",
    "DEFAULT_URUN_TTS_MODEL",
    "DEFAULT_URUN_TTS_VOICE",
    "URUN_API_BASE_URL",
    "URUN_REALTIME_URL",
    "URUN_TTS_SAMPLE_RATE",
    "URUN_VOICE_PROFILE_HEADER",
    "URUN_VOICE_PROFILE_VALUE",
    "UrunLLMService",
    "UrunSTTService",
    "UrunTTSService",
]

__version__ = "0.1.0"
