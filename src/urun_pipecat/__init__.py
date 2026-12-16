#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun LLM, STT, TTS and voice-agent services for Pipecat.

Provides :class:`UrunLLMService`, an OpenAI-compatible LLM service for the
uRun inference endpoint (``https://inference.urun.sh/v1``) that streams model
reasoning as Pipecat thought frames, :class:`UrunSTTService`, a streaming
speech-to-text service over uRun's realtime transcription session,
:class:`UrunTTSService`, a thin OpenAI-compatible TTS service for the same
endpoint's ``/v1/audio/speech`` lane, and :class:`UrunRealtimeVoiceService`,
a combined speech-to-speech service over uRun's ``voice-agent`` realtime
session — plus :func:`UrunColocated`, which wraps a voice pipeline built from
those (or equivalent) services onto one uRun speech-to-speech session, so the
three models share one GPU stack behind a single duplex connection instead of
three network lanes.
"""

from urun_pipecat.colocated import (
    URUN_COLOCATED_SAMPLE_RATE,
    URUN_LIVE_SESSIONS_PATH,
    URUN_S2S_POOL,
    UrunColocated,
    UrunColocatedSession,
    UrunColocationError,
)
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
from urun_pipecat.voice import (
    DEFAULT_URUN_VOICE_MODEL,
    URUN_VOICE_SAMPLE_RATE,
    TranscriptPreviewResult,
    UrunRealtimeVoiceService,
)

__all__ = [
    "DEFAULT_URUN_MODEL",
    "DEFAULT_URUN_STT_MODEL",
    "DEFAULT_URUN_TTS_MODEL",
    "DEFAULT_URUN_TTS_VOICE",
    "DEFAULT_URUN_VOICE_MODEL",
    "URUN_API_BASE_URL",
    "URUN_COLOCATED_SAMPLE_RATE",
    "URUN_LIVE_SESSIONS_PATH",
    "URUN_REALTIME_URL",
    "URUN_S2S_POOL",
    "URUN_TTS_SAMPLE_RATE",
    "URUN_VOICE_PROFILE_HEADER",
    "URUN_VOICE_PROFILE_VALUE",
    "URUN_VOICE_SAMPLE_RATE",
    "TranscriptPreviewResult",
    "UrunColocated",
    "UrunColocatedSession",
    "UrunColocationError",
    "UrunLLMService",
    "UrunRealtimeVoiceService",
    "UrunSTTService",
    "UrunTTSService",
]

__version__ = "0.1.4"
