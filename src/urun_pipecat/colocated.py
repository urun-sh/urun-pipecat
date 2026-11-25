#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun colocated voice pipeline for Pipecat.

Provides :func:`UrunColocated`, the wrap-a-pipeline helper that moves a
Pipecat voice pipeline (STT → LLM → TTS) onto one uRun speech-to-speech
session, and :class:`UrunColocatedSession`, the session service the
wrapped pipeline runs on.

A standalone Pipecat voice pipeline drives three network lanes — a
realtime transcription session, a chat-completions stream, a speech
synthesis call — so every turn pays three round trips and the three
models sit on three serving stacks. uRun's ``s2s`` pool colocates the
three on one GPU stack behind a single duplex session (the GPT-Live
``session.*`` protocol on ``/v1/live/sessions``): audio goes up one
socket, transcripts and speech come back down it, and the models share
weights' memory instead of three HTTP lanes.

Wrapping is recognition, not rewriting::

    pipeline = UrunColocated(pipeline)

The matcher reads the pipeline's *behaviour* — the models the services
are plumbed to use and the hosts they point at — never their class
names, so an app that already points stock OpenAI-shaped services at
uRun wraps exactly as well as one using this package's services. When
the pipeline cannot be colocated the wrap raises
:class:`UrunColocationError` and the original pipeline is untouched:
the application owns the fallback (log it, then run the standalone
pipeline — see the colocated example), never the library.
"""

import asyncio
import base64
import json
import os
import re
from collections import deque
from urllib.parse import urlparse, urlunparse

from loguru import logger
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline, PipelineSink, PipelineSource
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregator,
)

# ``FrameDirection`` lives here on newer pipecat and is re-exported by this
# module on the 1.11 floor, so this one import spans the supported range.
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService, WebsocketSTTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

URUN_S2S_POOL = "s2s"
"""The model-name pool the colocated session dials.

``s2s`` is the catalog row the hub serves today; the member that owns
the cascade also answers its long spelling ``voice-cascade``. The dial
``<pool>/<tok>/<tok>/<tok>`` is order-free — each token belongs to
exactly one slot — but this package always pins all three tokens
explicitly so the dial names exactly the models the app was running,
never a pool default that could change under it.
"""

URUN_LIVE_SESSIONS_PATH = "/v1/live/sessions"
"""The GPT-Live duplex session surface (WebSocket upgrade, Bearer auth)."""

URUN_COLOCATED_SAMPLE_RATE = 24000
"""The session's audio rate in Hz, both directions (mono PCM16)."""

_CLOSE_ACK_TIMEOUT = 5.0
"""Seconds ``stop`` waits for the server's ``session.closed`` ack.

The GPT-Live contract says to keep the transport open until the ack —
it carries the final usage snapshot — so the graceful end waits for it
before tearing the socket down. Past the wait the teardown proceeds and
the miss is reported loudly: the server may never have finalized the
session's usage.
"""

_PENDING_AUDIO_MAX_BYTES = 10 * URUN_COLOCATED_SAMPLE_RATE * 2
"""Held-back audio cap before ``session.started``, in bytes.

Audio that reaches the server before ``session.started`` is dropped
server-side — the hub's front door refuses anything but a
``session.start`` as the first frame — so the service holds early
chunks back until the session confirms. The queue bridges the
sub-second connect window; ten seconds of speech means the session
never came up, and the service fails loudly instead of silently
banking an unbounded backlog.
"""

_STARTUP_CONFIRM_TIMEOUT = 10.0
"""Wall-clock seconds the session waits for ``session.started``.

The audio cap above only trips while speech keeps arriving; a silent
caller could otherwise wait forever on a session whose confirmation
never comes. Ten wall-clock seconds — the same budget the cap allots —
is a dead session, not a slow one, and the deadline fails it the same
loud, terminal way.
"""

_COLOCATABLE_STT: dict[str, str] = {
    "parakeet-tdt-0.6b-v3": "parakeet-tdt-0.6b-v3",
    "whisper-large-v3-turbo": "whisper-large-v3-turbo",
    "qwen3-asr-1.7b": "qwen3-asr-1.7b",
}
"""Standalone STT model ids (``:quant`` suffix stripped) the ``s2s`` pool
has an ASR slot for, mapped to the slot token the dial carries."""

_COLOCATABLE_LLM: dict[str, str] = {
    "qwen3.8-27b": "qwen3.8-27b",
    "gemma-4-12b": "gemma-4-12b",
    "phonellm-mini-alpha-2-nvfp4": "phonellm-mini-alpha-2-nvfp4",
}
"""Standalone LLM model ids (``:quant`` suffix stripped) the ``s2s`` pool
has a brain slot for, mapped to the slot token the dial carries."""

_COLOCATABLE_TTS: dict[str, str] = {
    "qwen3-tts-1.7b-base": "qwen3-tts-1.7b-base",
    "qwen3-tts-customvoice": "qwen3-tts-1.7b-base",
    "qwen3-tts-voicedesign": "qwen3-tts-1.7b-base",
    "kokoro-82m": "kokoro-82m",
    "breeze-tts-2": "breeze-tts-2",
}
"""Standalone TTS model ids (``:quant`` suffix stripped) the ``s2s`` pool
has a mouth slot for, mapped to the slot token the dial carries. The
qwen3 TTS family shares one slot: the voice-bearing customvoice and
voicedesign cards speak through the same weights as ``qwen3-tts-1.7b-base``,
so they colocate onto it.
"""


class UrunColocationError(ValueError):
    """The pipeline cannot be colocated onto one uRun session.

    Raised at wrap time (:func:`UrunColocated`) for anything the
    matcher refuses — an uncolocatable model, a shape it does not
    recognize, services pointed at different deployments — and at run
    time when a consumed service was changed after wrapping. The
    library never falls back on its own: the application catches this,
    logs it, and decides what to run instead (the untouched standalone
    pipeline is always still runnable).
    """


def _strip_quant(model: object) -> str | None:
    """Strip a quantization suffix from a model id, e.g. ``:fp16``.

    uRun's catalog ids carry the card's quantization after a colon
    (``parakeet-tdt-0.6b-v3:fp16``); the pool's slot tokens do not. The
    matcher works on the stripped id so a card served at any quant
    colocates onto its slot.

    Args:
        model: The model id to strip. Non-string or empty values return
            ``None`` — the caller fails loudly naming the service.

    Returns:
        The id with any ``:quant`` suffix removed, or ``None``.
    """
    if not isinstance(model, str) or not model.strip():
        return None
    return model.strip().split(":", 1)[0]


def _settings_model(service: FrameProcessor) -> str | None:
    """Read a service's current model id from its settings, quant-stripped.

    Behaviour, not class names: every Pipecat OpenAI-shaped service
    keeps its model in ``_settings.model``, whatever the service's
    class is called, so the matcher reads that and nothing else.

    Args:
        service: The service to read.

    Returns:
        The quant-stripped model id, or ``None`` if no readable model.
    """
    settings = getattr(service, "_settings", None)
    return _strip_quant(getattr(settings, "model", None))


def _service_base_url(service: FrameProcessor) -> str | None:
    """Read the base URL a service sends requests to, or ``None``.

    The realtime STT services keep it on the service (``_base_url``); the
    OpenAI-client services keep it on their client (``_client.base_url``)
    — where it is an ``httpx.URL``, not a string, so non-string values
    are stringified. Reading both covers stock OpenAI-shaped services
    and this package's own alike.

    Args:
        service: The service to read.

    Returns:
        The base URL string, or ``None`` if the service exposes none.
    """
    base = getattr(service, "_base_url", None)
    if base is None:
        client = getattr(service, "_client", None)
        base = getattr(client, "base_url", None)
    if base is None:
        return None
    if not isinstance(base, str):
        base = str(base)
    return base if base.strip() else None


def _url_host(url: str | None) -> str | None:
    """Extract a URL's host:port, or ``None`` for junk.

    Args:
        url: The URL to parse.

    Returns:
        The netloc, or ``None`` when the URL has no usable host.
    """
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        host = urlparse(url).netloc
    except ValueError:
        return None
    return host or None


def _sessions_url_from_base(base_url: str | None) -> str | None:
    """Derive the colocated session URL from a lane's base URL.

    The duplex session surface hangs off the same deployment that
    serves the chat and speech lanes, under the same version prefix:
    the hosted chat base ``https://inference.urun.sh/v1`` derives the
    session URL ``wss://inference.urun.sh/v1/live/sessions`` — swap the
    scheme to the WebSocket pair, then append ``live/sessions`` to the
    versioned base. A base with no version segment (``https://host``)
    gets the full ``v1/live/sessions`` appended, and a deployment that
    proxies the lanes under a different path keeps working — the base
    path rides along. One that splits the surfaces takes the explicit
    ``sessions_url`` argument instead.

    Args:
        base_url: The base URL of the chat/speech lane.

    Returns:
        The WebSocket URL of the colocated session surface, or ``None``
        when the base URL has no host.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    parsed = urlparse(base_url)
    if not parsed.netloc:
        return None
    scheme = {"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme)
    segments = [s for s in parsed.path.split("/") if s]
    suffix = "live/sessions" if segments and re.fullmatch(r"v\d+", segments[-1]) else (
        f"{URUN_LIVE_SESSIONS_PATH.lstrip('/')}"
    )
    path = "/" + "/".join([*segments, *suffix.split("/")])
    return urlunparse((scheme, parsed.netloc, path, "", "", ""))


def _validate_sessions_url(url: object) -> str:
    """Validate the session URL the wrap will dial.

    The session surface is a WebSocket endpoint. An ``http(s)://`` URL —
    what a copy-paste of the chat lane's base URL produces — fails
    here, at wrap time in the application's ``try/except``, instead of
    as an obscure upgrade error when the pipeline runs.

    Args:
        url: The URL to validate.

    Returns:
        The validated URL, stripped of surrounding whitespace.

    Raises:
        UrunColocationError: The URL is not a ``ws://`` or ``wss://``
            URL with a host.
    """
    if not isinstance(url, str) or not url.strip():
        raise _refusal("the colocated session URL is empty; pass a ws:// or wss:// URL")
    stripped = url.strip()
    try:
        parsed = urlparse(stripped)
    except ValueError as e:
        # urlparse raises (e.g. on an unterminated bracketed host) before
        # the scheme/netloc check below could refuse it politely; a
        # stack trace from the standard library is not a wrap-time
        # refusal the application can catch and fall back from.
        raise _refusal(
            f"the colocated session URL {stripped!r} cannot be parsed — the session "
            f"surface dials ws:// or wss:// ({e})"
        ) from e
    if parsed.scheme not in ("ws", "wss") or not parsed.netloc:
        raise _refusal(
            f"the colocated session URL {stripped!r} is not a WebSocket URL — the session "
            "surface dials ws:// or wss:// (https://host/v1 becomes "
            "wss://host/v1/live/sessions)"
        )
    return stripped


class _ConsumedService:
    """One service handed over by the wrap, snapshotted at wrap time.

    The wrap pins the dial from what the services were configured with;
    a service mutated afterwards would leave the dial silently stale —
    the app's mental model diverging from what runs. The session
    re-reads the snapshot at connect time and fails loudly on any
    change, so the divergence surfaces instead of persisting invisibly.
    """

    def __init__(self, role: str, service: FrameProcessor) -> None:
        self.role = role
        self.service = service
        self.model = _settings_model(service)
        self.host = _url_host(_service_base_url(service))

    def check_unchanged(self) -> None:
        """Fail loudly if the service changed after the wrap.

        Raises:
            UrunColocationError: The service's model or host no longer
                matches the snapshot the dial was minted from.
        """
        model = _settings_model(self.service)
        host = _url_host(_service_base_url(self.service))
        if model != self.model or host != self.host:
            raise UrunColocationError(
                f"the {self.role} service was changed after UrunColocated() wrapped it "
                f"(model {self.model!r} -> {model!r}, host {self.host!r} -> {host!r}); "
                "the colocated session is bound to the models it was wrapped with. "
                "Build the pipeline you want and wrap it again instead."
            )


class _VoicePipelineMatch:
    """A recognized STT → LLM → TTS pipeline, with everything the wrap needs."""

    def __init__(
        self,
        *,
        input_processor: FrameProcessor,
        stt: STTService,
        user_aggregator: LLMUserAggregator,
        llm: LLMService,
        tts: TTSService,
        output_processor: FrameProcessor,
        assistant_aggregator: LLMAssistantAggregator,
        stt_token: str,
        llm_token: str,
        tts_token: str,
        api_key: str,
        sessions_url: str,
    ) -> None:
        self.input_processor = input_processor
        self.stt = stt
        self.user_aggregator = user_aggregator
        self.llm = llm
        self.tts = tts
        self.output_processor = output_processor
        self.assistant_aggregator = assistant_aggregator
        self.stt_token = stt_token
        self.llm_token = llm_token
        self.tts_token = tts_token
        self.api_key = api_key
        self.sessions_url = sessions_url


def _refusal(reason: str) -> UrunColocationError:
    """Build the wrap-time refusal, phrased for the application author."""
    return UrunColocationError(
        f"{reason}. UrunColocated() refuses to guess: the application "
        "decides what to run instead (the original pipeline is untouched "
        "and still runnable). See the colocated example for the "
        "try/except pattern."
    )


def _match_voice_pipeline(pipeline: object) -> _VoicePipelineMatch:
    """Recognize a colocatable STT → LLM → TTS pipeline.

    Every refusal is loud and specific; nothing is mutated on any
    failure path, so a refused wrap leaves the original pipeline
    exactly as it was.

    Args:
        pipeline: The pipeline to match.

    Returns:
        The match: the seven processors, the three slot tokens, the API
        key, and the derived session URL.

    Raises:
        UrunColocationError: The pipeline is not a recognizable uRun
            voice pipeline the pool can colocate, with the reason named.
    """
    if not isinstance(pipeline, Pipeline):
        raise _refusal(
            f"UrunColocated() wraps a pipecat Pipeline, got {type(pipeline).__name__}"
        )

    processors = pipeline.processors

    if any(isinstance(p, UrunColocatedSession) for p in processors):
        raise _refusal("this pipeline is already colocated (it contains a UrunColocatedSession)")

    started = [p for p in processors if getattr(p, "_setup", None) is not None]
    if started:
        raise _refusal(
            f"the pipeline has already been started ({type(started[0]).__name__} is "
            "set up); wrap before the worker runs it — build the pipeline, wrap it, "
            "then construct the PipelineWorker with the wrapped pipeline"
        )

    shape = (
        "[source, transport input, STT, user aggregator, LLM, TTS, "
        "transport output, assistant aggregator, sink]"
    )
    if len(processors) != 9 or not (
        isinstance(processors[0], PipelineSource)
        and isinstance(processors[1], FrameProcessor)
        and isinstance(processors[2], STTService)
        and isinstance(processors[3], LLMUserAggregator)
        and isinstance(processors[4], LLMService)
        and isinstance(processors[5], TTSService)
        and isinstance(processors[6], FrameProcessor)
        and isinstance(processors[7], LLMAssistantAggregator)
        and isinstance(processors[8], PipelineSink)
    ):
        types = [type(p).__name__ for p in processors]
        raise _refusal(f"this is not the voice-pipeline shape {shape}; it is {types}")

    input_processor, stt, user_aggregator, llm, tts, output_processor, assistant_aggregator = (
        processors[1],
        processors[2],
        processors[3],
        processors[4],
        processors[5],
        processors[6],
        processors[7],
    )

    # The aggregators must be the halves of one pair. The session
    # announces itself as a realtime LLM service, and the pair's
    # assistant→user handoff — wired through that pairing — is what
    # commits the user's message to the context before the assistant's
    # reply, however fast the reply lands. Hand-built halves have no
    # handoff, so they are refused rather than run misordered.
    if getattr(assistant_aggregator, "_paired_user_aggregator", None) is not user_aggregator:
        raise _refusal(
            "the aggregators are not the halves of one LLMContextAggregatorPair (the "
            "assistant aggregator is not paired with the user one); the colocated "
            "session relies on the pair's realtime handoff to commit the user's "
            "message before the assistant's reply"
        )

    # Muting has no surface on this wire: the session keeps hearing
    # whatever audio is spoken into it, so a mute that only suppresses
    # the transcripts would leave a muted transcript and an unmuted
    # conversation diverging. Refused rather than half-honored.
    mute_strategies = getattr(
        getattr(user_aggregator, "_params", None), "user_mute_strategies", None
    )
    if mute_strategies:
        raise _refusal(
            f"the user aggregator carries {len(mute_strategies)} user mute strategies; "
            "the colocated session has no mute surface — it keeps hearing the audio "
            "while the transcripts are suppressed — so the wrap refuses rather than "
            "silently ignoring the mute"
        )

    # An explicit realtime-mode opt-out leaves the user turn's commit to
    # the turn-stop strategies, which this wire cannot pace; Pipecat
    # itself would raise at StartFrame on the realtime announcement,
    # outside the application's try/except. Refused at wrap time instead.
    if (
        getattr(user_aggregator, "_realtime_service_mode", None) is False
        or getattr(assistant_aggregator, "_realtime_service_mode", None) is False
    ):
        raise _refusal(
            "the aggregator pair has realtime service mode explicitly disabled "
            "(realtime_service_mode=False); the colocated session is a realtime "
            "service and relies on the mode's handoff to commit turns in order — "
            "leave the mode unset (it auto-enables) or keep the pipeline standalone"
        )

    stt_model = _settings_model(stt)
    llm_model = _settings_model(llm)
    tts_model = _settings_model(tts)
    stt_token = _COLOCATABLE_STT.get(stt_model) if stt_model else None
    llm_token = _COLOCATABLE_LLM.get(llm_model) if llm_model else None
    tts_token = _COLOCATABLE_TTS.get(tts_model) if tts_model else None
    if stt_token is None:
        raise _refusal(
            f"the STT model {stt_model!r} has no slot on the {URUN_S2S_POOL} pool; "
            f"colocatable STT models: {sorted(_COLOCATABLE_STT)}"
        )
    if llm_token is None:
        raise _refusal(
            f"the LLM model {llm_model!r} has no slot on the {URUN_S2S_POOL} pool; "
            f"colocatable LLM models: {sorted(_COLOCATABLE_LLM)}"
        )
    if tts_token is None:
        raise _refusal(
            f"the TTS model {tts_model!r} has no slot on the {URUN_S2S_POOL} pool; "
            f"colocatable TTS models: {sorted(_COLOCATABLE_TTS)}"
        )

    stt_host = _url_host(_service_base_url(stt))
    llm_host = _url_host(_service_base_url(llm))
    tts_host = _url_host(_service_base_url(tts))
    if not (stt_host and llm_host and tts_host and stt_host == llm_host == tts_host):
        raise _refusal(
            "the three services do not point at one uRun deployment "
            f"(STT host {stt_host!r}, LLM host {llm_host!r}, TTS host {tts_host!r}); "
            "colocation needs the STT, LLM and TTS lanes on the same host"
        )

    sessions_url = _sessions_url_from_base(_service_base_url(llm))
    if sessions_url is None:
        raise _refusal("the LLM service's base URL cannot derive a session URL")

    api_key = getattr(getattr(llm, "_client", None), "api_key", None)
    if not isinstance(api_key, str) or not api_key.strip():
        api_key = os.environ.get("URUN_API_KEY")
    if not api_key or not api_key.strip():
        raise _refusal(
            "no uRun API key: the LLM service's client carries none and "
            "URUN_API_KEY is not set"
        )

    return _VoicePipelineMatch(
        input_processor=input_processor,
        stt=stt,
        user_aggregator=user_aggregator,
        llm=llm,
        tts=tts,
        output_processor=output_processor,
        assistant_aggregator=assistant_aggregator,
        stt_token=stt_token,
        llm_token=llm_token,
        tts_token=tts_token,
        api_key=api_key,
        sessions_url=sessions_url,
    )


class UrunColocatedSession(WebsocketSTTService):
    """The single duplex session a colocated pipeline runs on.

    A GPT-Live session (``wss://<host>/v1/live/sessions``) that carries
    the whole conversation: audio up as ``session.input_audio.append``,
    transcripts and speech back down as
    ``session.input_transcript.delta``/``session.output_transcript.delta``
    and ``session.output_audio.delta``. The session sits in the wrapped
    pipeline where the STT service sat, and emits the frames the
    aggregators and transport already understand: ``TranscriptionFrame``
    pieces for the user's speech, ``LLMFullResponseStartFrame`` /
    ``LLMTextFrame`` / ``LLMFullResponseEndFrame`` for the assistant's
    turns, ``TTSStartedFrame`` / ``TTSAudioRawFrame`` /
    ``TTSStoppedFrame`` for its speech.

    It handles:

    - The dial. The first frame on the socket must be the
      ``session.start`` carrying the dial string in
      ``session.model``; the hub's front door refuses anything else,
      and audio appended before ``session.started`` is dropped
      server-side — so early audio is held back (capped, loudly failed)
      until the session confirms, and a session that never confirms
      within :data:`_STARTUP_CONFIRM_TIMEOUT` fails on a deadline
      instead of stalling a silent caller forever.
    - Turn ordering. The session announces itself as a realtime LLM
      service (``LLMServiceMetadataFrame``), which auto-enables the
      aggregators' realtime mode: the assistant's
      ``LLMFullResponseStartFrame`` hands off the user turn's commit,
      so the user's message always lands in the context before the
      assistant's reply — however fast the server's reply arrives.
    - No reconnection. The conversation state lives server-side in the
      member's cascade; a silent reconnect would mint a fresh member
      session and continue as if the conversation had never happened —
      a hidden divergence. A lost session fails loudly instead, and
      the application decides what to do: a typed ``error`` event, a
      socket that died without the server's ``session.closed`` ack,
      and the startup deadline all fail the session terminally.
    - The graceful close. ``stop`` sends ``session.close`` and waits
      (bounded) for the ``session.closed`` ack that carries the final
      usage, then tears down. An unexpected close reason — the server
      hung up, expired the session, refused the content — is pushed as
      an error naming the reason.
    - The wrap's post-mutation guard. The dial was minted from what the
      services said at wrap time; if a consumed service changed since,
      connecting fails loudly rather than running a dial the app no
      longer believes in.
    """

    Settings = STTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        sessions_url: str,
        dial: str,
        instructions: str = "",
        consumed: tuple[_ConsumedService, ...] = (),
        **kwargs,
    ):
        """Initialize the colocated session.

        Args:
            api_key: A uRun organization API key (Bearer on the
                WebSocket upgrade).
            sessions_url: The WebSocket URL of the session surface,
                e.g. ``wss://inference.urun.sh/v1/live/sessions``.
            dial: The pool dial string, e.g.
                ``s2s/parakeet-tdt-0.6b-v3/qwen3.8-27b/qwen3-tts-1.7b-base``.
            instructions: The system instruction forwarded in the
                ``session.start``.
            consumed: The services the wrap took over, snapshotted; the
                session fails loudly at connect time if any changed.
            **kwargs: Additional arguments passed to the parent
                (:class:`~pipecat.services.stt_service.WebsocketSTTService`).
        """
        super().__init__(
            reconnect_on_error=False,
            settings=STTSettings(model=dial),
            **kwargs,
        )
        self._api_key = api_key
        self._sessions_url = sessions_url
        self._dial = dial
        self._instructions = instructions
        self._consumed = consumed
        # The receive loop's task. Neither supported Pipecat version
        # initializes this on the WebsocketSTTService parent (every
        # service that runs a receive loop owns it), and both _connect
        # and _disconnect read it.
        self._receive_task: asyncio.Task | None = None
        self._resampler = create_stream_resampler()
        # Held back until session.started — see the class docstring. A
        # ``None`` entry is not needed here: the server owns turn
        # boundaries on this wire, so there are no client commits to
        # defer.
        self._pending_audio: deque[bytes] = deque()
        self._pending_audio_bytes = 0
        self._session_started = False
        self._response_open = False
        # The speech pair around a response's audio: the transport
        # starts and stops its playout on these, and flushes trailing
        # chunks on the stop — without them a reply's last audio never
        # reaches the user.
        self._speech_open = False
        self._closed_event = asyncio.Event()
        # The startup deadline's task, cancelled on confirmation.
        self._startup_watchdog_task: asyncio.Task | None = None
        self._warned_text_turns = False
        self._warned_tools = False
        self._warned_messages_append = False

    @property
    def supports_ttfs(self) -> bool:
        """Whether this STT has a speech-end to final-transcript interval.

        Always ``False``: the server owns turn boundaries on this wire, and
        transcripts stream as ``session.input_transcript.delta`` pieces that
        are never finalized, so there is no final-transcript instant to wait
        for. Pipecat's ``SpeechTimeoutUserTurnStopStrategy`` reads this (via
        the ``STTMetadataFrame`` broadcast at start) and drops its
        ``stt_timeout`` wait, letting the user turn commit after its own
        ``user_speech_timeout`` instead of stalling on the default P99 latency
        that can never be satisfied here.
        """
        return False

    async def broadcast_service_metadata(self):
        """Announce both hats the session wears, at start.

        The parent's broadcast carries the STT metadata (the
        never-finalizes declaration above). This adds the session's
        other hat: it is a realtime LLM service. Both aggregator halves
        of the pair auto-enable realtime mode on that announcement, and
        realtime mode is what orders the context writes on this wire —
        the assistant's ``LLMFullResponseStartFrame`` commits the user
        turn (the handoff), so the user's message always precedes the
        assistant's reply however fast the reply lands. Without the
        announcement, a reply that beats the user turn's speech-timeout
        commit would write the assistant's message first.
        """
        await super().broadcast_service_metadata()
        await self.broadcast_frame_instance(
            LLMServiceMetadataFrame(service_name=self.name, is_realtime_service=True)
        )

    async def setup(self, setup: FrameProcessorSetup):
        """Set up, verify the wrap still holds, and connect.

        The mutation guard runs before the socket is dialed so a
        stale dial never reaches the server.

        Args:
            setup: Configuration object containing setup parameters.

        Raises:
            UrunColocationError: A consumed service changed after the
                wrap (see :class:`_ConsumedService`).
        """
        await super().setup(setup)
        for consumed in self._consumed:
            consumed.check_unchanged()
        await self._connect()

    async def _connect(self):
        """Connect and start the receive loop (the parent's pattern)."""
        await super()._connect()
        await self._connect_websocket()
        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Tear down the receive loop, the deadline, and the socket."""
        await super()._disconnect()
        self._cancel_startup_watchdog()
        if self._receive_task:
            await self.cancel_task(self._receive_task, timeout=1.0)
            self._receive_task = None
        await self._disconnect_websocket()

    def _cancel_startup_watchdog(self):
        """Cancel the startup deadline's task, if it is still armed.

        Called on confirmation (it is no longer needed) and on teardown
        (the session is going away either way). The task handle is
        cleared first so a late cancel cannot fire twice.
        """
        task, self._startup_watchdog_task = self._startup_watchdog_task, None
        if task is not None:
            task.cancel()

    async def _connect_websocket(self):
        """Dial the session surface and start the colocated session.

        The upgrade carries the Bearer key; the first frame on the
        socket is the ``session.start`` naming the dial. A refused
        upgrade (bad key, no such pool) raises: setup is the earliest
        moment to fail hard, before any audio flows.

        Raises:
            Exception: The upgrade or the session start failed; the
                error is also pushed upstream for the pipeline to see.
        """
        try:
            self._websocket = await self._websocket_connect(
                uri=self._sessions_url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except Exception as e:
            message = f"{self}: colocated session connect to {self._sessions_url} failed: {e}"
            logger.error(message)
            await self.push_error(error_msg=message, exception=e)
            raise
        await self._ws_send(
            {
                "type": "session.start",
                "session": {
                    "model": self._dial,
                    "instructions": self._instructions,
                    "input": [],
                    "audio": {"format": {"type": "audio/pcm", "rate": URUN_COLOCATED_SAMPLE_RATE}},
                    "delegation": {"type": "client"},
                    "store": False,
                },
            }
        )
        # The dial is out; from here only the server's ``session.started``
        # makes this a conversation. The deadline fails a session that
        # never confirms — the audio cap alone would only catch callers
        # who keep talking into the void.
        if self._startup_watchdog_task is None:
            self._startup_watchdog_task = self.create_task(self._startup_deadline())

    async def _startup_deadline(self):
        """Fail a session that never confirms ``session.started``.

        Waits out :data:`_STARTUP_CONFIRM_TIMEOUT` after the
        ``session.start`` went out; if the confirmation never came —
        and the session did not fail some other way meanwhile — the
        session is dead, not slow, and fails terminally: the
        conversation state lives server-side and was never minted, so
        there is nothing to preserve and no reconnection to hide
        behind.
        """
        await asyncio.sleep(_STARTUP_CONFIRM_TIMEOUT)
        if self._session_started or self._closed_event.is_set() or self._disconnecting:
            return
        await self._fail_session(
            f"no session.started within {_STARTUP_CONFIRM_TIMEOUT}s of the "
            f"session.start at {self._sessions_url}; the session is dead, not slow"
        )

    async def _disconnect_websocket(self):
        """Close the session socket."""
        if self._websocket:
            await self._websocket.close()
            self._websocket = None

    async def _ws_send(self, message: dict):
        """Send one JSON frame, reporting transport failures loudly.

        A dead socket is a dead session on this wire — there is no
        reconnection to hide behind — so the failure is pushed upstream
        and the receive loop's teardown does the rest.

        Args:
            message: The message dict to serialize and send.
        """
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(json.dumps(message))
        except Exception as e:
            if self._disconnecting or not self._websocket:
                return
            await self.push_error(
                error_msg=f"{self}: error sending to the session: {e}", exception=e
            )

    def _is_keepalive_ready(self) -> bool:
        """Hold keepalives until the session has confirmed.

        Silence appended before ``session.started`` is dropped
        server-side (the front door wants the ``session.start`` as the
        first frame), so a keepalive that fires during the connect
        window is wasted.
        """
        return self._session_started and super()._is_keepalive_ready()

    async def _send_keepalive(self, silence: bytes):
        """Deliver keepalive silence as session audio, in the JSON wire format.

        The parent's default writes the raw PCM bytes straight to the
        socket — the binary framing every other WebSocket STT speaks.
        This session's wire is JSON end to end, so the silence goes out
        the same way speech does: through ``_send_audio``, which
        resamples it to the session's rate and wraps it in
        ``session.input_audio.append``. It is real audio submitted to
        the session, so it counts toward usage the same way the
        parent counts its own keepalives.
        """
        await self._send_audio(silence)
        self._record_stt_audio_usage(silence)

    async def run_stt(self, audio: bytes):
        """Send user audio to the colocated session.

        The pipeline's rate is resampled to the session's 24 kHz; audio
        arriving before ``session.started`` is held back (capped).

        Args:
            audio: Raw audio bytes at the pipeline sample rate.

        Yields:
            None — transcripts arrive on the receive loop.
        """
        await self._send_audio(audio)
        yield None

    def _teardown_dead_session(self):
        """Mark the session dead and detach its socket (no awaits).

        The shared core of every terminal failure: the session stops
        being usable (audio stops flowing to it), stops being startable
        (held-back speech is dropped — the app that catches the error
        decides what to re-send where, not the library), is marked
        disconnecting (the parent's teardown stays quiet instead of
        reporting a second, generic error), and its socket is detached
        so nothing else can send on it. The socket is left open for the
        caller to close after the failure has been published: a close
        awaited before the report could be cancelled by shutdown and
        swallow the application's only error.

        Returns:
            The detached socket, if there was one, for the caller to
            close once the failure is on the record.
        """
        self._session_started = False
        self._pending_audio.clear()
        self._pending_audio_bytes = 0
        self._disconnecting = True
        websocket, self._websocket = self._websocket, None
        return websocket

    async def _fail_session(self, message: str, exception: Exception | None = None):
        """Fail the session terminally: torn down and surfaced once.

        The terminal failures — a typed session error, a socket that
        died without the server's ``session.closed`` ack, a session
        that never confirmed — all funnel through here: teardown (see
        :meth:`_teardown_dead_session`) plus exactly one
        ``force_treat_as_permanent`` error, so the application sees
        the failure instead of a silent stall or a half-alive service.
        The report is published before the detached socket is closed:
        shutdown that cancels this task during cleanup must not
        swallow it — and the close runs in a finally regardless, so
        the cancellation that interrupts the report cannot leak the
        socket either (the report is out either way; the socket is
        down either way).
        """
        websocket = self._teardown_dead_session()
        try:
            await self.push_error(
                error_msg=f"{self}: {message}",
                exception=exception,
                force_treat_as_permanent=True,
            )
        finally:
            if websocket is not None:
                try:
                    await websocket.close()
                except Exception:
                    pass  # the socket was already dying; it is down either way

    async def _send_audio(self, audio: bytes):
        """Resample, hold back until started, then append.

        Args:
            audio: Raw audio bytes at the pipeline sample rate.

        Raises:
            RuntimeError: Held-back audio would pass its cap while the
                session never confirmed — the session is failed
                terminally and the speech is not silently banked.
        """
        audio = await self._resampler.resample(audio, self.sample_rate, URUN_COLOCATED_SAMPLE_RATE)
        if not audio:
            return
        if self._disconnecting:
            # A terminal teardown owns this session; audio landing in
            # its window is dropped with the session, not banked against
            # the detached socket.
            return
        if not self._session_started:
            if self._pending_audio_bytes + len(audio) > _PENDING_AUDIO_MAX_BYTES:
                message = (
                    f"{self._pending_audio_bytes + len(audio)} bytes of audio held back and "
                    f"the session at {self._sessions_url} never confirmed session.started; "
                    "giving up rather than silently banking speech"
                )
                # The cap is checked before the append so the over-cap
                # chunk is not banked against a session that is about to
                # be failed: the failure is terminal and the backlog is
                # dropped with the session (see _teardown_dead_session).
                await self._fail_session(message)
                # The per-call raise is the pipeline's own failure
                # signal for this chunk — the frame machinery reports
                # it upstream with a traceback on top of the terminal
                # error above.
                raise RuntimeError(f"{self}: {message}")
            self._pending_audio.append(audio)
            self._pending_audio_bytes += len(audio)
            return
        await self._ws_send(
            {"type": "session.input_audio.append", "audio": base64.b64encode(audio).decode("utf-8")}
        )

    async def stop(self, frame: EndFrame):
        """End the session gracefully, waiting for the server's ack.

        Sends ``session.close`` and waits (bounded) for the
        ``session.closed`` ack — the contract's final usage beat —
        then lets the parent tear down. A missing ack is reported
        loudly: the server may never have finalized the session.

        Args:
            frame: The end frame triggering the shutdown.
        """
        if self._session_started and self._websocket is not None and not self._disconnecting:
            # A dead receive loop can never observe the ack, so the
            # bounded wait is a guaranteed stall: skip it and report.
            receive_loop_dead = self._receive_task is not None and self._receive_task.done()
            if receive_loop_dead:
                logger.error(
                    f"{self}: the session's receive loop is gone; not waiting for a "
                    "session.closed ack — the session's final usage may be un-finalized"
                )
            else:
                await self._ws_send({"type": "session.close"})
                try:
                    await asyncio.wait_for(
                        self._closed_event.wait(), timeout=_CLOSE_ACK_TIMEOUT
                    )
                except TimeoutError:
                    logger.error(
                        f"{self}: no session.closed ack within {_CLOSE_ACK_TIMEOUT}s; "
                        "disconnecting anyway — the session's final usage may be un-finalized"
                    )
        await super().stop(frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, warning on paths the colocated wire cannot serve.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMRunFrame) and not self._warned_text_turns:
            self._warned_text_turns = True
            logger.warning(
                f"{self}: a text-injected turn (LLMRunFrame) has no path on the colocated "
                "session — the colocated engine speaks only in response to streamed "
                "audio; the frame flows on for the aggregators' bookkeeping, but no "
                "assistant turn runs"
            )
        elif isinstance(frame, LLMSetToolsFrame) and not self._warned_tools:
            self._warned_tools = True
            logger.warning(
                f"{self}: tools registered after the wrap cannot be called by the "
                "colocated session; they stay on the pipeline's context for the "
                "standalone services only"
            )
        elif isinstance(frame, LLMMessagesAppendFrame) and not self._warned_messages_append:
            self._warned_messages_append = True
            logger.warning(
                f"{self}: messages appended to the context (LLMMessagesAppendFrame) have "
                "no path to the colocated engine — realtime mode routes the frame here "
                "for the service to take into its session, but this session's engine "
                "cannot be handed messages out of band (v1); the frame flows on for "
                "the aggregators' bookkeeping only"
            )

    async def _receive_messages(self):
        """Read the session's events until the socket closes.

        The loop's own end is the one close the parent does not make
        terminal: its handler either reports a generic "connection
        closed by server" as recoverable (reconnection is off, but the
        report stays non-permanent for ``send_with_retry``'s sake) or,
        on a clean close frame, reports nothing at all. On this wire
        only the server's ``session.closed`` ends a session well; any
        other exit is the session dying mid-conversation, so the
        finally fails it terminally — once, and only if something else
        has not already.
        """
        try:
            async for message in self._websocket:
                await self._dispatch_event(json.loads(message))
        finally:
            if not self._closed_event.is_set() and not self._disconnecting:
                await self._fail_session(
                    "the session's socket closed without the server's session.closed "
                    "ack — the conversation state is gone with it"
                )

    async def _dispatch_event(self, event: dict):
        """Map one session event to pipeline frames.

        Args:
            event: The decoded JSON event from the server.
        """
        kind = event.get("type")
        if kind == "session.started":
            await self._handle_session_started(event)
        elif kind == "session.input_transcript.delta":
            await self._handle_input_transcript_delta(event)
        elif kind == "session.output_transcript.delta":
            await self._handle_output_transcript_delta(event)
        elif kind == "session.output_audio.delta":
            await self._handle_output_audio_delta(event)
        elif kind == "session.usage.updated":
            await self._handle_usage_updated(event)
        elif kind == "session.closed":
            await self._handle_session_closed(event)
        elif kind == "error":
            await self._handle_error_event(event)

    async def _handle_session_started(self, event: dict):
        """Mark the session live and release the held-back audio in order.

        The flag flips only after the backlog has drained: audio
        arriving while the drain is still sending would otherwise jump
        the queue — appended straight to the socket while earlier chunks
        wait in the deque — and the one ordering this wire cares about
        is the order the user spoke in. Chunks that land during the
        drain queue behind it, so the release is FIFO end to end.

        Args:
            event: The ``session.started`` event.
        """
        self._cancel_startup_watchdog()
        while self._pending_audio:
            chunk = self._pending_audio.popleft()
            self._pending_audio_bytes -= len(chunk)
            await self._ws_send(
                {
                    "type": "session.input_audio.append",
                    "audio": base64.b64encode(chunk).decode("utf-8"),
                }
            )
        if self._disconnecting:
            # The session was torn down while the drain was sending (say
            # an over-cap chunk failed it mid-drain); marking it live now
            # would revive a session with no socket behind it.
            return
        self._session_started = True

    async def _handle_input_transcript_delta(self, event: dict):
        """Push the user's transcript piece as a ``TranscriptionFrame``.

        The wire carries per-piece deltas with no finalized marks; the
        user aggregator assembles the pieces into the turn's message.

        Args:
            event: The ``session.input_transcript.delta`` event.
        """
        delta = event.get("delta") or ""
        if delta:
            frame = TranscriptionFrame(delta, self._user_id, time_now_iso8601(), result=event)
            # The pieces are slices of one continuous transcript that carry
            # their own spacing (LLMTextFrame semantics), so the aggregator
            # must not insert inter-part spaces between them.
            frame.includes_inter_frame_spaces = True
            await self.push_frame(frame)

    async def _handle_output_transcript_delta(self, event: dict):
        """Frame the assistant's transcript piece as LLM text.

        The first piece of a response opens the ``LLMFullResponse``
        pair so the assistant aggregator assembles the turn.

        Args:
            event: The ``session.output_transcript.delta`` event.
        """
        delta = event.get("delta") or ""
        if not delta:
            return
        if not self._response_open:
            self._response_open = True
            await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(delta))

    async def _handle_output_audio_delta(self, event: dict):
        """Push the assistant's speech as raw 24 kHz mono PCM audio.

        The first chunk of a response opens the speech pair with a
        ``TTSStartedFrame``: the transport starts its playout tracking
        on it, and without the pair a reply's trailing chunks are never
        flushed to the user (the transport buffers until the stop).

        Args:
            event: The ``session.output_audio.delta`` event.
        """
        delta = event.get("delta") or ""
        if delta:
            if not self._speech_open:
                self._speech_open = True
                await self.push_frame(TTSStartedFrame())
            audio = base64.b64decode(delta)
            await self.push_frame(TTSAudioRawFrame(audio, URUN_COLOCATED_SAMPLE_RATE, 1))

    async def _handle_usage_updated(self, event: dict):
        """Close any open response and speech framing on the turn's usage beat.

        This wire has no explicit turn marker: the usage beat that
        accompanies each turn's end is the boundary. A mid-turn
        billing beat would split one response into two context
        messages — bookkeeping only, nothing spoken changes. The
        speech pair closes after the response pair: the words end the
        context message, then ``TTSStoppedFrame`` tells the transport
        the voice is done, flushing its trailing chunks and marking
        the bot stopped speaking.

        Args:
            event: The ``session.usage.updated`` event.
        """
        if self._response_open:
            self._response_open = False
            await self.push_frame(LLMFullResponseEndFrame())
        if self._speech_open:
            self._speech_open = False
            await self.push_frame(TTSStoppedFrame())

    async def _handle_session_closed(self, event: dict):
        """Record the server's final ack, surfacing unexpected reasons.

        The receive loop ends here: the server has finalized the
        session, so nothing more can be sent. Marking the session
        disconnecting keeps the parent's post-close wake quiet
        (``_maybe_try_reconnect`` logs and stops) instead of reporting
        a spurious fatal error on a session that closed on purpose.

        Args:
            event: The ``session.closed`` event.
        """
        reason = event.get("reason") or "unknown"
        self._session_started = False
        self._disconnecting = True
        if reason != "close_requested":
            message = (
                f"{self}: the colocated session ended out from under the pipeline "
                f"(reason {reason!r})"
            )
            logger.error(message)
            # Terminal like a typed error: the socket is gone and no
            # reconnection mints a replacement, so the report also
            # costs the session its usability.
            await self.push_error(error_msg=message, force_treat_as_permanent=True)
        self._closed_event.set()

    async def _handle_error_event(self, event: dict):
        """Fail hard on a typed session error.

        Mirrors the OpenAI realtime parent: push the error upstream,
        then raise so the receive loop's handler reports it — with
        reconnection off, the report is terminal and the application
        sees the failure instead of a silent stall.

        Args:
            event: The ``error`` event.
        """
        error = event.get("error") or {}
        code = error.get("code") or error.get("type") or "unknown"
        message = error.get("message") or "unknown error"
        msg = f"{self}: colocated session error [{code}]: {message}"
        # Terminal: with reconnection off, the session can do no more
        # work after a typed error, so the report also costs it its
        # usability (audio stops flowing to it) — the application sees
        # the failure, not a silent stall. The teardown also marks the
        # session disconnecting, so the receive loop's own unwind (the
        # raise below travels through it) reports nothing on top of
        # this — the failure surfaces exactly once.
        await self._fail_session(f"colocated session error [{code}]: {message}")
        raise Exception(msg)


def UrunColocated(pipeline: Pipeline, *, sessions_url: str | None = None) -> Pipeline:
    """Colocate a voice pipeline onto one uRun speech-to-speech session.

    Recognizes a Pipecat voice pipeline — ``[transport input, STT, user
    aggregator, LLM, TTS, transport output, assistant aggregator]`` —
    whose three services target one uRun deployment and whose models
    have slots on the ``s2s`` pool, and returns a new pipeline whose
    three services are replaced by a single :class:`UrunColocatedSession`
    speaking the GPT-Live protocol. The transport processors and the
    two aggregators (so the app's ``LLMContext``) carry over
    unchanged, which is what keeps the wrapped pipeline a drop-in for
    the original.

    Behavioural notes the application author should know:

    - The match is on behaviour, not class names: any STT/LLM/TTS
      services whose settings name colocatable uRun models on one
      host wrap — this package's services or stock OpenAI-shaped ones
      pointed at uRun alike.
    - On any refusal this raises :class:`UrunColocationError` and the
      original pipeline is untouched; the application owns the
      fallback (log, run the standalone pipeline). The library never
      silently falls back.
    - The colocated path speaks the pool's configured default voice:
      the standalone TTS ``voice`` setting has no effect on it, and
      the wrap warns when one is set.
    - Tools registered on the context cannot be called by the
      colocated engine (v1); the wrap warns and they stay on the
      context for the standalone pipeline.
    - The pool does not yet consume the system instruction (v1); it is
      forwarded on the session for when it does, and the wrap warns.
    - The aggregators must be the halves of one
      ``LLMContextAggregatorPair``: the session announces itself as a
      realtime service and the pair's handoff commits each user
      message before the assistant's reply. Hand-built halves, user
      mute strategies, and an explicit ``realtime_service_mode=False``
      are refused at wrap time.
    - Wrap before constructing the ``PipelineWorker`` — the worker runs
      the pipeline object it was constructed with.

    Args:
        pipeline: The standalone voice pipeline to colocate. It is
            consumed, not mutated: its services are not wired into the
            wrapped pipeline and should not be reused or changed.
        sessions_url: The WebSocket URL of the session surface, as a
            ``ws://`` or ``wss://`` URL. Defaults to the URL derived
            from the LLM service's base URL
            (``https://host/v1`` → ``wss://host/v1/live/sessions``);
            anything else is refused at wrap time, not as an upgrade
            error when the pipeline runs.

    Returns:
        A new pipeline running the conversation on one colocated
        session.

    Raises:
        UrunColocationError: The pipeline cannot be colocated; nothing
            is mutated, see :func:`_match_voice_pipeline`.
    """
    match = _match_voice_pipeline(pipeline)

    context = getattr(match.user_aggregator, "_context", None)
    instructions = _wrap_instructions(match.llm, context)
    _wrap_disclosures(match, context, instructions)

    dial = f"{URUN_S2S_POOL}/{match.stt_token}/{match.llm_token}/{match.tts_token}"
    # An explicit override — including an empty string, which is a
    # refusal the validator makes, not a request to fall back to the
    # derived URL — replaces the matched services' surface.
    effective_sessions_url = _validate_sessions_url(
        sessions_url if sessions_url is not None else match.sessions_url
    )
    session = UrunColocatedSession(
        api_key=match.api_key,
        sessions_url=effective_sessions_url,
        dial=dial,
        instructions=instructions,
        consumed=(
            _ConsumedService("STT", match.stt),
            _ConsumedService("LLM", match.llm),
            _ConsumedService("TTS", match.tts),
        ),
    )
    wrapped = Pipeline(
        [
            match.input_processor,
            session,
            match.user_aggregator,
            match.output_processor,
            match.assistant_aggregator,
        ]
    )
    logger.info(
        f"UrunColocated: colocated the voice pipeline onto one session "
        f"(dial {dial!r} at {session._sessions_url})"
    )
    return wrapped


def _wrap_instructions(llm: LLMService, context) -> str:
    """Collect the system instruction the wrap can forward.

    The instruction rides the ``session.start`` (the wire's
    ``instructions``), read from where the app put it: the LLM
    service's settings (the OpenAI shape, what this package's examples
    use) or a system/developer-role message on the context.

    Args:
        llm: The LLM service the wrap consumed.
        context: The pipeline's ``LLMContext``, if it exposes one.

    Returns:
        The instruction string, or ``""``.
    """
    instruction = getattr(getattr(llm, "_settings", None), "system_instruction", None)
    if isinstance(instruction, str) and instruction.strip():
        return instruction
    for message in getattr(context, "messages", None) or []:
        if isinstance(message, dict) and message.get("role") in ("system", "developer"):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return ""


def _wrap_disclosures(match: _VoicePipelineMatch, context, instructions: str) -> None:
    """Say, at wrap time, everything the colocated path does differently.

    One warning per divergence, phrased for the application author;
    the wrap still succeeds — these are disclosures, not refusals.

    Args:
        match: The recognized pipeline.
        context: The pipeline's ``LLMContext``, if it exposes one.
        instructions: The instruction the wrap is forwarding.
    """
    voice = getattr(getattr(match.tts, "_settings", None), "voice", None)
    if voice:
        logger.warning(
            f"UrunColocated: the colocated session speaks the {URUN_S2S_POOL} pool's "
            f"configured default voice; the TTS voice setting {voice!r} has no effect "
            "on the colocated path"
        )
    tools = getattr(context, "tools", None)
    if tools:
        logger.warning(
            "UrunColocated: the context carries registered tools; the colocated "
            "engine cannot call them (v1) — they stay on the context for the "
            "standalone pipeline"
        )
    seeded = [
        m
        for m in (getattr(context, "messages", None) or [])
        if isinstance(m, dict) and m.get("role") not in ("system", "developer")
    ]
    if seeded:
        logger.warning(
            f"UrunColocated: the context carries {len(seeded)} pre-seeded message(s); "
            "they have no wire path to the colocated engine (v1) and will not shape "
            "its turns"
        )
    if instructions:
        logger.warning(
            "UrunColocated: forwarding the system instruction on the session; the "
            f"{URUN_S2S_POOL} pool does not consume it yet (v1) — its member runs the "
            "persona configured server-side"
        )
