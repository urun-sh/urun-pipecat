#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun realtime voice-agent service for Pipecat.

:class:`UrunRealtimeVoiceService` extends Pipecat's
``OpenAIRealtimeLLMService`` for uRun's combined ``voice-agent`` realtime
endpoint (``wss://inference.urun.sh/v1/realtime?model=voice-agent``): one
speech-to-speech session that takes the user's speech continuously and
returns the agent's speech and transcript. The model rides the connect
URL, the session is bound to it at upgrade time, and the endpoint does its
own turn detection — the pipeline sends whatever audio arrives, silence
included.
"""

import dataclasses
import json
import os
import struct
from collections import deque
from collections.abc import Callable
from typing import Any

from loguru import logger
from pipecat.audio.utils import create_file_resampler
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events as _realtime_events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.utils.time import time_now_iso8601
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

from .stt import URUN_REALTIME_URL, _is_blank_model

DEFAULT_URUN_VOICE_MODEL = "voice-agent"
"""Model id of uRun's combined realtime voice-agent endpoint."""

URUN_VOICE_SAMPLE_RATE = 24000
"""The voice-agent session's PCM rate: 24 kHz mono."""


@dataclasses.dataclass(frozen=True)
class TranscriptPreviewResult:
    """The ``result`` of an interim frame carrying the utterance's current
    interim transcript.

    uRun's voice-agent endpoint can surface its interim transcript of the
    user's utterance in progress as a replaceable caption: each revision
    REPLACES the previous interim transcript (never appends to it), the
    utterance's completed transcript is the authoritative final text, and
    a preview is display-only — it never enters the conversation or the
    agent's context. An :class:`InterimTranscriptionFrame` whose ``result``
    is this marker carries one such revision: ``text`` is the whole
    hypothesis so far, ``rev`` counts the hypothesis updates within the
    utterance identified by ``start_ms`` (the utterance's start on the
    audio clock, so a new utterance starts a new revision count), and
    ``item_id`` is ``None`` — a preview belongs to no conversation item.
    """

    item_id: str | None
    rev: int
    start_ms: int


# The floor version's ``Response`` model requires every field the current
# version treats as optional: on the floor, a ``response.done``/``response.created``
# whose response object omits any of them fails to parse at all, and one whose
# response object carries no usage block parses and then crashes the parent's
# unguarded usage read. Detected from the installed model itself, so the shim
# engages only where the parent needs it.
_RESPONSE_REQUIRES_FULL_SHAPE = all(
    _realtime_events.Response.model_fields[name].is_required()
    for name in ("id", "object", "status", "status_details", "output")
)


def _downmix_to_mono(audio: bytes, num_channels: int) -> bytes:
    """Average an interleaved multichannel frame down to mono.

    The session takes mono PCM, but a transport can capture interleaved
    stereo or more channels. Each sample is the average of the frame's
    channels, so a centered stereo capture keeps its level. Any incomplete
    final frame is dropped; mono audio is returned unchanged.
    """
    if num_channels == 1:
        return audio
    frame_size = 2 * num_channels
    complete = len(audio) - len(audio) % frame_size
    samples = struct.unpack(f"<{complete // 2}h", audio[:complete])
    return struct.pack(
        f"<{len(samples) // num_channels}h",
        *(
            sum(samples[i : i + num_channels]) // num_channels
            for i in range(0, len(samples), num_channels)
        ),
    )


def _fill_response_shape(raw: dict) -> bool:
    """Complete a response object with the defaults the floor version needs.

    Returns whether anything was filled. Only the fields the floor's
    ``Response`` model requires (and the usage block the floor's handler
    reads unguarded) are filled; the floor's ``usage`` model requires the
    two token-details blocks too, so missing keys inside a present usage
    block are filled with empty ones. The current version never calls this.
    """
    response = raw.get("response")
    if not isinstance(response, dict):
        response = {}
        raw["response"] = response
    filled = False
    for field, default in (
        ("id", "resp"),
        ("object", "realtime.response"),
        ("status", "completed"),
        ("status_details", None),
        ("output", []),
        # Zeros, not a fabricated real count: the parent reports these as
        # usage metrics, and a fabricated count would be worse than zeros.
        (
            "usage",
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_token_details": {},
                "output_token_details": {},
            },
        ),
    ):
        # A present-but-null field is as fatal to the floor as a missing one
        # (a null ``usage`` parses and then crashes the parent's unguarded
        # usage read) — except ``status_details``, whose null is the floor's
        # valid value; there only a missing field needs filling.
        value = response.get(field)
        if value is None and (default is not None or field not in response):
            response[field] = default
            filled = True
    # A present-but-partial usage block is as fatal to the floor as a
    # missing one: the floor's ``Usage`` model requires every key, so a
    # ``response.done`` carrying half of one fails to parse and the turn-end
    # signal is lost. Fill only the missing keys, keeping the server's
    # counts.
    usage = response.get("usage")
    if isinstance(usage, dict):
        for key, default in (
            ("input_tokens", 0),
            ("output_tokens", 0),
            ("total_tokens", 0),
            ("input_token_details", {}),
            ("output_token_details", {}),
        ):
            if key not in usage:
                usage[key] = default
                filled = True
    # The floor's handler reads ``status_details["error"]["message"]``
    # unguarded when a response failed, so a failed response without the
    # block would crash the receive loop and leave the session dead. A
    # message the parent can surface beats a dead session.
    if response.get("status") == "failed" and response.get("status_details") is None:
        response["status_details"] = {"error": {"message": "response failed"}}
        filled = True
    return filled


def _server_creates_responses(session: Any) -> bool:
    """Whether a ``session.created`` session object says the server owns turns.

    The voice-agent endpoint reports its turn posture on its first frame:
    ``turn_detection`` with ``create_response`` true means the server
    creates every response itself on its own turn detection. That is the
    session's turn capability: the endpoint refuses a client
    ``response.create`` (``duplex_engine_owns_turns``), cuts its own reply
    on a barge-in, and answers a ``conversation.item.truncate`` of that
    reply with ``item_not_found``.
    """
    if not isinstance(session, dict):
        return False
    turn_detection = session.get("turn_detection")
    return isinstance(turn_detection, dict) and turn_detection.get("create_response") is True


class _ServerEventAdapter:
    """A websocket that adapts uRun's server events to the parent's models.

    Sits between the connection and the parent's receive loop, which
    parses every message and dispatches the modeled ones. It makes the
    loop survive uRun's extensions:

    - The floor version's parser raises on any event type it has no model
      for, and the parent's receive loop runs that parser unguarded — so
      an unmodeled event would kill the receive task silently and leave
      the session dead. The current version returns ``None`` for unknown
      types, which the loop already ignores. The adapter drops unmodeled
      events on both versions, naming them in the log.

    - The legacy ``response.audio.delta`` alias for output audio (the
      speech-to-speech demo that predates this service handled both
      spellings) is rewritten to the current event's name, so the reply
      plays either way. Other aliases are not rewritten: a transcript
      alias would duplicate the streamed deltas.

    - On the floor version, a response event whose shape is too thin is
      completed with the fields the floor's models require (see
      :func:`_fill_response_shape`) instead of being dropped — the
      response is the only signal that the agent's turn ended, and
      dropping it would wedge the bot's speaking state.

    - ``session.queued`` and ``urun.admission`` go to the session callback
      and logs rather than the parent, which has no model for them.

    - The ``urun.transcript_preview`` vendor events (the display-preview
      opt-in's server side) have no model on any supported Pipecat
      version, so the parent's loop cannot see them; each one is validated
      here and handed to the service's preview handler to forward as a
      frame. A malformed one is dropped — an additive display event must
      never be fatal. An ``error`` event answering the opt-in itself (an
      older endpoint's ``unknown_event``, or a session with no transcript
      lane) is swallowed: the parent treats error events as fatal and
      would otherwise end the session over a purely optional feature.

    - The voice-agent endpoint owns its turns: its replies arrive as
      server-initiated responses, and a client ``response.create`` is
      refused with ``duplex_engine_owns_turns`` while the session keeps
      serving. The session's posture is reported to the service — from
      ``session.created`` (``turn_detection.create_response`` true: the
      server creates every response) or, failing that, from the first
      refusal — so the service stops asking. Those refusals, and
      ``item_not_found`` (the answer to a request naming an item the
      session does not hold, e.g. a ``conversation.item.truncate`` of a
      server-initiated reply), are non-fatal on the wire and are dropped
      here: the parent treats every error event it does not know as fatal
      and would end a healthy session over them. Every other error event
      passes through and stays fatal. uRun's error events carry no
      ``event_id``, which the parent's model requires, so one is filled in;
      ``queue_timeout`` (the capacity wait expired) is also reported to the
      session callback as ``failed``.

    Everything else passes through untouched.
    """

    def __init__(
        self,
        websocket: Any,
        on_session_event: Any = None,
        on_transcript_preview: Any = None,
        on_server_owns_turns: Any = None,
    ):
        self._websocket = websocket
        self._on_session_event = on_session_event
        self._on_transcript_preview = on_transcript_preview
        self._on_server_owns_turns = on_server_owns_turns
        # Output items whose transcript already arrived as streamed deltas.
        # The wire streams an item's spoken text as
        # ``response.output_audio_transcript.delta`` pieces and ends the item
        # with its ``.done``. The parent dispatches only the delta event, so a
        # done-only server's done is rewritten into one; the item ids that
        # already streamed keep their done untouched, so a delta-plus-done
        # stream never doubles its text.
        self._transcript_delta_items: set[str] = set()
        # Adapted messages waiting to be returned ahead of the next recv, in
        # order: a synthesized transcript delta must reach the parent before
        # the done event that triggered it.
        self._pending: deque[str] = deque()
        # Whether a send has met the closed connection. The first failed
        # send raises to the parent, which surfaces it as an error; the
        # service drops every later send instead of failing (and logging
        # an error) once per audio frame until the pipeline stops.
        self.send_closed = False

    async def send(self, message: str):
        try:
            return await self._websocket.send(message)
        except ConnectionClosed:
            self.send_closed = True
            raise

    async def close(self):
        return await self._websocket.close()

    def __aiter__(self):
        return self

    async def __anext__(self):
        # The parent's receive loop iterates its websocket and relies on the
        # connection's own iterator ending cleanly at a normal close (its
        # ``recv`` raises ``ConnectionClosedOK`` past the loop otherwise,
        # logging the session's every clean close as an unexpected
        # exception). Mirror that contract: a normal close ends iteration,
        # an abnormal one keeps raising. Queued messages go out first, in
        # order, before the socket is read again.
        while True:
            if self._pending:
                return self._pending.popleft()
            try:
                message = await self._websocket.recv()
            except ConnectionClosedOK:
                raise StopAsyncIteration
            if await self._maybe_forward_preview(message):
                continue
            adapted = self._adapt(message)
            if adapted is not None:
                return adapted

    async def _maybe_forward_preview(self, message: str) -> bool:
        """Route one ``urun.transcript_preview`` server event to the service.

        Returns whether the message was a preview event (consumed here —
        the parent's parser has no model for the type on any supported
        Pipecat version). The handler runs before the next socket read, so
        a preview never lands after the turn it belongs to.
        """
        try:
            raw = json.loads(message)
        except ValueError:
            return False
        if not isinstance(raw, dict) or raw.get("type") != "urun.transcript_preview":
            return False
        text = raw.get("text")
        rev = raw.get("rev")
        start_ms = raw.get("start_ms", 0)
        if (
            not isinstance(text, str)
            or isinstance(rev, bool)
            or not isinstance(rev, int)
            or isinstance(start_ms, bool)
            or not isinstance(start_ms, int)
        ):
            logger.warning(f"dropping malformed transcript preview event: {message[:120]}")
            return True
        if self._on_transcript_preview is None:
            logger.debug("ignoring transcript preview event: the session did not opt in")
            return True
        try:
            await self._on_transcript_preview(text=text, rev=rev, start_ms=start_ms)
        except Exception as exc:
            # A display event's consumer failing must never kill the
            # receive loop — the session's audio and transcripts ride on.
            logger.warning(f"transcript preview handler failed: {exc}")
        return True

    def _adapt(self, message: str) -> str | None:
        """Return the event to dispatch, or ``None`` to drop it."""
        try:
            raw = json.loads(message)
        except ValueError:
            logger.warning(f"dropping unparseable server event: {message[:120]}")
            return None
        kind = raw.get("type")
        rewritten = None
        if kind == "response.output_text.delta":
            # The endpoint streams every transcript chunk on two lanes with
            # identical text: the audio transcript lane, which the parent
            # handles for audio replies, and the text lane, which the parent
            # handles for text-only modality. Both handlers append to the
            # conversation context, so passing both doubles every assistant
            # message's text — observed on pipecat-ai 1.11.0 and 1.18.0. The
            # voice agent always answers with audio, so the transcript lane
            # is the authoritative one and the text lane is dropped.
            return None
        if kind == "response.audio.delta":
            # The legacy alias for output audio; the current event's name.
            raw["type"] = "response.output_audio.delta"
            kind = raw["type"]
        if kind == "error":
            # The opt-in's failure answer, swallowed: an older endpoint
            # answers the unknown client event with ``unknown_event``, and a
            # session without a transcript lane answers ``preview_unsupported``
            # — both name the opt-in. The parent treats every other error
            # event as fatal, and the session must survive a purely optional
            # feature being refused: previews stay off and the transcription
            # deltas flow as before.
            # uRun's own errors (``queue_timeout``, ``member_lost``) carry no
            # ``event_id``. The parent's model requires one: without it the
            # error is dropped below and the session dies with no ErrorFrame.
            raw.setdefault("event_id", "urun.error")
            error = raw.get("error")
            if (
                isinstance(error, dict)
                and error.get("code") in ("unknown_event", "preview_unsupported")
                and "urun.transcript_preview" in str(error.get("message", ""))
            ):
                logger.info(
                    "the endpoint does not support the transcript preview opt-in; "
                    "captions continue from the transcription deltas alone"
                )
                return None
            code = error.get("code") if isinstance(error, dict) else None
            if code == "duplex_engine_owns_turns":
                # A refused ``response.create``: the endpoint creates every
                # response itself and keeps serving. The refusal is the
                # posture's proof, so the service stops asking.
                logger.debug("the endpoint owns its turns; response.create refused (non-fatal)")
                self._emit_server_owns_turns("refusal")
                return None
            if code == "item_not_found":
                # A request naming an item the session does not hold — the
                # session keeps serving, only that one request is refused.
                message = error.get("message", "") if isinstance(error, dict) else ""
                logger.warning(f"the endpoint refused a request (non-fatal): {message}")
                return None
            if code == "queue_timeout":
                reason = error.get("message")
                logger.warning(f"session admission: failed ({reason})")
                self._emit_session_event("failed", reason)
        if kind == "response.output_audio_transcript.delta":
            # This item's transcript is streaming; its done event must not
            # synthesize a second copy.
            item = raw.get("item_id")
            if item is not None:
                self._transcript_delta_items.add(item)
        elif kind == "response.output_audio_transcript.done":
            rewritten = self._maybe_synthesize_transcript_delta(raw)
        elif kind == "response.done":
            # A new response's items start without streamed deltas.
            self._transcript_delta_items.clear()
        if kind == "session.queued":
            details = []
            position = raw.get("position")
            waited = raw.get("waited_ms")
            if type(position) is int and position >= 0:
                details.append(f"position {position}")
            if type(waited) is int and waited >= 0:
                details.append(f"waited {waited // 1000}s")
            detail = ", ".join(details)
            logger.info("session admission: queued" + (f" ({detail})" if detail else ""))
            self._emit_session_event("queued", detail or None)
            return None
        if kind == "urun.admission":
            # The dial's waiting status, sent while the session waits for a
            # seat — the only traffic on the socket until admission, so a
            # queued wait must not look like a dead session. Terminal
            # verdicts are loud: a rejected wait closes the socket next.
            status = raw.get("status")
            reason = raw.get("reason")
            line = f"session admission: {status}" + (f" ({reason})" if reason else "")
            if status in ("rejected", "failed"):
                logger.warning(line)
                self._emit_session_event("failed", reason)
            else:
                logger.info(line)
                self._emit_session_event("queued", reason)
            return None
        if kind == "session.created" and _server_creates_responses(raw.get("session")):
            self._emit_server_owns_turns("session")
        if kind == "session.updated":
            # The session is configured: the parent accepts audio from here.
            self._emit_session_event("ready", None)
        if kind not in _realtime_events._server_event_types:
            logger.debug(f"ignoring server event this Pipecat version has no model for: {kind}")
            return None
        if _RESPONSE_REQUIRES_FULL_SHAPE and kind in ("response.created", "response.done"):
            _fill_response_shape(raw)
        message = json.dumps(raw)
        try:
            _realtime_events.parse_server_event(message)
        except Exception as exc:
            logger.warning(f"dropping unparseable {kind} server event: {exc}")
            return None
        if rewritten is not None:
            # The synthesized delta goes out now, so the transcript text
            # precedes the turn's end; the original done — which the parent
            # still needs for its turn-end frames — rides the queue and
            # comes out of ``__anext__`` ahead of the next socket read.
            self._pending.append(message)
            return rewritten
        return message

    def _maybe_synthesize_transcript_delta(self, done: dict) -> str | None:
        """Rewrite a done-only transcript into the delta the parent dispatches.

        The parent's receive loop pushes transcript text only from
        ``response.output_audio_transcript.delta`` events; its ``.done``
        branch does not exist. The wire streams the text as deltas and ends
        the item with its done, but a done-only server is a case the adapter
        handles: a done carrying nonempty text for an item that streamed no
        deltas is rewritten into one delta event holding the full text, and
        the original done still passes through after it. An empty done is
        passed untouched: there is no text, and fabricating a placeholder
        would be worse than showing none. An item that already streamed
        deltas is untouched too — its text is already out, and re-sending
        the transcript would double it.
        """
        transcript = done.get("transcript")
        item = done.get("item_id")
        if not transcript or not item or item in self._transcript_delta_items:
            return None
        self._transcript_delta_items.add(item)
        delta = {
            "type": "response.output_audio_transcript.delta",
            "event_id": f"urun.transcript.done.{done.get('event_id', item)}",
            "response_id": done.get("response_id", ""),
            "item_id": item,
            "output_index": done.get("output_index", 0),
            "content_index": done.get("content_index", 0),
            "delta": transcript,
        }
        serialized = json.dumps(delta)
        try:
            # The same pre-validation every dispatched event gets: an
            # unparseable rewrite must be dropped, never reach the parent's
            # loop (whose parser raises on bad events on the floor version).
            _realtime_events.parse_server_event(serialized)
        except Exception as exc:
            logger.warning(f"dropping unsynthesizable transcript delta: {exc}")
            return None
        return serialized

    def _emit_session_event(self, event: str, reason: str | None):
        if self._on_session_event is not None:
            try:
                self._on_session_event(event, reason)
            except Exception as exc:
                logger.warning(f"session event callback failed: {exc}")

    def _emit_server_owns_turns(self, source: str):
        if self._on_server_owns_turns is not None:
            try:
                self._on_server_owns_turns(source)
            except Exception as exc:
                logger.warning(f"turn ownership callback failed: {exc}")


class UrunRealtimeVoiceService(OpenAIRealtimeLLMService):
    """A realtime speech-to-speech service for uRun's voice-agent endpoint.

    Extends :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`
    for uRun's combined ``voice-agent`` realtime session. It handles:

    - The default uRun realtime URL and the default model
      ``voice-agent``, so the pipeline
      ``Pipeline([transport.input(), UrunRealtimeVoiceService(), transport.output()])``
      dials the hosted endpoint with nothing else configured. The model
      rides the connect URL — uRun binds the session to it at upgrade
      time — so the session keeps the model it was dialed with: a
      runtime ``settings`` delta that changes the model is not applied,
      and the parent logs it as unsupported. The model is
      stripped from the ``session.update`` the parent sends afterwards:
      the session is already bound to the model at upgrade time, and an
      update naming one is refused by the endpoint's realtime sessions.
    - A loud construction-time error when no uRun API key is available
      (argument or ``URUN_API_KEY``), or when the resolved model is
      empty — a blank model would ride the connect URL as garbage.
    - uRun's session extensions: server events the endpoint sends that
      Pipecat has no model for (``session.queued`` capacity admission
      among them) are dropped with a log on both supported Pipecat
      versions — the floor version's parser raises on unknown types,
      which would otherwise kill the receive task silently — and the
      legacy ``response.audio.delta`` alias for output audio is mapped
      to the current event's name. See :class:`_ServerEventAdapter`.
    - Continuous audio: the parent sends every ``InputAudioRawFrame`` as
      an ``input_audio_buffer.append`` at 24 kHz mono, silence included.
      Audio captured at another rate is resampled to the session's 24 kHz
      first, so the wire format stays 24 kHz whatever the transport
      captures at. The endpoint does its own turn detection — no local
      VAD drives the session, and the pipeline sends whatever the mic
      captures.
    - Server-owned turns: the voice-agent endpoint creates every response
      itself, reports that posture on ``session.created``, and refuses a
      client ``response.create``. Once the session says so (or refuses
      one), the service never sends ``response.create`` or
      ``conversation.item.truncate`` — the standard pipeline shape with
      context aggregators runs its conversation setup and then lets the
      endpoint answer, and a barge-in is the endpoint's own cut. The
      endpoint's non-fatal refusals (``duplex_engine_owns_turns``,
      ``item_not_found``) never end the session; every other error event
      stays fatal.
    """

    Settings = OpenAIRealtimeLLMService.Settings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = URUN_REALTIME_URL,
        model: str = DEFAULT_URUN_VOICE_MODEL,
        settings: Settings | None = None,
        session_events: Callable[[str, str | None], None] | None = None,
        transcript_preview: bool = False,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: A uRun API key. Falls back to the ``URUN_API_KEY``
                environment variable; a missing key raises at
                construction, not at the first frame.
            base_url: The realtime endpoint's WebSocket URL.
            model: The voice-agent model id, bound to the session at
                upgrade time on the connect URL.
            settings: Runtime-updatable settings. A provided ``settings``
                delta is applied on top of the defaults and wins.
            session_events: Optional callback for session-level status the
                frame flow does not carry: ``("queued", reason)`` while the
                endpoint holds the dial in its admission queue, ``("ready",
                None)`` once the session is configured and accepts audio,
                and ``("failed", reason)`` on a terminal admission verdict or
                an expired capacity wait (the server closes the socket next). Errors during the
                session still arrive as ``ErrorFrame`` s; this callback is
                called synchronously from the service's receive task, so
                it must not block.
            transcript_preview: Opt in to the endpoint's interim
                transcripts for the user's utterance in progress,
                forwarded upstream as
                :class:`InterimTranscriptionFrame` s whose ``result`` is a
                :class:`TranscriptPreviewResult` — each revision replaces
                the shown hypothesis, and the completed transcript remains
                the authoritative final. The opt-in is a vendor client
                event sent once the session connects; an endpoint that
                does not know it answers with a swallowed error and the
                session continues without previews. Requires the session's
                input transcription to be configured — the preview rides
                the transcript lane, so opting in without transcription
                configures nothing.

        Raises:
            ValueError: No API key is available, or the resolved model —
                the ``model`` argument overlaid with the ``settings`` delta —
                is empty or whitespace-only.
        """
        resolved_api_key = api_key or os.environ.get("URUN_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "UrunRealtimeVoiceService requires a uRun API key: pass api_key=... or "
                "set the URUN_API_KEY environment variable."
            )
        # 1. The uRun defaults; 2. the caller's settings delta wins over them.
        default_settings = self.Settings(model=model)
        if settings is not None:
            default_settings.apply_update(settings)

        if _is_blank_model(default_settings.model):
            raise ValueError(
                "UrunRealtimeVoiceService needs a model id to connect; settings.model is empty"
            )

        super().__init__(
            api_key=resolved_api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )
        # The session's input is 24 kHz mono; transports capture at other
        # rates, so user audio is resampled to the session's rate before it
        # reaches the parent. A per-chunk resampler, not a streaming one: the
        # floor's streaming resampler holds output back and emits it in
        # bursts, which would arrive at the session bursty instead of paced.
        self._voice_resampler = create_file_resampler()
        self._session_events = session_events
        # The display-preview opt-in and its turn/revision state: the
        # utterance the previews belong to (their shared ``start_ms``) and
        # the last revision accepted for it, so a stale or reordered
        # preview — one whose revision the utterance already superseded —
        # is dropped instead of un-drawing newer text. The completed
        # transcript resets both: the final text won, and the next
        # utterance is a new display turn; the utterance that just
        # completed is remembered so a straggling revision of it — a
        # replayed event that would pass the revision test — cannot
        # re-open the closed turn's display.
        self._transcript_preview = transcript_preview
        self._preview_turn_start: int | None = None
        self._preview_last_rev = 0
        self._preview_last_text: str | None = None
        self._preview_done_turn: int | None = None
        # The session's turn posture: whether the endpoint creates every
        # response itself (see :meth:`_on_server_owns_turns`). Learned per
        # connection, from ``session.created`` or the first refusal.
        self._server_owns_turns = False
        # Set while the parent's response creation runs for a session whose
        # endpoint owns its turns: its response-start frame is withheld, as
        # no response was asked for — the endpoint's reply brings its own.
        self._withholding_response_start = False
        # Whether the endpoint's conversation already holds turns it produced
        # itself (a user utterance, a reply, a tool call). Once it does, the
        # local context is a mirror of that conversation, not history to
        # replay into it (see :meth:`_handle_context`). Reset per connection.
        self._server_conversation_started = False

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        """Send user audio at the session's 24 kHz mono, converting what differs.

        The endpoint's session takes 24 kHz mono PCM. The floor parent sends
        the frame verbatim, so audio captured at any other rate would reach
        the session mispitched and interleaved multichannel audio would be
        heard as a faster mono stream; the current parent resamples itself.
        Doing it here on both keeps the wire format at 24 kHz mono whatever
        the transport captures at, and the current parent's own resampler
        then sees a rate that already matches and passes the audio through.
        """
        audio = _downmix_to_mono(frame.audio, frame.num_channels)
        if frame.sample_rate == URUN_VOICE_SAMPLE_RATE:
            if audio is frame.audio:
                await super()._send_user_audio(frame)
                return
            await super()._send_user_audio(
                dataclasses.replace(frame, audio=audio, num_channels=1)
            )
            return
        audio = await self._voice_resampler.resample(
            audio, frame.sample_rate, URUN_VOICE_SAMPLE_RATE
        )
        if not audio:
            return
        await super()._send_user_audio(
            dataclasses.replace(
                frame, audio=audio, sample_rate=URUN_VOICE_SAMPLE_RATE, num_channels=1
            )
        )

    async def _connect(self):
        """Connect, and wrap the socket so uRun's session extensions survive.

        The parent's receive loop parses every message and dispatches the
        modeled ones; the adapter sits between the socket and that loop.
        When interim transcripts are opted in, the vendor client event goes
        out right after the connect: the endpoint streams them only to a
        session that asked for them, and an endpoint that does not know
        the event answers with an error the adapter swallows.
        """
        if self._websocket is None:
            # A new session reports its own turn posture and starts with an
            # empty conversation.
            self._server_owns_turns = False
            self._server_conversation_started = False
        await super()._connect()
        if self._websocket is not None:
            self._websocket = _ServerEventAdapter(
                self._websocket,
                on_session_event=self._session_events,
                on_transcript_preview=(
                    self._on_transcript_preview if self._transcript_preview else None
                ),
                on_server_owns_turns=self._on_server_owns_turns,
            )
            if self._transcript_preview:
                await self._websocket.send(
                    json.dumps({"type": "urun.transcript_preview", "enabled": True})
                )

    def _on_server_owns_turns(self, source: str) -> None:
        """Record that the endpoint creates every response itself.

        Called from the receive loop when ``session.created`` reports the
        posture (``source == "session"``) or when the endpoint refuses a
        ``response.create`` (``"refusal"``). A refused create never started
        a response, so the response the parent marked active for it is
        unmarked — a later request must not be held behind it.
        """
        if not self._server_owns_turns:
            logger.info(
                "the endpoint owns its turns: replies arrive as server-initiated responses, "
                "so response.create and conversation.item.truncate are not sent"
            )
        self._server_owns_turns = True
        if source == "refusal":
            # Pipecat 1.18+ tracks the in-flight response; the floor does not.
            if hasattr(self, "_response_active"):
                self._response_active = False
            if hasattr(self, "_response_create_owed"):
                self._response_create_owed = False

    async def _create_response(self):
        """Run the parent's response creation, minus the request the endpoint refuses.

        The parent sets the conversation up on the first call (the
        context's messages as conversation items, then a session update)
        and then asks for a response. When the endpoint owns its turns,
        the setup still runs and the ``response.create`` is dropped in
        :meth:`_ws_send`; the response-start frame the parent pushes for
        it is withheld, and its in-flight bookkeeping is undone — the
        endpoint's own reply brings its start and end. Tool results and
        appended messages reach the endpoint as conversation items; it
        continues its turn with them itself.
        """
        if not self._server_owns_turns:
            await super()._create_response()
            return
        # Pipecat 1.18+ tracks the in-flight response; the floor does not.
        was_active = getattr(self, "_response_active", None)
        self._withholding_response_start = True
        try:
            await super()._create_response()
        finally:
            self._withholding_response_start = False
        if was_active is not None:
            # No response was asked for: whatever was in flight (the
            # endpoint's own reply, or none) still is.
            self._response_active = was_active
        if hasattr(self, "_response_create_owed"):
            self._response_create_owed = False
        if hasattr(self, "_results_awaiting_response"):
            self._results_awaiting_response = False

    async def _handle_context(self, context, *args, **kwargs):
        """Take a context, without replaying the endpoint's own conversation into it.

        The parent treats the first context it sees as history to set the
        session up with: it sends the context's messages as conversation
        items (folded into one "previously saved conversation" user
        message), sends the session update again, and marks every tool
        result in it as already delivered. That is right for a context that
        arrives before the session's conversation begins. On an endpoint
        that owns its turns, a pipeline whose context aggregators never ask
        for a response up front first pushes a context after the endpoint
        has already been serving: typically after the first tool call,
        when the assistant aggregator records its result. By then every
        message in the context is the endpoint's own conversation mirrored
        locally. Replaying it would duplicate the conversation inside the
        live session, and on Pipecat 1.11 the open call's result would be
        marked delivered and never sent as its ``function_call_output``.
        So a first context that arrives after the endpoint's conversation
        has started is taken as an update: no replay, no second session
        update, and any tool result not yet sent goes out as its call's
        output. History meant to seed the session must reach the service
        before the first turn, e.g. with an ``LLMRunFrame`` queued at start.
        """
        if self._context is None and self._server_owns_turns and self._server_conversation_started:
            logger.debug(
                "the endpoint's conversation already started: the context mirrors it, "
                "so it is not replayed"
            )
            self._llm_needs_conversation_setup = False
            self._context = context
        await super()._handle_context(context, *args, **kwargs)

    async def _handle_evt_conversation_item_added(self, evt):
        """Note that the endpoint's conversation has begun, then handle the item.

        Items the service created itself during setup do not count: only
        an item the endpoint produced (a user utterance, a reply, a tool
        call) or a tool result answering one does.
        """
        if evt.item.id not in self._messages_added_manually:
            self._server_conversation_started = True
        await super()._handle_evt_conversation_item_added(evt)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, withholding the start of a response nobody asked for."""
        if self._withholding_response_start and isinstance(frame, LLMFullResponseStartFrame):
            return
        await super().push_frame(frame, direction)

    async def _on_transcript_preview(self, *, text: str, rev: int, start_ms: int) -> None:
        """Forward one accepted display revision upstream as a frame.

        The turn/revision state machine: a preview whose ``start_ms`` is
        new opens the next display turn (revisions restart there), one
        whose revision the utterance already superseded is stale and is
        dropped, and one whose text the last accepted revision already
        showed re-renders nothing (the revision still counts, so a later
        change is never mistaken for stale). What survives pushes upstream
        as an :class:`InterimTranscriptionFrame` marked with a
        :class:`TranscriptPreviewResult` — display-only, like every
        preview: nothing here touches the conversation, the agent's
        context, or the committed transcripts.
        """
        if start_ms == self._preview_done_turn:
            logger.debug(f"dropping transcript preview straggler of the turn at {start_ms} ms")
            return
        if start_ms != self._preview_turn_start:
            self._preview_turn_start = start_ms
            self._preview_last_rev = 0
            self._preview_last_text = None
            self._preview_done_turn = None
        if rev <= self._preview_last_rev:
            logger.debug(
                f"dropping stale transcript preview (rev {rev} <= {self._preview_last_rev})"
            )
            return
        self._preview_last_rev = rev
        if text == self._preview_last_text:
            return
        self._preview_last_text = text
        await self.push_frame(
            InterimTranscriptionFrame(
                text,
                "",
                time_now_iso8601(),
                result=TranscriptPreviewResult(item_id=None, rev=rev, start_ms=start_ms),
            ),
            direction=FrameDirection.UPSTREAM,
        )

    def _reset_preview_state(self):
        """Forget the current display turn: the completed transcript won.

        The utterance that just completed is remembered as done — a
        straggling revision of it cannot re-open its display. When no
        previewed turn is open (the endpoint completed an utterance it
        never previewed), the previously completed one stands: its
        stragglers stay blocked, and a genuinely new utterance — a
        ``start_ms`` the session has not completed — is unaffected.
        """
        if self._preview_turn_start is not None:
            self._preview_done_turn = self._preview_turn_start
        self._preview_turn_start = None
        self._preview_last_rev = 0
        self._preview_last_text = None

    async def handle_evt_input_audio_transcription_completed(self, evt):
        """Complete the user's transcript, and end its interim preview.

        The completed transcript is the utterance's authoritative text, so
        it wins over whatever the last preview showed: the preview state
        resets here, and a straggling revision of the finished utterance
        cannot un-draw the final. The parent's own handling (the
        ``TranscriptionFrame`` commit) runs unchanged.
        """
        self._reset_preview_state()
        await super().handle_evt_input_audio_transcription_completed(evt)

    async def _ws_send(self, message: dict):
        """Send a message the endpoint accepts.

        The parent's ``_send_session_update`` builds the update from the
        settings, model included — the model syncs into the session
        properties. The session is already bound to the model at upgrade
        time (the connect URL carries it), and the endpoint's realtime
        sessions refuse an update naming one, so the strip keeps the
        update within the fields the bound session accepts.

        When the endpoint owns its turns, ``response.create`` and
        ``conversation.item.truncate`` are not sent: the endpoint creates
        its responses itself and cuts its own reply on a barge-in, and it
        refuses both requests.

        Once a send has met the closed connection (surfaced once, as the
        parent's error), later sends are dropped: the pipeline keeps
        delivering audio until it stops, and each frame would otherwise
        fail and push another error.

        Args:
            message: The message dict to serialize and send.
        """
        if isinstance(self._websocket, _ServerEventAdapter) and self._websocket.send_closed:
            return
        kind = message.get("type")
        if self._server_owns_turns and kind in ("response.create", "conversation.item.truncate"):
            logger.trace(f"not sending {kind}: the endpoint owns its turns")
            return
        if kind == "session.update":
            session = message.get("session") or {}
            if isinstance(session, dict):
                session.pop("model", None)
        await super()._ws_send(message)
