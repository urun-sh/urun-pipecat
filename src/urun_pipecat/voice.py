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
from pipecat.frames.frames import InputAudioRawFrame, InterimTranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events as _realtime_events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.utils.time import time_now_iso8601
from websockets.exceptions import ConnectionClosedOK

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

    - uRun's ``urun.admission`` waiting status is dropped (the parent has
      no model for it) but reported at INFO while the session waits for a
      seat — the only traffic on the socket until admission — and at
      WARNING for a terminal verdict, which the server follows by closing
      the socket.

    - The ``urun.transcript_preview`` vendor events (the display-preview
      opt-in's server side) have no model on any supported Pipecat
      version, so the parent's loop cannot see them; each one is validated
      here and handed to the service's preview handler to forward as a
      frame. A malformed one is dropped — an additive display event must
      never be fatal. An ``error`` event answering the opt-in itself (an
      older endpoint's ``unknown_event``, or a session with no transcript
      lane) is swallowed: the parent treats error events as fatal and
      would otherwise end the session over a purely optional feature.

    Everything else passes through untouched.
    """

    def __init__(
        self, websocket: Any, on_session_event: Any = None, on_transcript_preview: Any = None
    ):
        self._websocket = websocket
        self._on_session_event = on_session_event
        self._on_transcript_preview = on_transcript_preview
        # Output items whose transcript already arrived as streamed deltas.
        # uRun's production endpoint sends only ``response.output_audio_transcript.done``
        # for an item — no deltas at all — and the parent dispatches only the
        # delta event, so a done without a delta is rewritten into one; the
        # item ids that already streamed keep their done untouched, so a
        # delta-plus-done stream never doubles its text.
        self._transcript_delta_items: set[str] = set()
        # Adapted messages waiting to be returned ahead of the next recv, in
        # order: a synthesized transcript delta must reach the parent before
        # the done event that triggered it.
        self._pending: deque[str] = deque()

    async def send(self, message: str):
        return await self._websocket.send(message)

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
        branch does not exist. uRun's endpoint, however, sends a done-only
        transcript — no deltas — so the complete text would otherwise never
        reach the pipeline as text. A done carrying nonempty text for an
        item that streamed no deltas is therefore rewritten into one delta
        event holding the full text, and the original done still passes
        through after it. An empty done is passed untouched: there is no
        text, and fabricating a placeholder would be worse than showing
        none. An item that already streamed deltas is untouched too — its
        text is already out, and re-sending the transcript would double it.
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
                and ``("failed", reason)`` on a terminal admission verdict
                (the server closes the socket next). Errors during the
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
        await super()._connect()
        if self._websocket is not None:
            self._websocket = _ServerEventAdapter(
                self._websocket,
                on_session_event=self._session_events,
                on_transcript_preview=(
                    self._on_transcript_preview if self._transcript_preview else None
                ),
            )
            if self._transcript_preview:
                await self._websocket.send(
                    json.dumps({"type": "urun.transcript_preview", "enabled": True})
                )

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
        """Send a message, keeping ``session.update`` free of the model.

        The parent's ``_send_session_update`` builds the update from the
        settings, model included — the model syncs into the session
        properties. The session is already bound to the model at upgrade
        time (the connect URL carries it), and the endpoint's realtime
        sessions refuse an update naming one, so the strip keeps the
        update within the fields the bound session accepts.

        Args:
            message: The message dict to serialize and send.
        """
        if message.get("type") == "session.update":
            session = message.get("session") or {}
            if isinstance(session, dict):
                session.pop("model", None)
        await super()._ws_send(message)
