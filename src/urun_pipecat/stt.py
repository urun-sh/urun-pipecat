#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun STT service for Pipecat.

Provides :class:`UrunSTTService`, a thin wrapper over Pipecat's
``OpenAIRealtimeSTTService`` for uRun's realtime transcription session
(``wss://inference.urun.sh/v1/realtime``). Streams interim and final
transcript frames, committing the audio buffer at every utterance
boundary — the pipeline's local VAD stops and input end. Finals are
commit-driven: the server finalizes a turn only when the client
commits, so uncommitted interim text is not durable across boundaries.
"""

import asyncio
import base64
import json
import os
import time
from collections import deque
from contextvars import ContextVar
from typing import Any, Literal
from urllib.parse import quote, unquote_plus, urlsplit, urlunsplit

from pipecat.frames.frames import EndFrame, ErrorFrame
from pipecat.services.openai._constants import OPENAI_SAMPLE_RATE
from pipecat.services.openai.stt import OpenAIRealtimeSTTService, OpenAIRealtimeSTTSettings
from pipecat.services.settings import STTSettings
from pipecat.transcriptions.language import Language
from pipecat.utils.types import is_given

URUN_REALTIME_URL = "wss://inference.urun.sh/v1/realtime"
"""WebSocket URL of the hosted uRun realtime endpoint (transcription and
voice-agent sessions)."""

DEFAULT_URUN_STT_MODEL = "parakeet-tdt-0.6b-v3:bf16"
"""Default STT model id (Parakeet TDT 0.6B v3)."""

_PENDING_AUDIO_MAX_BYTES = 60 * 24_000 * 2
"""Held-back audio cap while the session is not configured, in bytes.
The queue holds the audio at the rate the parent pipeline delivers it,
which is the session's 24 kHz on the Pipecat versions that resample
upstream of the service, and the pipeline's input rate on versions that
resample inside the parent's send (the package's 1.11 floor) — so the
same byte ceiling spans more or less real time depending on the
pipeline's rate. The queue exists to bridge the session-configuration
window; this much backlog means the session is dead, and the service
fails loudly instead of discarding speech."""

_INPUT_END_DRAIN_TIMEOUT = 2.0
"""Seconds the input-end shutdown waits for a late session configuration
to flush held-back audio. Ends either in a clean commit or, past the
wait, in a loud failure naming what was dropped: the queue exists to
bridge a sub-second configuration window, so this only trips when the
session is truly dead."""

_LAST_SEND_DELIVERED: ContextVar[bool | None] = ContextVar(
    "urun_pipecat_last_send_delivered", default=None
)
"""Outcome of the most recent wire send on the calling task.

:meth:`UrunSTTService._ws_send` records here whether the bytes it was
given actually reached the socket. The held-back-audio drain reads it
right after each step: a step sends through the parent's
``_send_audio``/``_commit_audio_buffer``, which swallow the wrapper's
return value. Task-local by construction — a send running on another
task records into that task's context and cannot stand in for this
one's outcome.
"""


class _PendingAudioOverflowError(RuntimeError):
    """Held-back audio passed its cap while the session was still dead.

    Internal marker, not a new contract: it raises exactly like the
    ``RuntimeError`` it always was, but ``push_error`` can tell it apart
    from a transport failure — the parent reports it from the frame
    task's context, possibly while the drain is awaiting its own send,
    and it is by construction not a drain-step failure: the drain sends
    through the parent, never through the held-back path that raises it.
    """


def _is_blank_model(value: object) -> bool:
    """Whether a model id is unusable: falsy, or empty after stripping.

    A whitespace-only id would ride the connect URL as garbage. The three
    checks (construction, runtime delta, connect) share this helper so they
    cannot drift apart; truthy non-string values keep their existing
    handling (they fail loudly later).
    """
    if not value:
        return True
    return isinstance(value, str) and not value.strip()


def _strip_transcription_model(message: dict) -> None:
    """Remove the transcription model from a ``session.update``, in place.

    uRun binds each realtime connection to exactly one transcription
    model at WebSocket upgrade time — the id rides the connect URL — and
    refuses a ``session.update`` whose transcription configuration names
    a model, whatever the value: the session's model is already fixed.
    The parent builds the update from Pipecat's settings, which carry
    the model, so strip it on the wire, from both the nested shape
    Pipecat sends today and the flat OpenAI shape, leaving the other
    transcription fields (language, prompt) intact.
    """
    if message.get("type") != "session.update":
        return
    session = message.get("session") or {}
    input_audio = (session.get("audio") or {}).get("input") or {}
    transcription = input_audio.get("transcription")
    if isinstance(transcription, dict):
        transcription.pop("model", None)
    flat = session.get("input_audio_transcription")
    if isinstance(flat, dict):
        flat.pop("model", None)


class UrunSTTService(OpenAIRealtimeSTTService):
    """A streaming STT service for uRun's realtime transcription session.

    Extends :class:`~pipecat.services.openai.stt.OpenAIRealtimeSTTService`
    to work with uRun's realtime transcription session. It handles:

    - The default uRun realtime URL
      (``wss://inference.urun.sh/v1/realtime``), so no OpenAI credentials
      are ever needed.
    - A loud construction-time error when no uRun API key is available,
      rather than failing on the first request.
    - Defaults matching uRun's hosted STT: model
      ``parakeet-tdt-0.6b-v3:bf16`` and English.
    - Server-side turn detection off. uRun does not offer server-side VAD
      on this session yet, so ``turn_detection`` must stay ``False`` (any
      other value raises at construction) and the pipeline's local VAD
      drives the audio-buffer commits.
    - The model id appended to the WebSocket URL at connect time
      (``&model=...``, URL-encoded), because uRun binds the session to its
      model at WebSocket upgrade time — the id must ride on the URL, not
      only in the parent's ``session.update``. A runtime settings update
      that changes the model therefore drops and re-establishes the
      connection (the same mechanism Pipecat's xAI STT service uses for
      its URL-configured settings) instead of sending a ``session.update``
      the session bound to the old model would refuse; any other changed
      field keeps the parent's in-place ``session.update`` behaviour.
    - The transcription model stripped from the ``session.update`` the
      parent builds: the session is already bound to its model at
      upgrade time and refuses an update naming one, so only the
      language and prompt ride the update.
    - Appended audio held back until the session is configured. An
      ``input_audio_buffer.append`` that reaches the server before the
      ``session.update`` locks the session into a plain realtime
      session, and the transcription-typed update is then refused — no
      transcripts, ever. Audio arriving before ``session.updated`` is
      queued and flushed in order once the session is ready. A flush
      step whose send fails keeps its entry queued — the parent
      reports transport failures through ``push_error`` and returns
      without raising — so a reconnect re-runs the flush on the new
      session, and input end still fails loudly if nothing recovers.
    - Commits at every utterance boundary, because finals are
      commit-driven: the server finalizes a turn's transcript only when
      the client commits, and uncommitted interim text is not durable
      across boundaries. The parent commits on the pipeline's local VAD
      stops; this service additionally commits whatever is left at input
      end (``EndFrame``), guarded on there being uncommitted audio, so
      trailing speech still reaches the server as a turn. The final the
      input-end commit triggers races the connection teardown, so it
      may not be observed by the pipeline — a pipeline that must observe
      its trailing final should end input on a VAD-stop boundary. A
      cancelled pipeline (``CancelFrame``) abandons its turn: no commit.
      A boundary commit that fires while audio is still held back is
      deferred behind it, so every turn keeps its own boundary — and if
      the session never configures, input end fails loudly instead of
      silently dropping held-back speech.
    """

    Settings = OpenAIRealtimeSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = URUN_REALTIME_URL,
        turn_detection: dict | Literal[False] | None = False,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the UrunSTTService.

        Args:
            api_key: A uRun organization API key. Falls back to the
                ``URUN_API_KEY`` environment variable. Constructing the
                service without a key raises a ``ValueError``.
            base_url: WebSocket URL of the uRun realtime endpoint.
                Defaults to the hosted endpoint,
                ``wss://inference.urun.sh/v1/realtime``.
            turn_detection: Server-side VAD configuration. Must be
                ``False`` (the default): uRun does not offer server-side
                VAD on this session yet.
            settings: Runtime-updatable settings. Defaults to the uRun
                model/language; a provided ``settings`` delta is applied
                on top of them and wins.

        Raises:
            ValueError: If no API key is available from ``api_key`` or the
                ``URUN_API_KEY`` environment variable; if ``turn_detection``
                is not ``False``; or if the resolved settings model is
                empty or whitespace-only.
        """
        resolved_api_key = api_key or os.environ.get("URUN_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "UrunSTTService requires a uRun API key: pass api_key=... or set "
                "the URUN_API_KEY environment variable."
            )

        if turn_detection is not False:
            raise ValueError(
                "uRun does not offer server-side VAD on its realtime transcription "
                "session yet; UrunSTTService requires turn_detection=False and "
                "commits on the pipeline's local VAD."
            )

        # 1. uRun defaults; 2. the caller's settings delta wins over them.
        default_settings = self.Settings(
            model=DEFAULT_URUN_STT_MODEL,
            language=Language.EN,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        if _is_blank_model(default_settings.model):
            raise ValueError("UrunSTTService needs a model id to connect; settings.model is empty")

        # Held-back audio and deferred boundary state. Set before the
        # parent's __init__ so no parent path can run against missing
        # attributes. A ``None`` queue entry is a deferred boundary
        # commit, so each early VAD stop keeps its own turn.
        self._pending_audio: deque[bytes | None] = deque()
        self._pending_audio_bytes = 0
        self._uncommitted_audio = False
        self._pending_overflow = False
        # Bumped by ``push_error`` for every transport error it reports
        # and never reset, so the held-back-audio drain can tell — with
        # a monotonic count rather than a shared flag a concurrent send
        # could clear — whether any error was reported while its step
        # was in flight.
        self._push_error_seq = 0

        # Audio the service has sent to the endpoint, in seconds —
        # the acknowledgement end of a feeder's pending-audio bound: a
        # feeder subtracts it from what it pushed to know how much of
        # its audio is still queued (see the property docs). Counted per
        # wire append that completed, in
        # :meth:`_ws_send`, so audio held back anywhere before the
        # socket — the pre-configuration queue, pipecat's inter-processor
        # queues, a parent-side resampler's retention — stays pending
        # from a feeder's perspective. Set before the parent's
        # ``__init__`` like the other pre-init state.
        self._consumed_audio_seconds = 0.0

        super().__init__(
            api_key=resolved_api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

    @property
    def consumed_audio_seconds(self) -> float:
        """Audio this service has handed to the endpoint so far, in seconds.

        Counts every audio append whose send completed — the input
        task's direct sends and the held-back audio the configuration
        drain delivers, measured as the bytes that actually reached the
        session. Audio the service still holds back does not count:
        from a feeder's perspective it is still pending, whether it
        sits in pipecat's inter-processor queues, in this service's
        held-back queue, or in a parent-side resampler's retention. A
        feeder that counts what it pushed can compare against this to
        know how much of its audio has not reached the endpoint yet,
        and hold back when that grows past its own bound.
        """
        return self._consumed_audio_seconds

    async def _websocket_connect(self, uri: str, **kwargs):
        """Connect, rebinding the dial's model and intent on the URL.

        uRun binds the transcription session to its model at WebSocket
        upgrade time and requires the upgrade request to carry both the
        model and ``intent=transcription`` — the admission-time assertion
        that the dial opens a transcription lane. The parent builds the
        query from ``base_url``; this override rebuilds it deterministically:
        the parameters the hub validates (``model`` and ``intent``) are
        dropped from the parent's spelling and re-appended from this
        service's settings, and any other parameters pass through
        unchanged. Rebuilding rather than appending keeps the dial correct
        even when the parent changes how it spells the URL.

        Args:
            uri: The websocket URI the parent builds from ``base_url``
                (``<base_url>?intent=transcription``).
            **kwargs: Additional arguments passed to the parent's
                ``_websocket_connect`` (e.g. the Authorization header).

        Returns:
            The connected websocket.

        Raises:
            ValueError: If the current settings model is empty or whitespace-only.
        """
        model = self._settings.model
        if _is_blank_model(model):
            raise ValueError("UrunSTTService needs a model id to connect; settings.model is empty")
        parts = urlsplit(uri)
        # The hub validates ``model`` and ``intent`` at admission and this
        # service owns both, so they are dropped from the parent's spelling
        # and re-appended from its settings. Unrelated fields pass through
        # in their ORIGINAL encoded form — never decoded and re-encoded —
        # so an opaque value (e.g. a non-UTF-8 percent-octet) cannot be
        # mangled in transit.
        kept = [
            pair
            for pair in parts.query.split("&")
            if pair and unquote_plus(pair.split("=", 1)[0]) not in ("model", "intent")
        ]
        dial_uri = urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                parts.path,
                "&".join([*kept, "intent=transcription", f"model={quote(model, safe='')}"]),
                parts.fragment,
            )
        )
        return await super()._websocket_connect(dial_uri, **kwargs)

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta, reconnecting on a model change.

        uRun binds the session to its model at WebSocket upgrade time, so a
        new model cannot take effect via ``session.update`` on the open
        socket — the server refuses a session.update naming a different
        transcription model. Follow Pipecat's xAI STT service (whose
        settings also live on the connect URL): suppress the in-place
        session.update, then disconnect and connect so the fresh
        connection's ``session.created`` makes the parent configure the
        session with the new settings. Other changed fields keep the
        parent's behaviour.

        Args:
            delta: An STT settings delta.

        Returns:
            Dict mapping changed field names to their previous values.

        Raises:
            ValueError: If the delta gives an empty or whitespace-only
                model id. Nothing is mutated on that path: the active
                session is left alone.
        """
        if is_given(delta.model) and _is_blank_model(delta.model):
            raise ValueError("UrunSTTService needs a model id to connect; settings.model is empty")
        if is_given(delta.model) and delta.model != self._settings.model and self._session_ready:
            # The socket is bound to the old model: a session.update naming the new one is refused.
            self._session_ready = False
        changed = await super()._update_settings(delta)
        if "model" in changed and self._websocket:
            await self._disconnect()
            await self._connect()
        return changed

    async def _ws_send(self, message: dict) -> bool:
        """Send a message, keeping ``session.update`` free of the model.

        The parent's ``_send_session_update`` builds the transcription
        configuration from the settings, model included; the strip keeps
        the update within the fields the bound session accepts (see
        :func:`_strip_transcription_model`).

        The send is owned here rather than delegated to the parent's
        ``_ws_send`` because the outcome has consumers on both sides of
        it, and the parent's version cannot serve either of them: it
        returns without raising on every failure path — including the
        disconnect window, where it neither sends nor reports — so its
        callers cannot tell a delivered send from a silently dropped
        one. An audio append whose send completed stops being pending
        for a feeder watching :attr:`consumed_audio_seconds` — the ack
        reads the wire payload, so audio a parent-side resampler still
        holds back is not counted as sent before it left, and an append
        the parent dropped at an empty resample is never counted at
        all — and the held-back-audio drain must not treat a step as
        delivered on the parent's word alone. This replicates the
        parent's body (identical on the package's 1.11 floor and the
        current release) and records the outcome instead: the return
        value for direct callers, :data:`_LAST_SEND_DELIVERED` for the
        drain, whose steps send through the parent's ``_send_audio`` and
        never see the return.

        Args:
            message: The message dict to serialize and send.

        Returns:
            Whether the serialized message reached the socket.
        """
        _strip_transcription_model(message)
        sent = False
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(json.dumps(message))
                sent = True
        except Exception as e:
            if not (self._disconnecting or not self._websocket):
                await self.push_error(
                    error_msg=f"Error sending message: {e}",
                    exception=e,
                )
        _LAST_SEND_DELIVERED.set(sent)
        if sent and message.get("type") == "input_audio_buffer.append":
            payload = base64.b64decode(message.get("audio") or "")
            self._consumed_audio_seconds += len(payload) / (OPENAI_SAMPLE_RATE * 2)
        return sent

    async def push_error(self, error_msg: str, **kwargs):
        """Count every transport error the held-back-audio drain answers for.

        Both supported Pipecat versions report a failed websocket send
        through this hook, inline with the failing send, and return
        without raising, so a completed ``_send_audio``/
        ``_commit_audio_buffer`` call is not proof the bytes reached the
        server. The count is monotonic on purpose: a shared boolean that
        a send clears before every attempt can be cleared by one task
        while another task's failure is still being reported through the
        awaited ``push_error``, and the drain would then pop a rejected
        entry as delivered — speech lost and uncounted. An error that
        lands while a drain step is in flight can only ever raise the
        count.

        The held-back cap's own error is exempt (see
        :class:`_PendingAudioOverflowError`): while the drain awaits its
        send, the frame task can trip the cap, and the parent reports
        that exception through this same hook from the frame task's
        context — where a count bump would fail a step whose bytes went
        out, re-sending them as duplicate speech and wedging a healthy
        session until a reconnect. That error is by construction not a
        drain-step failure — the drain sends through the parent, never
        through the held-back path that raises it — so it is recognized
        by class and skipped for the count, while still flowing to the
        parent's error channel unchanged.

        Args:
            error_msg: The error message, as the parent passes it.
            **kwargs: Parent-specific context (exception, category, ...),
                forwarded unchanged.
        """
        if not isinstance(kwargs.get("exception"), _PendingAudioOverflowError):
            self._push_error_seq += 1
        await super().push_error(error_msg, **kwargs)

    async def _send_audio(self, audio: bytes):
        """Hold audio back until the session is configured, in order.

        The server locks a session whose first client event is an
        ``input_audio_buffer.append`` into a plain realtime session and
        then refuses the transcription-typed ``session.update`` — no
        transcripts, ever. Queue anything that arrives before
        ``session.updated`` (and behind an unflushed queue, so live
        appends cannot overtake held-back ones) and let
        ``_handle_session_updated`` drain it.

        Args:
            audio: Raw audio bytes at the rate the parent pipeline
                delivers them: the session's 24 kHz on the Pipecat
                versions that resample upstream of the service, the
                pipeline's input rate on the versions that resample
                inside the parent's send (the package's 1.11 floor).

        Raises:
            _PendingAudioOverflowError: A ``RuntimeError`` — held-back
                audio has passed — or would pass —
                ``_PENDING_AUDIO_MAX_BYTES`` while the session is still
                not configured — the session is dead, and failing loudly
                beats silently discarding speech. The chunk is not
                retained, and a latch keeps every further frame raising
                the same error — even one that would fit — until the
                queue drains, so continued input cannot grow the backlog
                past the cap. Raised as its own subclass so
                ``push_error`` can tell the frame task's cap failures
                apart from the transport failures the drain must answer
                for.
        """
        if not audio:
            return
        self._uncommitted_audio = True
        if not self._session_ready or self._pending_audio:
            if self._pending_overflow or (
                self._pending_audio_bytes + len(audio) > _PENDING_AUDIO_MAX_BYTES
            ):
                self._pending_overflow = True
                raise _PendingAudioOverflowError(
                    "uRun transcription session did not become ready; held-back "
                    f"audio passed the {_PENDING_AUDIO_MAX_BYTES}-byte cap and more "
                    "speech kept arriving. Failing instead of silently discarding "
                    "speech. Check the realtime endpoint and API key."
                )
            self._pending_audio.append(audio)
            self._pending_audio_bytes += len(audio)
            return
        await super()._send_audio(audio)

    async def _commit_audio_buffer(self):
        """Commit the buffer, deferring while audio is still held back.

        The server finalizes a turn only on a client commit, and a commit
        that outruns held-back audio would finalize nothing: the speech
        is still client-side. If the session is not configured yet, or
        the queue has not drained, queue a ``None`` boundary marker and
        let the flush commit after the audio it closes, so every turn
        that started before the session was configured ends at its own
        boundary — two early VAD stops stay two turns, not one merged
        final.
        """
        if not self._session_ready or self._pending_audio:
            self._pending_audio.append(None)
            return
        self._uncommitted_audio = False
        await super()._commit_audio_buffer()

    async def _handle_session_updated(self, evt: dict):
        """Mark the session ready and drain the held-back audio, in order.

        Each queued chunk is appended ahead of any live audio (the gate
        holds new appends behind the queue until it is empty), and each
        ``None`` boundary marker commits right after the audio it
        closes, so every turn ends with every byte of its speech
        committed — and turns never merge. An entry leaves the queue
        only once its send or commit has completed — it is peeked, not
        popped, while in flight — so everything that keys off the queue
        sees the truth: an input end that lands mid-flush waits for the
        in-flight step instead of tearing down under it, and live audio
        queues behind it in order rather than racing it.

        A completed step is not proof of delivery: both supported
        Pipecat versions report a failed websocket send through
        ``push_error`` and return without raising, so the drain judges
        every step by two signals and stops at the first failure,
        leaving the failed entry — and everything queued behind it —
        queued. The first is the step's own send outcome, recorded per
        send by ``_ws_send`` and read task-locally, so a send running
        on another task cannot stand in for this one's; the second is
        the monotonic error count, which rises when any transport error
        is reported while the step is in flight — including one no code
        can attribute to the step — because an entry whose delivery is
        in doubt is re-sent on the recovered session rather than
        trusted. Both skip the held-back cap error (see
        ``push_error``): a frame task tripping the cap mid-drain cannot
        fail a step whose bytes went out. Every reconnect re-sends
        ``session.update``, whose
        ``session.updated`` reply re-runs this drain, so a recovered
        session delivers the queue on its own; a session that never
        recovers leaves the queue to the input-end failure, which
        reports the drop loudly. A queue that drains also clears the
        overflow latch: the session works again, and only a session
        that dies anew can trip the cap anew.

        Args:
            evt: The session updated event from the server.
        """
        await super()._handle_session_updated(evt)
        while self._pending_audio:
            chunk = self._pending_audio[0]
            # A step fails when its send is known to have failed —
            # ``_ws_send`` records ``False`` whenever it was asked to
            # send and the bytes did not reach the socket, including
            # the parent's silent disconnect-window no-op — or when an
            # unattributable error was reported while it was in flight.
            # ``None`` means the send was never reached: the parent
            # boundary consumed the entry itself (the 1.11 floor's
            # resampler emptying a chunk), which no retry can deliver.
            if chunk is None:
                step_errors = self._push_error_seq
                _LAST_SEND_DELIVERED.set(None)
                await super()._commit_audio_buffer()
                if _LAST_SEND_DELIVERED.get() is False or self._push_error_seq != step_errors:
                    return
                self._uncommitted_audio = any(
                    c is not None for c in self._pending_audio
                )
                self._pending_audio.popleft()
                continue
            step_errors = self._push_error_seq
            _LAST_SEND_DELIVERED.set(None)
            await super()._send_audio(chunk)
            if _LAST_SEND_DELIVERED.get() is False or self._push_error_seq != step_errors:
                return
            self._pending_audio.popleft()
            self._pending_audio_bytes -= len(chunk)
        self._pending_overflow = False

    async def stop(self, frame: EndFrame):
        """Commit trailing speech at input end, then tear down.

        Audio left in the buffer at input end would never produce a
        final — the server emits one only on a client commit. Commit
        before the parent's teardown (once it starts, sends are silently
        dropped), guarded on there being uncommitted audio: every
        VAD-driven turn already committed its own boundary. The final
        this triggers races the teardown, so a pipeline that must observe
        its trailing final should end input on a VAD-stop boundary.
        Cancellation (``CancelFrame``) does not commit: a cancelled
        pipeline abandons its turn.

        Speech still held back at input end — the session never
        configured — gets a short bounded window to flush and commit
        (``_INPUT_END_DRAIN_TIMEOUT``); past the window the teardown
        still runs, but the service then fails loudly rather than
        dropping held-back speech in silence: pipelines log and drop
        errors raised out of ``stop``, so the failure also surfaces as
        an ErrorFrame pushed before the teardown — where the pipeline
        observes it — on top of the raise for direct callers. The
        frame is not fatal: the pipeline tears down normally after it.

        Args:
            frame: The end frame triggering service shutdown.

        Raises:
            RuntimeError: If the drain window expired with audio still
                held back — the session never configured, so the
                held-back speech was dropped, loudly. An ErrorFrame
                carrying the same message is pushed first, so a
                pipeline sees the drop even though it swallows the
                raise.
        """
        failure = await self._flush_held_back_audio_at_input_end()
        if self._session_ready and not self._pending_audio and self._uncommitted_audio:
            self._uncommitted_audio = False
            await super()._commit_audio_buffer()
        if failure is not None:
            # Before the parent teardown: once it starts, sends and
            # pushes are dropped. Not fatal — a cancelled pipeline
            # still tears down cleanly after observing the drop.
            await self.push_error_frame(ErrorFrame(error=failure))
        await super().stop(frame)
        if failure is not None:
            raise RuntimeError(failure)

    async def _flush_held_back_audio_at_input_end(self) -> str | None:
        """Wait, bounded, for a late session configuration to flush the queue.

        The session-configuration window the queue bridges is
        sub-second; input end gives it one last chance — poll until the
        queue drains (``session.updated`` flushes and commits it on its
        own) or the window expires.

        Returns:
            A failure message when the window expired with audio still
            held back — the speech cannot be delivered anymore — or
            ``None`` when nothing was held back or it all flushed.

        """
        if not (self._uncommitted_audio or self._pending_audio):
            return None
        deadline = time.monotonic() + _INPUT_END_DRAIN_TIMEOUT
        while (not self._session_ready or self._pending_audio) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        if not self._session_ready or self._pending_audio:
            deferred = sum(1 for c in self._pending_audio if c is None)
            return (
                "uRun transcription session did not become ready before input "
                f"ended; dropping {self._pending_audio_bytes} bytes of held-back "
                f"speech and {deferred} deferred utterance boundaries instead of "
                "closing in silence. Check the realtime endpoint and API key."
            )
        return None
