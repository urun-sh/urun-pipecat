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

import os
from collections import deque
from typing import Any, Literal
from urllib.parse import quote

from pipecat.frames.frames import EndFrame
from pipecat.services.openai.stt import OpenAIRealtimeSTTService, OpenAIRealtimeSTTSettings
from pipecat.services.settings import STTSettings
from pipecat.transcriptions.language import Language
from pipecat.utils.types import is_given

URUN_REALTIME_URL = "wss://inference.urun.sh/v1/realtime"
"""WebSocket URL of the hosted uRun realtime endpoint (transcription sessions)."""

DEFAULT_URUN_STT_MODEL = "nemotron-3.5-asr:fp16"
"""Default STT model id (the shared nemotron ASR card)."""

_PENDING_AUDIO_MAX_BYTES = 60 * 24_000 * 2
"""Held-back audio cap while the session is not configured: 60 s of
16-bit mono PCM at the session's 24 kHz rate. The queue exists to bridge
the session-configuration window; this much backlog means the session
is dead, and the service fails loudly instead of discarding speech."""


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
      ``nemotron-3.5-asr:fp16`` and English.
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
      queued and flushed in order once the session is ready.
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
        # attributes.
        self._pending_audio: deque[bytes] = deque()
        self._pending_audio_bytes = 0
        self._uncommitted_audio = False
        self._commit_after_ready = False

        super().__init__(
            api_key=resolved_api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

    async def _websocket_connect(self, uri: str, **kwargs):
        """Connect, appending the model id to the URL.

        uRun binds the transcription session to its model at WebSocket
        upgrade time, so the model id must be on the URL, not only in the
        ``session.update`` the parent sends. Read from the current
        settings so a settings update that changes the model reconnects
        to the right URL.

        Args:
            uri: The websocket URI the parent builds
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
        return await super()._websocket_connect(f"{uri}&model={quote(model, safe='')}", **kwargs)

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

    async def _ws_send(self, message: dict):
        """Send a message, keeping ``session.update`` free of the model.

        The parent's ``_send_session_update`` builds the transcription
        configuration from the settings, model included; the strip keeps
        the update within the fields the bound session accepts (see
        :func:`_strip_transcription_model`).

        Args:
            message: The message dict to serialize and send.
        """
        _strip_transcription_model(message)
        await super()._ws_send(message)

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
            audio: Raw audio bytes at 24 kHz.

        Raises:
            RuntimeError: If the queue grows past
                ``_PENDING_AUDIO_MAX_BYTES`` while the session is still
                not configured — the session is dead, and failing loudly
                beats silently discarding speech.
        """
        if not audio:
            return
        self._uncommitted_audio = True
        if not self._session_ready or self._pending_audio:
            self._pending_audio.append(audio)
            self._pending_audio_bytes += len(audio)
            if self._pending_audio_bytes > _PENDING_AUDIO_MAX_BYTES:
                raise RuntimeError(
                    "uRun transcription session did not become ready while "
                    f"{self._pending_audio_bytes} bytes of audio were held back "
                    f"(over {_PENDING_AUDIO_MAX_BYTES}); failing instead of silently "
                    "discarding speech. Check the realtime endpoint and API key."
                )
            return
        await super()._send_audio(audio)

    async def _commit_audio_buffer(self):
        """Commit the buffer, deferring while audio is still held back.

        The server finalizes a turn only on a client commit, and a commit
        that outruns held-back audio would finalize nothing: the speech
        is still client-side. If the session is not configured yet, or
        the queue has not drained, remember the boundary and let the
        flush fire the commit, so a turn that started before the session
        was configured still ends at its own boundary.
        """
        if not self._session_ready or self._pending_audio:
            self._commit_after_ready = True
            return
        self._uncommitted_audio = False
        await super()._commit_audio_buffer()

    async def _handle_session_updated(self, evt: dict):
        """Mark the session ready and drain the held-back audio, in order.

        Each queued chunk is appended ahead of any live audio (the gate
        holds new appends behind the queue until it is empty), then a
        boundary commit deferred by an early VAD stop fires, so the
        turn ends with every byte of its speech committed.

        Args:
            evt: The session updated event from the server.
        """
        await super()._handle_session_updated(evt)
        while self._pending_audio:
            chunk = self._pending_audio.popleft()
            self._pending_audio_bytes -= len(chunk)
            await super()._send_audio(chunk)
        if self._commit_after_ready:
            self._commit_after_ready = False
            self._uncommitted_audio = False
            await super()._commit_audio_buffer()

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

        Args:
            frame: The end frame triggering service shutdown.
        """
        if self._session_ready and not self._pending_audio and self._uncommitted_audio:
            self._uncommitted_audio = False
            await super()._commit_audio_buffer()
        await super().stop(frame)
