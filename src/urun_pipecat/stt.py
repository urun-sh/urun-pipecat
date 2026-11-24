#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun STT service for Pipecat.

Provides :class:`UrunSTTService`, a thin wrapper over Pipecat's
``OpenAIRealtimeSTTService`` for uRun's realtime transcription session
(``wss://inference.urun.sh/v1/realtime``). Streams interim and final
transcript frames and commits on the pipeline's local VAD.
"""

import os
from typing import Any, Literal
from urllib.parse import quote

from pipecat.services.openai.stt import OpenAIRealtimeSTTService, OpenAIRealtimeSTTSettings
from pipecat.services.settings import STTSettings
from pipecat.transcriptions.language import Language
from pipecat.utils.types import is_given

URUN_REALTIME_URL = "wss://inference.urun.sh/v1/realtime"
"""WebSocket URL of the hosted uRun realtime endpoint (transcription sessions)."""

DEFAULT_URUN_STT_MODEL = "nemotron-3.5-asr:fp16"
"""Default STT model id (the shared nemotron ASR card)."""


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
