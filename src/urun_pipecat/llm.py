#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""uRun LLM service for Pipecat.

Provides :class:`UrunLLMService`, an OpenAI-compatible chat-completions LLM
service for the uRun inference endpoint. Reasoning-capable uRun models stream
their reasoning on the delta's ``reasoning_content`` field (never inside
``content``); this service maps it to Pipecat's thought frames so it is
available to observers and logging without being sent to TTS.
"""

import inspect
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from openai.types.chat import ChatCompletionChunk
from pipecat.frames.frames import (
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.settings import NOT_GIVEN, NotGiven

URUN_API_BASE_URL = "https://inference.urun.sh/v1"
"""Base URL of the hosted uRun inference endpoint (OpenAI-compatible)."""

DEFAULT_URUN_MODEL = "qwen3.8-27b:nvfp4"
"""Default model id.

Model ids are exact catalog ids — a name plus its quantization suffix, as
returned by ``GET /v1/models`` for your organization's API key. The hosted
endpoint does not resolve bare names for API keys, so the default pins the
full id. Any model id from that listing can be used instead; pass your own
via ``settings=UrunLLMService.Settings(model=...)``. See the
uRun inference API documentation for the authoritative model list.
"""

URUN_VOICE_PROFILE_HEADER = "X-Urun-Profile"
"""HTTP header that selects a uRun streaming profile."""

URUN_VOICE_PROFILE_VALUE = "voice"
"""Profile value for sentence-boundary flushing on the voice streaming profile.

TODO: the voice streaming profile is not available on the hosted endpoint
yet. Enabling ``UrunLLMService.Settings.voice_profile`` raises until it
does.
"""


@dataclass
class UrunLLMSettings(OpenAILLMService.Settings):
    """Settings for UrunLLMService.

    Parameters:
        voice_profile: Enable the uRun voice streaming profile
            (sentence-boundary flushing via ``X-Urun-Profile: voice``).
            Off by default. Not implemented yet — enabling it raises a
            ``NotImplementedError`` until the profile is available.
    """

    voice_profile: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class UrunLLMService(OpenAILLMService):
    """An OpenAI-compatible LLM service for the uRun inference endpoint.

    Extends :class:`~pipecat.services.openai.llm.OpenAILLMService` to work
    with uRun's OpenAI-compatible ``/v1/chat/completions`` lane while
    maintaining compatibility with the OpenAI-style interface. It handles:

    - The default uRun base URL (``https://inference.urun.sh/v1``), so no
      OpenAI credentials are ever needed.
    - A loud construction-time error when no uRun API key is available,
      rather than failing on the first request.
    - Extraction of ``reasoning_content`` from the streaming delta:
      reasoning-capable uRun models stream reasoning on the delta's
      ``reasoning_content`` field, never inside ``content``. It is emitted as
      ``LLMThoughtStartFrame`` / ``LLMThoughtTextFrame`` /
      ``LLMThoughtEndFrame`` — never ``LLMTextFrame`` — so it stays
      accessible to observers and logging without being sent to TTS.

    Reasoning is only mapped on the streaming lane that Pipecat pipelines
    use; the one-shot non-streaming ``run_inference()`` inherits the base
    behaviour and does not emit thought frames.
    """

    Settings = UrunLLMSettings
    _settings: Settings

    # Settings fields the base classes genuinely apply at runtime — either
    # re-read from ``self._settings`` on every request, or handled by the
    # inherited ``LLMService._update_settings`` (which sets the
    # incomplete-turn-filtering flag, swaps the completion config, and
    # recomposes the system instruction). Runtime updates to them take
    # effect, so they must not be reported as unhandled.
    _RUNTIME_APPLIED_FIELDS = frozenset(
        {
            "model",
            "system_instruction",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "filter_incomplete_user_turns",
            "user_turn_completion_config",
            "extra",
        }
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = URUN_API_BASE_URL,
        model: str | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the UrunLLMService.

        Args:
            api_key: A uRun organization API key. Falls back to the
                ``URUN_API_KEY`` environment variable. Constructing the
                service without a key raises a ``ValueError``.
            base_url: Base URL of the uRun inference endpoint. Defaults to
                the hosted endpoint, ``https://inference.urun.sh/v1``.
            model: The uRun model id to use. Defaults to
                :data:`DEFAULT_URUN_MODEL`; any id from ``GET /v1/models``
                works.

                .. deprecated:: 0.0.105
                    Use ``settings=UrunLLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.

        Raises:
            ValueError: If no API key is available from ``api_key`` or the
                ``URUN_API_KEY`` environment variable.
            NotImplementedError: If the voice streaming profile is enabled
                (not available yet on the hosted endpoint).
        """
        resolved_api_key = api_key or os.environ.get("URUN_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "UrunLLMService requires a uRun API key: pass api_key=... or set "
                "the URUN_API_KEY environment variable."
            )

        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model=DEFAULT_URUN_MODEL,
            voice_profile=False,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        # 3. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        self._check_voice_profile(default_settings.voice_profile)

        super().__init__(
            api_key=resolved_api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

    def _check_voice_profile(self, voice_profile: bool | None | NotGiven) -> None:
        """Fail loudly if the voice streaming profile is requested.

        The profile (sentence-boundary flushing via ``X-Urun-Profile: voice``)
        is not available on the hosted endpoint yet and must not be enabled;
        there is no silent fallback to unprofiled streaming.

        Args:
            voice_profile: The requested voice profile setting.

        Raises:
            NotImplementedError: If ``voice_profile`` is enabled.
        """
        if voice_profile is True:
            raise NotImplementedError(
                "The uRun voice streaming profile is not available yet. "
                "Leave UrunLLMService.Settings.voice_profile off (the default)."
            )

    async def _update_settings(self, update: Settings) -> dict[str, Any]:
        """Apply a settings update, rejecting the unavailable voice profile.

        The delta is validated *before* it is applied: the inherited
        ``_update_settings`` chain ends in ``ServiceSettings.apply_update``,
        which mutates the settings store, so a rejected ``voice_profile``
        update must not leave the store holding the rejected value — a
        repeat of the same update would then compare equal and be silently
        accepted.

        Args:
            update: The settings delta to apply.

        Returns:
            A dict mapping each changed field name to its pre-update value.

        Raises:
            NotImplementedError: If the update enables the voice streaming
                profile. Raised before the store is touched, so the store
                keeps its previous value.
        """
        self._check_voice_profile(update.voice_profile)

        changed = await super()._update_settings(update)

        if not changed:
            return changed

        # The base classes apply these fields at runtime (per-request
        # re-reads or the inherited LLMService._update_settings); anything
        # else cannot be applied at runtime yet; warn rather than staying
        # silent.
        self._warn_unhandled_updated_settings(changed.keys() - self._RUNTIME_APPLIED_FIELDS)

        return changed

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Wrap the chat completion stream to handle ``reasoning_content``.

        Reasoning-capable uRun models include a ``reasoning_content`` field on
        the streaming delta. This wrapper extracts those chunks and emits
        them as ``LLMThought*Frame`` objects — never ``LLMTextFrame`` — so
        reasoning reaches observers and logging without being sent to TTS.

        Args:
            context: The LLM context for the completion request.

        Returns:
            An async iterator of chat completion chunks where
            ``reasoning_content`` has been emitted as ``LLMThought*Frame``
            side effects.
        """
        stream = await super().get_chat_completions(context)
        return self._handle_reasoning_content(stream)

    async def _handle_reasoning_content(
        self, stream: AsyncIterator[ChatCompletionChunk]
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Handle ``reasoning_content`` in a chunk stream.

        Inspects each chunk for a ``reasoning_content`` field on the delta and
        emits ``LLMThoughtStartFrame`` / ``LLMThoughtTextFrame`` /
        ``LLMThoughtEndFrame`` as side effects. A thought block is closed when
        visible output (``content`` or a tool call) follows the reasoning, or
        when the stream ends. Every chunk is still yielded so the base
        OpenAI loop can process metadata such as token usage, model name, tool
        calls, and audio transcripts.

        Notes:
            ``BaseOpenAILLMService._process_context()`` closes the wrapper
            iterator returned from ``get_chat_completions()``, but it does not
            close the inner OpenAI stream directly. This wrapper closes that
            inner stream in a ``finally`` block so it is released promptly,
            including if the response is cancelled very early, for example due
            to an interruption right after the request starts. The close is
            itself wrapped in a nested ``try/finally`` (the shape of Pipecat's
            own NVIDIA service), so it still runs if the final thought-end
            push raises — for instance during cancellation or teardown, the
            very case the close exists for.

            The reasoning state is local to each call, so one wrapper instance
            is used per completion and no per-response instance state needs
            resetting.

        Args:
            stream: The original chat completion stream.

        Yields:
            Chat completion chunks, unchanged.
        """
        has_reasoning = False
        try:
            async for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta:
                    delta = chunk.choices[0].delta
                    rc = getattr(delta, "reasoning_content", None)
                    if rc:
                        if not has_reasoning:
                            await self.stop_ttfb_metrics()
                            has_reasoning = True
                            await self.push_frame(LLMThoughtStartFrame())
                        await self.push_frame(LLMThoughtTextFrame(text=rc))
                    elif has_reasoning and (delta.content or delta.tool_calls):
                        await self.push_frame(LLMThoughtEndFrame())
                        has_reasoning = False
                yield chunk
        finally:
            try:
                if has_reasoning:
                    # The stream ended (or was cancelled) while still in a
                    # thought block; close it so every start has an end.
                    await self.push_frame(LLMThoughtEndFrame())
                    has_reasoning = False
            finally:
                await self._close_inner_stream(stream)

    async def _close_inner_stream(self, stream: AsyncIterator[ChatCompletionChunk]) -> None:
        """Eagerly close the underlying OpenAI streaming response.

        The OpenAI Python SDK exposes ``close()`` on this stream object.
        Closing here complements the base OpenAI cleanup path and keeps
        teardown local to this adapter, including early interruption or
        cancellation cases.

        Args:
            stream: The stream to close.
        """
        close = getattr(stream, "close", None)
        if close is None:
            return
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception(
                "UrunLLMService: error while closing underlying chat completion stream"
            )
