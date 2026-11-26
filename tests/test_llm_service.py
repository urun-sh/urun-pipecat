#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for UrunLLMService.

Runs the service against a local aiohttp fake of uRun's
``/v1/chat/completions`` SSE lane: interleaved ``reasoning_content`` and
``content`` deltas plus a tool call, per the uRun inference API contract.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams
from pipecat.tests.utils import run_test
from pipecat.turns.user_turn_completion_mixin import UserTurnCompletionConfig

try:
    # Pipecat 1.17 moved turn completion onto this extension; 1.11, the
    # other supported version, predates it and keeps the service privates
    # the helpers below fall back to.
    from pipecat.turns.user_stop.llm_turn_completion.llm_extension import (
        LLMTurnCompletionLLMExtension,
    )
except ImportError:
    LLMTurnCompletionLLMExtension = None

from urun_pipecat import UrunLLMService

REQUEST_BODIES: list[dict] = []
"""Bodies received by the fake server, for request-shape assertions."""

MODEL = "qwen3.8-27b:nvfp4"

INTERESTING_FRAMES = (
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    LLMThoughtEndFrame,
    FunctionCallsStartedFrame,
)


def _chunk(
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    with_choices: bool = True,
) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1789200000,
        "model": MODEL,
    }
    if with_choices:
        choice: dict[str, Any] = {"index": 0, "delta": delta or {}, "finish_reason": None}
        if finish_reason is not None:
            choice["finish_reason"] = finish_reason
        chunk["choices"] = [choice]
    else:
        chunk["choices"] = []
        if usage is not None:
            chunk["usage"] = usage
    return chunk


def _sse(*payloads: Any) -> bytes:
    body = b""
    for payload in payloads:
        if isinstance(payload, str):
            body += f"data: {payload}\n\n".encode()
        else:
            body += b"data: " + json.dumps(payload).encode() + b"\n\n"
    return body


@dataclass
class ToolCall:
    name: str = "get_weather"
    id: str = "call_0"
    arguments: str = '{"city":"Paris"}'


@dataclass
class CompletionScript:
    """A scripted streaming response, in uRun's fixed chunk order."""

    reasoning: list[str] = field(default_factory=list)
    content: list[str] = field(default_factory=list)
    tool_call: ToolCall | None = None

    def payloads(self) -> list[Any]:
        payloads: list[Any] = [_chunk(delta={"role": "assistant"})]
        for text in self.reasoning:
            payloads.append(_chunk(delta={"reasoning_content": text}))
        for text in self.content:
            payloads.append(_chunk(delta={"content": text}))
        if self.tool_call is not None:
            # OpenAI fragment convention: first fragment carries id/type/name,
            # later fragments carry only argument continuations.
            half = len(self.tool_call.arguments) // 2
            payloads.append(
                _chunk(
                    delta={
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": self.tool_call.id,
                                "type": "function",
                                "function": {
                                    "name": self.tool_call.name,
                                    "arguments": self.tool_call.arguments[:half],
                                },
                            }
                        ]
                    }
                )
            )
            payloads.append(
                _chunk(
                    delta={
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "arguments": self.tool_call.arguments[half:],
                                },
                            }
                        ]
                    }
                )
            )
            payloads.append(_chunk(delta={}, finish_reason="tool_calls"))
        else:
            payloads.append(_chunk(delta={}, finish_reason="stop"))
        payloads.append(
            _chunk(
                with_choices=False,
                usage={"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            )
        )
        payloads.append("[DONE]")
        return payloads


@dataclass
class Refusal:
    """A scripted HTTP refusal, in OpenAI's error envelope shape."""

    status: int = 401
    message: str = "Invalid API key provided."


@pytest.fixture
async def urun_server():
    """A local fake of the uRun ``/v1/chat/completions`` SSE lane.

    Each request consumes the next scripted completion or refusal.
    """
    REQUEST_BODIES.clear()
    scripts: list[CompletionScript | Refusal] = []

    async def handler(request: web.Request) -> web.Response:
        REQUEST_BODIES.append(await request.json())
        script = scripts.pop(0)
        if isinstance(script, Refusal):
            return web.json_response(
                {"error": {"message": script.message, "type": "invalid_request_error"}},
                status=script.status,
            )
        return web.Response(
            body=_sse(*script.payloads()),
            content_type="text/event-stream",
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]

    class Server:
        async def completions_url(self) -> str:
            return f"http://127.0.0.1:{port}/v1"

        def queue(self, *script: CompletionScript | Refusal) -> None:
            scripts.extend(script)

        async def close(self) -> None:
            await runner.cleanup()

    server = Server()
    yield server
    await server.close()


def _filter(frames: list[Frame], classes=INTERESTING_FRAMES) -> list[Frame]:
    return [f for f in frames if isinstance(f, classes)]


@contextmanager
def _capture_warnings() -> Iterator[list[str]]:
    """Capture loguru WARNING-level messages emitted inside the block."""
    records: list[str] = []
    sink_id = logger.add(records.append, level="WARNING")
    try:
        yield records
    finally:
        logger.remove(sink_id)


async def _run_llm(service: UrunLLMService, context: LLMContext) -> tuple[list[Frame], list[Frame]]:
    return await run_test(
        service,
        frames_to_send=[LLMContextFrame(context)],
        send_end_frame=True,
        start_timeout=5.0,
    )


class TestConstruction:
    async def test_missing_api_key_raises_at_construction(self, monkeypatch):
        monkeypatch.delenv("URUN_API_KEY", raising=False)
        with pytest.raises(ValueError, match="URUN_API_KEY"):
            UrunLLMService()

    async def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_env")
        service = UrunLLMService()
        assert service._settings.model is not None

    async def test_voice_profile_raises_not_implemented(self):
        with pytest.raises(
            NotImplementedError, match="voice streaming profile is not available yet"
        ):
            UrunLLMService(
                api_key="urun_sk_x",
                settings=UrunLLMService.Settings(voice_profile=True),
            )

    async def test_voice_profile_off_by_default(self):
        service = UrunLLMService(api_key="urun_sk_x")
        assert service._settings.voice_profile is False


class TestStreaming:
    async def test_reasoning_maps_to_thought_frames_never_text(
        self, urun_server
    ):
        urun_server.queue(
            CompletionScript(
                reasoning=["Let me think ", "about the answer."],
                content=["Hel", "lo!"],
            )
        )
        service = UrunLLMService(
            api_key="urun_sk_x",
            base_url=await urun_server.completions_url(),
        )
        context = LLMContext(messages=[{"role": "user", "content": "Say hello."}])

        down, _ = await _run_llm(service, context)

        got = _filter(down)
        assert [type(f) for f in got] == [
            LLMFullResponseStartFrame,
            LLMThoughtStartFrame,
            LLMThoughtTextFrame,
            LLMThoughtTextFrame,
            LLMThoughtEndFrame,
            LLMTextFrame,
            LLMTextFrame,
            LLMFullResponseEndFrame,
        ]
        thought = "".join(f.text for f in got if isinstance(f, LLMThoughtTextFrame))
        text = "".join(f.text for f in got if isinstance(f, LLMTextFrame))
        assert thought == "Let me think about the answer."
        assert text == "Hello!"
        # The reasoning text must never surface as ordinary content.
        assert "think" not in text

    async def test_content_without_reasoning_streams_plain_text(self, urun_server):
        urun_server.queue(CompletionScript(content=["Hi ", "there."]))
        service = UrunLLMService(
            api_key="urun_sk_x",
            base_url=await urun_server.completions_url(),
        )
        context = LLMContext(messages=[{"role": "user", "content": "Greet me."}])

        down, _ = await _run_llm(service, context)

        got = _filter(down)
        assert [type(f) for f in got] == [
            LLMFullResponseStartFrame,
            LLMTextFrame,
            LLMTextFrame,
            LLMFullResponseEndFrame,
        ]
        text = "".join(f.text for f in got if isinstance(f, LLMTextFrame))
        assert text == "Hi there."

    async def test_reasoning_then_tool_call(self, urun_server):
        urun_server.queue(
            CompletionScript(
                reasoning=["I should check the weather."],
                tool_call=ToolCall(),
            )
        )
        service = UrunLLMService(
            api_key="urun_sk_x",
            base_url=await urun_server.completions_url(),
        )
        calls: list[dict[str, Any]] = []

        async def get_weather(params: FunctionCallParams):
            calls.append({"arguments": dict(params.arguments)})
            await params.result_callback("sunny")

        service.register_function("get_weather", get_weather)
        context = LLMContext(messages=[{"role": "user", "content": "Weather in Paris?"}])

        down, up = await _run_llm(service, context)

        # Reasoning is still separated from content; the thought block closes
        # when the tool call follows it.
        got = _filter(down)
        assert [type(f) for f in got] == [
            LLMFullResponseStartFrame,
            LLMThoughtStartFrame,
            LLMThoughtTextFrame,
            LLMThoughtEndFrame,
            FunctionCallsStartedFrame,
            LLMFullResponseEndFrame,
        ]
        thought = "".join(f.text for f in got if isinstance(f, LLMThoughtTextFrame))
        assert thought == "I should check the weather."

        # The tool call reaches Pipecat's function-call machinery with parsed
        # arguments (the wire format has them as a JSON string).
        assert calls == [{"arguments": {"city": "Paris"}}]

        function_frames = _filter(
            up, (FunctionCallInProgressFrame, FunctionCallResultFrame)
        )
        assert [type(f) for f in function_frames] == [
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
        ]

    async def test_request_shape_matches_urun_contract(self, urun_server):
        urun_server.queue(CompletionScript(content=["ok"]))
        service = UrunLLMService(
            api_key="urun_sk_x",
            base_url=await urun_server.completions_url(),
            settings=UrunLLMService.Settings(model=MODEL),
        )
        context = LLMContext(messages=[{"role": "user", "content": "hi"}])
        await _run_llm(service, context)

        assert len(REQUEST_BODIES) == 1
        body = REQUEST_BODIES[0]
        assert body["model"] == MODEL
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        assert body["stream"] is True

    async def test_bad_key_refusal_surfaces_error_frame(self, urun_server):
        # A refused key must surface as an ErrorFrame (upstream, like every
        # error), never as silence and never as a partial completion.
        urun_server.queue(Refusal(status=401))
        service = UrunLLMService(
            api_key="wrong-key",
            base_url=await urun_server.completions_url(),
        )
        context = LLMContext(messages=[{"role": "user", "content": "hi"}])

        down, up = await _run_llm(service, context)

        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert errors, "the 401 refusal must surface as an ErrorFrame, never silence"
        assert any("401" in (f.error or "") for f in errors)
        assert not any(isinstance(f, LLMTextFrame) for f in down)


def _turn_filter_state(service: UrunLLMService) -> bool:
    """Whether the incomplete-turn filter is live where the machinery reads it.

    Pipecat 1.11 keeps the flag as a service private; 1.17 moved turn
    completion onto an attached ``LLMTurnCompletionLLMExtension``, present
    exactly while the filter is enabled.
    """
    if hasattr(service, "_filter_incomplete_user_turns"):
        return service._filter_incomplete_user_turns
    return service.get_extension(LLMTurnCompletionLLMExtension) is not None


def _turn_completion_config(service: UrunLLMService) -> Any:
    """The live ``UserTurnCompletionConfig`` where the machinery reads it."""
    if hasattr(service, "_user_turn_completion_config"):
        return service._user_turn_completion_config
    extension = service.get_extension(LLMTurnCompletionLLMExtension)
    assert extension is not None, "the config update requires the extension attached"
    return extension.config


class TestRuntimeSettings:
    async def test_filter_incomplete_user_turns_update_applies_without_warning(self):
        # The inherited LLMService._update_settings applies this field at
        # runtime (turns the turn-completion machinery on, recomposes the
        # system instruction), so a runtime update must not claim it is
        # unsupported.
        service = UrunLLMService(api_key="urun_sk_x")
        with _capture_warnings() as warnings:
            changed = await service._update_settings(
                UrunLLMService.Settings(filter_incomplete_user_turns=True)
            )
        assert changed == {"filter_incomplete_user_turns": False}
        assert service._settings.filter_incomplete_user_turns is True
        assert _turn_filter_state(service) is True
        assert not [w for w in warnings if "not currently supported" in w]

    async def test_user_turn_completion_config_update_applies_without_warning(self):
        # The inherited LLMService._update_settings swaps the config (while
        # turn filtering is enabled), so a runtime update must not claim it
        # is unsupported.
        service = UrunLLMService(api_key="urun_sk_x")
        await service._update_settings(
            UrunLLMService.Settings(filter_incomplete_user_turns=True)
        )
        config = UserTurnCompletionConfig(incomplete_short_timeout=3.0)
        with _capture_warnings() as warnings:
            changed = await service._update_settings(
                UrunLLMService.Settings(user_turn_completion_config=config)
            )
        assert changed == {"user_turn_completion_config": None}
        assert _turn_completion_config(service) is config
        assert not [w for w in warnings if "not currently supported" in w]

    async def test_genuinely_unhandled_field_update_still_warns(self):
        # top_k is not runtime-applied by the base OpenAI service, so the
        # unhandled-setting warning must still fire for it.
        service = UrunLLMService(api_key="urun_sk_x")
        with _capture_warnings() as warnings:
            changed = await service._update_settings(UrunLLMService.Settings(top_k=5))
        assert changed == {"top_k": None}
        assert any("top_k" in w and "not currently supported" in w for w in warnings)

    async def test_voice_profile_update_rejected_and_store_unchanged(self):
        # A rejected voice_profile update must not poison the settings
        # store: it is validated before being applied, so the store keeps
        # voice_profile=False and a repeat of the same update raises again
        # (instead of comparing equal and being silently accepted).
        service = UrunLLMService(api_key="urun_sk_x")
        with pytest.raises(
            NotImplementedError, match="voice streaming profile is not available yet"
        ):
            await service._update_settings(UrunLLMService.Settings(voice_profile=True))
        assert service._settings.voice_profile is False
        with pytest.raises(
            NotImplementedError, match="voice streaming profile is not available yet"
        ):
            await service._update_settings(UrunLLMService.Settings(voice_profile=True))
        assert service._settings.voice_profile is False


class FakeRecordingStream:
    """Async chunk iterator that records ``close()`` calls.

    Mimics the shape the wrapper cares about: an async iterator of chunks
    with ``choices[0].delta`` plus a closeable underlying resource (the
    OpenAI SDK stream).
    """

    def __init__(self, chunks: list[Any]):
        self._chunks = list(chunks)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> Any:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)

    def close(self) -> None:
        self.closed = True


def _fake_chunk(reasoning: str | None = None) -> Any:
    """A minimal chunk whose delta carries ``reasoning_content``."""
    delta = SimpleNamespace(content=None, tool_calls=None)
    if reasoning is not None:
        delta.reasoning_content = reasoning
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class TestStreamClose:
    async def test_push_failure_during_close_still_closes_inner_stream(self):
        # The finally that pushes the closing LLMThoughtEndFrame (when the
        # stream ends inside a thought block) must not be able to skip the
        # inner-stream close: an exception from the push — precisely the
        # cancellation/teardown case the close exists for — would otherwise
        # leak the underlying OpenAI HTTP response.
        service = UrunLLMService(api_key="urun_sk_x")
        stream = FakeRecordingStream([_fake_chunk(reasoning="thinking...")])
        wrapper = service._handle_reasoning_content(stream)

        async def failing_push(
            frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
        ) -> None:
            if isinstance(frame, LLMThoughtEndFrame):
                raise RuntimeError("push failed during teardown")

        service.push_frame = failing_push

        with pytest.raises(RuntimeError, match="push failed during teardown"):
            async for _ in wrapper:
                pass

        assert stream.closed
