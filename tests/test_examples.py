#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Smoke tests for the foundational example: import and construct offline."""

from pipecat.processors.aggregators.llm_context import LLMContext

from urun_pipecat.examples import foundational
from urun_pipecat.examples.config import ExampleConfig


def test_import_and_construct_offline(monkeypatch):
    monkeypatch.setenv("URUN_API_KEY", "urun_sk_dummy")
    config = ExampleConfig.from_env()
    transport, worker, context = foundational.build_pipeline(
        config, "https://example.daily.co/room", None
    )
    assert type(transport).__name__ == "DailyTransport"
    assert type(worker).__name__ == "PipelineWorker"
    assert context is not None


def test_weather_tool_schema_declares_city():
    """Pipecat derives the tool schema from the signature, not the docstring."""
    context = LLMContext(tools=[foundational.get_weather])
    schema = context.tools.standard_tools[0]
    assert schema.name == "get_weather"
    assert "city" in schema.properties
    assert "city" in schema.required
