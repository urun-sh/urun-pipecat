# SPDX-License-Identifier: BSD-2-Clause
"""Run with python -m urun_pipecat.examples.restaurant."""

from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime.events import SessionProperties

from urun_pipecat import UrunRealtimeVoiceService
from urun_pipecat.examples.restaurant_cart import INSTRUCTIONS, Cart


def restaurant_tools():
    cart = Cart()

    async def update_cart(
        params: FunctionCallParams,
        veggie_burgers: int | None = None,
        chicken_sandwiches: int | None = None,
        large_fries: int | None = None,
        lemonades: int | None = None,
        name: str | None = None,
        pickup: str | None = None,
        special_requests: str | None = None,
    ):
        """Set absolute quantities, not increments. Omit unchanged fields. Zero removes an item.

        Args:
            name: Customer's pickup name.
            pickup: Pickup time as spoken.
            special_requests: All current requests, or an empty string to clear them.
        """
        result = cart.update(
            veggie_burgers=veggie_burgers,
            chicken_sandwiches=chicken_sandwiches,
            large_fries=large_fries,
            lemonades=lemonades,
            name=name,
            pickup=pickup,
            special_requests=special_requests,
        )
        await params.result_callback(result)

    async def get_cart(params: FunctionCallParams):
        """Read the current pickup order and total in dollars without changing anything."""
        await params.result_callback(cart.summary())

    return [update_cart, get_cart]


def restaurant_pipeline(transport, settings, **voice_options) -> Pipeline:
    tools = restaurant_tools()
    properties = settings.session_properties if settings else SessionProperties()
    properties.tools = ToolsSchema(standard_tools=tools)
    voice = UrunRealtimeVoiceService(
        settings=UrunRealtimeVoiceService.Settings(
            system_instruction=INSTRUCTIONS, session_properties=properties
        ),
        **voice_options,
    )
    for tool in tools:
        voice.register_direct_function(tool)
    user, assistant = LLMContextAggregatorPair(LLMContext())
    return Pipeline([transport.input(), user, voice, transport.output(), assistant])


if __name__ == "__main__":
    from urun_pipecat.examples.voice_agent_mic.pipecat_mic import main

    main(pipeline_factory=restaurant_pipeline, session_seconds=180)
