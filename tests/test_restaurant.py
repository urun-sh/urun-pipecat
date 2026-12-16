# SPDX-License-Identifier: BSD-2-Clause
from types import SimpleNamespace
from unittest.mock import AsyncMock

from urun_pipecat.examples.restaurant import restaurant_tools


async def call(tool, **changes):
    callback = AsyncMock()
    await tool(SimpleNamespace(result_callback=callback), **changes)
    callback.assert_awaited_once()
    return callback.await_args.args[0]


async def test_pickup_order():
    update, read = restaurant_tools()
    first = await call(
        update, name="Sam", pickup="7:30", veggie_burgers=2, large_fries=1, lemonades=2
    )
    assert first["total_usd"] == 26
    swap = dict(veggie_burgers=1, chicken_sandwiches=1, special_requests="No onions")
    assert (await call(update, **swap))["total_usd"] == 28
    assert (await call(update, **swap))["total_usd"] == 28
    await call(update, pickup="8:00", lemonades=1)
    assert await call(read) == {
        "items": {"veggie_burgers": 1, "chicken_sandwiches": 1, "large_fries": 1, "lemonades": 1},
        "name": "Sam",
        "pickup": "8:00",
        "special_requests": "No onions",
        "total_usd": 25,
    }
    assert (await call(restaurant_tools()[1]))["items"] == {}


async def test_reject_whole_invalid_edit_and_allow_removal():
    update, read = restaurant_tools()
    saved = await call(update, lemonades=3, special_requests="No ice")
    assert "error" in await call(update, lemonades=0, large_fries=-1, name="Other")
    assert await call(read) == saved
    empty = await call(update, lemonades=0)
    assert empty["items"] == {} and empty["total_usd"] == 0 and not empty["special_requests"]
