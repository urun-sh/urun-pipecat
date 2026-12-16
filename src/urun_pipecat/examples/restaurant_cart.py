# SPDX-License-Identifier: BSD-2-Clause
"""A fictional pickup menu. Each conversation owns one in-memory cart."""

PRICES = {"veggie_burgers": 8, "chicken_sandwiches": 10, "large_fries": 4, "lemonades": 3}
MENU = ", ".join(f"{item.replace('_', ' ')} ${price}" for item, price in PRICES.items())
INSTRUCTIONS = f"""Take a practice pickup order. The whole menu is {MENU}. No tax or fees.
If a change is unclear, ask the caller to repeat it. Call update_cart before acknowledging
each order or correction. For a substitution change both quantities. Use get_cart for a
readback. Quote the returned total exactly. Include the name, pickup time, items and
special requests, then ask if the order is correct. Don't invent missing details.
This is a demo: no real orders, payments or allergy guarantees."""


class Cart:
    def __init__(self):
        self.items = {}
        self.name = ""
        self.pickup = ""
        self.special_requests = ""

    def update(self, *, name=None, pickup=None, special_requests=None, **quantities):
        for item, count in quantities.items():
            if item not in PRICES:
                return {"error": "Item not on the menu. No changes made."}
            if count is not None and (type(count) is not int or count < 0):
                return {"error": "Use whole quantities of zero or more. No changes made."}

        for item, count in quantities.items():
            if count == 0:
                self.items.pop(item, None)
            elif count is not None:
                self.items[item] = count
        if name is not None:
            self.name = name
        if pickup is not None:
            self.pickup = pickup
        if special_requests is not None:
            self.special_requests = special_requests
        if not self.items:
            self.special_requests = ""
        return self.summary()

    def summary(self):
        return {
            "name": self.name,
            "pickup": self.pickup,
            "items": self.items.copy(),
            "special_requests": self.special_requests,
            "total_usd": sum(PRICES[item] * count for item, count in self.items.items()),
        }
