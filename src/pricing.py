"""Rough per-run cost from token counts.

USD per million tokens, first-party API list prices as of Dec 2026. Prices
change: check https://platform.claude.com/docs/en/about-claude/pricing and
override with CD_PRICE_IN / CD_PRICE_OUT (USD per million) if they differ.
"""

from __future__ import annotations

import os

PRICES = {  # model id prefix -> (input, output) USD per 1M tokens
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if "CD_PRICE_IN" in os.environ and "CD_PRICE_OUT" in os.environ:
        p_in, p_out = float(os.environ["CD_PRICE_IN"]), float(os.environ["CD_PRICE_OUT"])
    else:
        match = next((v for k, v in PRICES.items() if model.startswith(k)), None)
        if match is None:
            return None
        p_in, p_out = match
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
