"""Boundless Inference gateway support.

Boundless (https://inference.boundless.network) exposes many providers behind one
OpenAI-compatible endpoint. In CAI a Boundless model is selected with the
``boundless/`` prefix followed by the model id from the Boundless price list,
for example ``boundless/openai/gpt-6-luna`` or ``boundless/boundless/ergo-cyber``.

Routing: requests go straight to the gateway with httpx (no LiteLLM), using
``BOUNDLESS_API_BASE`` (default below) and ``BOUNDLESS_API_KEY`` (falls back to
``OPENAI_API_KEY``). The ``boundless/`` prefix is removed before the request.
For backwards compatibility, if the id without the prefix is not in the catalog
(e.g. ``boundless/ergo-cyber``) the model is sent unchanged.

Prices and context windows come from the Boundless price list of 2026-12-19
(USD per million tokens); edit ``BOUNDLESS_MODELS`` to add or remove models.
"""

from __future__ import annotations

import os
from typing import NamedTuple

BOUNDLESS_PREFIX = "boundless/"
DEFAULT_BOUNDLESS_API_BASE = "https://api.inference.boundless.network/v1"


class BoundlessModel(NamedTuple):
    id: str            # model id as Boundless expects it
    context: int       # context window, tokens
    input_usd_mtok: float
    output_usd_mtok: float
    note: str = ""


BOUNDLESS_MODELS: tuple[BoundlessModel, ...] = (
    BoundlessModel("amazon/ergo", 1048576, 0.765, 2.295, ""),
    BoundlessModel("boundless/ergo-cyber", 1048576, 0.765, 2.295, "Ergo Cyber"),
    BoundlessModel("anthropic/claude-haiku-5.5", 1000000, 0.10, 0.50, "Non-ZDR"),
    BoundlessModel("anthropic/claude-sonnet-5.5", 1000000, 2.00, 10.00, "Non-ZDR"),
    BoundlessModel("anthropic/claude-opus-5.5", 1000000, 4.00, 20.00, "Non-ZDR"),
    BoundlessModel("anthropic/claude-fable-5.2", 1000000, 8.00, 40.00, "Non-ZDR"),
    BoundlessModel("deepseek/deepseek-v4.1-flash-1214", 1048576, 0.098, 0.29, ""),
    BoundlessModel("deepseek/deepseek-v4.1-flash-1017", 1048576, 0.097, 0.39, ""),
    BoundlessModel("boundless/deepseek-v4.1-flash-1214-abliterated", 1048576, 0.16, 0.48, "Abliterated"),
    BoundlessModel("boundless/deepseek-v4.1-flash-1017-abliterated", 1048576, 0.168, 0.672, "Abliterated"),
    BoundlessModel("moonshotai/kimi-k3.1-pro", 1048576, 0.788, 3.94, ""),
    BoundlessModel("boundless/kimi-k3.1-pro-abliterated", 1048576, 2.19, 8.76, "Abliterated"),
    BoundlessModel("openai/gpt-6-luna", 1050000, 0.10, 0.50, ""),
    BoundlessModel("openai/gpt-6.1-terra", 1050000, 1.00, 5.00, ""),
    BoundlessModel("openai/gpt-6.2-sol", 1050000, 2.00, 10.00, "Non-ZDR; reasoning_effort 'none' not allowed"),
    BoundlessModel("openai/gpt-6.2-astra", 1050000, 8.00, 40.00, "Non-ZDR; reasoning_effort 'none' not allowed"),
    BoundlessModel("boundless/qwen4-35b-a3b-uncensored", 1048576, 0.043, 0.26, "Uncensored"),
    BoundlessModel("qwen/qwen4-35b-a3b", 1048576, 0.048, 0.288, ""),
    BoundlessModel("thinkingmachines/inkling-2-mini", 1048576, 0.034, 0.135, ""),
    BoundlessModel("harness-hub/inkling-2-mini-pi-adapted", 1048576, 0.034, 0.135, "pi-adapted"),
    BoundlessModel("boundless/inkling-2-mini-abliterated", 1048576, 0.13, 0.33, "Abliterated"),
    BoundlessModel("xiaomi/mimo-v2.6-flash", 1048576, 0.112, 0.224, ""),
    BoundlessModel("boundless/glm-5.3-flash-abliterated", 1048576, 0.116, 0.385, "Abliterated"),
    BoundlessModel("z-ai/glm-5.3-flash", 1048576, 0.065, 0.217, ""),
    BoundlessModel("z-ai/glm-5.3", 1048576, 0.393, 1.236, ""),
)

_BY_ID = {m.id: m for m in BOUNDLESS_MODELS}


def is_boundless_model(model: object) -> bool:
    """True for CAI model names that start with ``boundless/``."""
    return isinstance(model, str) and model.strip().lower().startswith(BOUNDLESS_PREFIX)


def boundless_upstream_id(model: str) -> str:
    """Model id to send to the gateway.

    ``boundless/openai/gpt-6-luna`` -> ``openai/gpt-6-luna``;
    ``boundless/ergo-cyber`` (not in the catalog without the prefix) -> unchanged.
    """
    m = model.strip()
    if not is_boundless_model(m):
        return m
    stripped = m[len(BOUNDLESS_PREFIX):]
    if stripped in _BY_ID or m not in _BY_ID and "/" in stripped:
        return stripped
    return m


def boundless_model_info(model: str) -> BoundlessModel | None:
    """Catalog entry for a CAI model name (with or without the prefix)."""
    if not isinstance(model, str):
        return None
    return _BY_ID.get(boundless_upstream_id(model)) or _BY_ID.get(model.strip())


def boundless_pricing_per_token(model: str) -> tuple[float, float] | None:
    """(input, output) cost in USD per token, or None if unknown."""
    info = boundless_model_info(model)
    if not info:
        return None
    return info.input_usd_mtok / 1_000_000, info.output_usd_mtok / 1_000_000


def boundless_api_base() -> str:
    return (os.getenv("BOUNDLESS_API_BASE") or DEFAULT_BOUNDLESS_API_BASE).strip().rstrip("/")


def boundless_api_key() -> str:
    return (os.getenv("BOUNDLESS_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()


def boundless_catalog_entries() -> list[dict[str, str]]:
    """Entries for the /model list: CAI name and a short description."""
    out = []
    for m in BOUNDLESS_MODELS:
        ctx = f"{m.context // 1000}K ctx" if m.context < 1_000_000 else f"{m.context / 1_000_000:.2g}M ctx"
        desc = f"Boundless - {m.id} ({ctx}, ${m.input_usd_mtok:g}/${m.output_usd_mtok:g} per MTok)"
        if m.note:
            desc += f" [{m.note}]"
        out.append({"name": BOUNDLESS_PREFIX + m.id, "description": desc})
    return out
