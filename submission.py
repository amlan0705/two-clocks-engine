"""Judge adapter: make_engine(context, variant) -> engine with step(arrivals, emit)."""
from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.engine import build  # noqa: E402

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: "Qwen2ForCausalLM"
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Return a fresh engine: empty queue, empty KV, empty prefix cache.

    "optimized": decode-first scheduler, prefix cache, fast exact decode runner.
    "ablation":  the same engine with the reference eager decode forward.
    "baseline" (practice only): the spec's target-only reference engine.
    EOS is ordinary: every request emits exactly output_tokens tokens.
    """
    return build(context, variant)
