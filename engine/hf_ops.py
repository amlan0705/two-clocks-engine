"""Thin wrappers around the Hugging Face Qwen2 forward.

Every forward here is the reference forward: one request, a DynamicCache, and
the model's own `__call__`. The oracle is described as running each request
alone with 128-token prefill chunks and one-token decode steps, so these calls
define the numerics every other path in this repo must reproduce bit for bit.
"""
from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache

PREFILL_CHUNK = 128


def new_cache(model) -> DynamicCache:
    return DynamicCache(config=model.config)


def greedy(logits_row: torch.Tensor) -> torch.Tensor:
    """Argmax over one row of next-token logits; ties go to the lowest id.

    torch.argmax returns the first maximal index, which is the lowest id. The
    logits are used in the dtype the model produced (FP16 on the T4): no
    sorting, no top-k and no EOS masking.
    """
    return torch.argmax(logits_row, dim=-1)


def to_device_async(t: torch.Tensor, device) -> torch.Tensor:
    """Host-to-device copy that does not stall the CPU on queued GPU work.

    A copy from ordinary (pageable) host memory synchronizes the stream first,
    so the CPU would wait for every queued forward before it could launch the
    next one. Staging through pinned memory keeps the copy asynchronous; the
    caching host allocator keeps the buffer alive until the copy completes.
    """
    if torch.device(device).type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


@torch.no_grad()
def forward_tokens(model, token_ids: list[int], cache: DynamicCache, device) -> torch.Tensor:
    """Run the reference forward on `token_ids` and return the greedy next token (device tensor, shape [])."""
    ids = to_device_async(torch.tensor([token_ids], dtype=torch.long), device)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return greedy(out.logits[0, -1])


@torch.no_grad()
def forward_token_tensor(model, token: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
    """Reference one-token decode where the input token is already on the device (shape [])."""
    out = model(input_ids=token.view(1, 1), past_key_values=cache, use_cache=True)
    return greedy(out.logits[0, -1])


def prefill_chunks(length: int, chunk: int = PREFILL_CHUNK) -> list[tuple[int, int]]:
    """Oracle chunk boundaries: [0,128), [128,256), ... with a shorter last chunk."""
    return [(s, min(s + chunk, length)) for s in range(0, length, chunk)]
