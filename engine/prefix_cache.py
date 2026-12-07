"""Per-replay prefix cache keyed on exact token prefixes.

Exactness rule: only reuse KV produced by exactly the forward the oracle would
run for the new request. Prefill always runs in 128-token chunks starting at
position 0, so the KV for positions [s, e) depends only on tokens [0, e) and
the chunk boundaries. Two entry kinds are stored:

  full chunk  key = tokens[0:e], e a multiple of 128; holds that chunk's K/V
              slice per layer and the greedy token after position e-1.
  tail chunk  key = the whole prompt when its length is not a multiple of 128;
              holds the final partial chunk's K/V and the first output token.
              Only an identical prompt can reuse it.

The greedy token stored with a chunk comes from the same M=128 forward whose
last row the oracle would read for a prompt that ends there, so a whole-prompt
hit can commit its first token without running the model.

The cache lives inside one engine instance, so nothing crosses replays.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ChunkEntry:
    keys: list[torch.Tensor]    # per layer, [1, kv_heads, n, head_dim]
    values: list[torch.Tensor]
    next_token: torch.Tensor    # device tensor, shape []


class PrefixCache:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._full: dict[tuple, ChunkEntry] = {}
        self._tail: dict[tuple, ChunkEntry] = {}
        self.hits = 0          # chunks reused
        self.stores = 0

    def lookup(self, prompt: list[int], start: int, end: int, chunk: int) -> ChunkEntry | None:
        if not self.enabled:
            return None
        if end - start == chunk:
            return self._full.get(tuple(prompt[:end]))
        if end == len(prompt):
            return self._tail.get(tuple(prompt))
        return None

    def store(self, prompt: list[int], start: int, end: int, chunk: int, cache, next_token: torch.Tensor) -> None:
        if not self.enabled:
            return
        full = end - start == chunk
        key = tuple(prompt[:end]) if full else tuple(prompt)
        table = self._full if full else self._tail
        if key in table:
            return
        keys = [layer.keys[:, :, start:end].clone() for layer in cache.layers]
        values = [layer.values[:, :, start:end].clone() for layer in cache.layers]
        table[key] = ChunkEntry(keys, values, next_token.clone())
        self.stores += 1

    @staticmethod
    def apply(entry: ChunkEntry, cache) -> None:
        """Append the chunk to `cache` with the same torch.cat the model's own update uses."""
        for li, (k, v) in enumerate(zip(entry.keys, entry.values)):
            cache.update(k, v, li)
