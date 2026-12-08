"""Engines behind submission.make_engine.

Variants
  baseline   the spec's target-only reference engine (practice only)
  optimized  decode-first scheduler + prefix cache + fast exact decode runner
  ablation   identical to optimized except decode uses the reference eager
             forward (the claimed mechanism switched off)

Set TCE_DECODE=batched to make `optimized` decode all decoding requests in one
shared forward (experimental; see bench/exactness.py before using it).
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import torch

from . import hf_ops
from .fast_decode import get_runner
from .prefix_cache import PrefixCache

Emit = Callable[[str, int], None]

PF, DEC, DONE = "prefill", "decode", "done"


@dataclass
class Req:
    rid: str
    prompt: list[int]
    budget: int
    arrival_ms: float
    order: int
    cache: object = None
    done_pf: int = 0
    emitted: int = 0
    last_tok: torch.Tensor | None = None   # device tensor, shape []
    state: str = PF


@dataclass
class Counters:
    steps: int = 0
    decode_rounds: int = 0
    decode_tokens: int = 0
    chunks_run: int = 0
    chunks_reused: int = 0
    step_log: list = field(default_factory=list)   # (t_ms, n_decode, chunks_run, chunks_reused, step_ms)
    trace: bool = False


class _Emitter:
    """Copies device tokens to the host and calls emit.

    On CUDA, each token is copied asynchronously into pinned memory and an event
    is recorded right after its forward is queued. flush() then emits in launch
    order as each token becomes host-ready, so the CPU can queue the next
    request's work while the GPU is still finishing the previous one.
    """

    def __init__(self, device: str, n: int = 16):
        self.cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.host = torch.zeros(n, dtype=torch.long, pin_memory=self.cuda)
        self.items: list = []

    def push(self, r, tok: torch.Tensor) -> None:
        i = len(self.items)
        if self.cuda:
            self.host[i:i + 1].copy_(tok.reshape(1), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            self.items.append((r, ev))
        else:
            self.items.append((r, tok))

    def flush(self, emit: Emit) -> None:
        for i, (r, x) in enumerate(self.items):
            if self.cuda:
                x.synchronize()
                emit(r.rid, int(self.host[i]))
            else:
                emit(r.rid, int(x.item()))
        self.items = []


class _Base:
    def __init__(self, context, chunk: int = hf_ops.PREFILL_CHUNK):
        self.model = context.target
        self.device = context.device
        self.max_active = int(context.max_active)
        self.chunk = chunk
        self.queue: deque[Req] = deque()
        self.active: list[Req] = []
        self.n_seen = 0
        self.counters = Counters()
        self.emitter = _Emitter(self.device)

    # -- shared helpers --
    def _accept(self, arrivals) -> None:
        for a in arrivals:
            r = Req(rid=str(a["request_id"]), prompt=list(a["prompt_ids"]), budget=int(a["output_tokens"]),
                    arrival_ms=float(a["arrival_ms"]), order=self.n_seen)
            self.n_seen += 1
            self.queue.append(r)

    def _admit(self) -> None:
        while self.queue and len(self.active) < self.max_active:
            r = self.queue.popleft()
            r.cache = hf_ops.new_cache(self.model)
            self.active.append(r)

    def _commit(self, r: Req, tok: torch.Tensor) -> None:
        """Bookkeeping after `tok` (device) became r's next committed token."""
        r.emitted += 1
        r.last_tok = tok
        if r.emitted >= r.budget:
            r.state = DONE
            r.cache = None
            r.last_tok = None

    def _retire(self) -> None:
        self.active = [r for r in self.active if r.state != DONE]

    def has_work(self) -> bool:
        return bool(self.queue or self.active)


class BaselineEngine(_Base):
    """Spec reference: FIFO admission up to 8; each step decodes one token for every
    decoding request in admission order (one request per forward), then runs one
    128-token chunk for the oldest request still in prefill."""

    @torch.no_grad()
    def step(self, arrivals, emit: Emit) -> None:
        self._accept(arrivals)
        self._admit()
        for r in [r for r in self.active if r.state == DEC]:
            tok = hf_ops.forward_token_tensor(self.model, r.last_tok, r.cache)
            emit(r.rid, int(tok.item()))
            self._commit(r, tok)
        pre = [r for r in self.active if r.state == PF]
        if pre:
            r = pre[0]
            s, e = r.done_pf, min(r.done_pf + self.chunk, len(r.prompt))
            tok = hf_ops.forward_tokens(self.model, r.prompt[s:e], r.cache, self.device)
            r.done_pf = e
            if e == len(r.prompt):
                r.state = DEC
                emit(r.rid, int(tok.item()))
                self._commit(r, tok)
        self._retire()


class ScheduledEngine(_Base):
    """Decode-first scheduler with stall-bounded prefill and a per-replay prefix cache.

    One step:
      1. accept arrivals, admit FIFO while fewer than max_active are active;
      2. decode one token for every decoding request (backend-specific);
      3. prefill: if nothing was decoding, run chunks for the oldest prefilling
         request until its prompt is done; otherwise run one chunk, so every
         stream's gap is bounded by one decode round plus one chunk. Chunks found
         in the prefix cache are appended without running the model and do not
         count against the budget.
    """

    def __init__(self, context, decode: str, prefix_cache: bool = True):
        super().__init__(context)
        self.decode_mode = decode      # "fast", "batched", "eager"
        self.prefix = PrefixCache(enabled=prefix_cache)

    # -- decode backends --
    def _decode(self, decs: list[Req]) -> list[torch.Tensor]:
        """Queue one decode per request; push each token to the emitter as soon as it is queued."""
        out = []
        if self.decode_mode == "batched":
            runner = get_runner(self.model, len(decs))
            toks = runner.step([r.last_tok for r in decs], [r.cache for r in decs])
            for i, r in enumerate(decs):
                out.append(toks[i].clone())
                self.emitter.push(r, out[-1])
            return out
        runner = get_runner(self.model, 1) if self.decode_mode == "fast" else None
        for r in decs:
            if runner is None:
                t = hf_ops.forward_token_tensor(self.model, r.last_tok, r.cache)
            else:
                t = runner.step([r.last_tok], [r.cache])[0].clone()
            out.append(t)
            self.emitter.push(r, t)
        return out

    def _prefill_one_chunk(self, r: Req) -> tuple[bool, torch.Tensor | None]:
        """Advance r by one chunk. Returns (ran_model, first_token_if_prompt_done)."""
        s = r.done_pf
        e = min(s + self.chunk, len(r.prompt))
        hit = self.prefix.lookup(r.prompt, s, e, self.chunk)
        if hit is not None:
            PrefixCache.apply(hit, r.cache)
            tok = hit.next_token
            ran = False
            self.counters.chunks_reused += 1
            self.prefix.hits += 1
        else:
            tok = hf_ops.forward_tokens(self.model, r.prompt[s:e], r.cache, self.device)
            self.prefix.store(r.prompt, s, e, self.chunk, r.cache, tok)
            ran = True
            self.counters.chunks_run += 1
        r.done_pf = e
        if e == len(r.prompt):
            r.state = DEC
            return ran, tok
        return ran, None

    @torch.no_grad()
    def step(self, arrivals, emit: Emit) -> None:
        t0 = time.perf_counter()
        c = self.counters
        c.steps += 1
        self._accept(arrivals)
        self._admit()

        # Queue this step's decodes, then its prefill chunk, and only then wait
        # for results. The CPU launches the chunk while the GPU is still
        # running the decodes, so the GPU does not sit idle between them.
        # Decode tokens are still emitted the moment each one is host-ready,
        # in launch order, before the chunk's first token.
        decs = [r for r in self.active if r.state == DEC]
        toks = self._decode(decs) if decs else []
        run_before = c.chunks_run
        reused_before = c.chunks_reused

        budget = 1 if decs else None   # model-run chunks allowed this step (None = until one prompt completes)
        ran_chunks = 0
        firsts = []
        for r in [r for r in self.active if r.state == PF]:
            finished = False
            while r.state == PF:
                if budget is not None and ran_chunks >= budget:
                    break
                ran, first = self._prefill_one_chunk(r)
                ran_chunks += int(ran)
                if first is not None:
                    self.emitter.push(r, first)
                    firsts.append((r, first))
                    finished = True
            if budget is not None and ran_chunks >= budget:
                break
            if budget is None and finished:
                break

        self.emitter.flush(emit)
        for r, t in zip(decs, toks):
            self._commit(r, t)
        for r, t in firsts:
            self._commit(r, t)
        if decs:
            c.decode_rounds += 1
            c.decode_tokens += len(decs)
        self._retire()
        if c.trace:
            c.step_log.append((t0, len(decs), c.chunks_run - run_before, c.chunks_reused - reused_before,
                               (time.perf_counter() - t0) * 1e3))


def build(context, variant: str):
    if variant == "baseline":
        return BaselineEngine(context)
    if variant == "optimized":
        mode = os.environ.get("TCE_DECODE", "fast")
        if mode not in ("fast", "batched"):
            raise ValueError(f"TCE_DECODE must be fast or batched, got {mode!r}")
        return ScheduledEngine(context, decode=mode, prefix_cache=True)
    if variant == "ablation":
        return ScheduledEngine(context, decode="eager", prefix_cache=True)
    if variant == "nocache":   # report-only comparison: optimized without the prefix cache
        return ScheduledEngine(context, decode=os.environ.get("TCE_DECODE", "fast"), prefix_cache=False)
    raise ValueError(f"unknown variant {variant!r}")
