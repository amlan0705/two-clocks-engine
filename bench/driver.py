"""Practice replay driver, written to the participant brief.

- Warm up on a fresh engine with two requests at time 0 (32 x token 17 and
  160 x token 21, 3 output tokens each).
- Build a fresh engine, reset peak CUDA memory, start a host monotonic clock.
- Before each step pass all due arrivals in scheduled order (ties in fixture
  order). Timestamp every commit inside the emit callback.
- Pressure: non-steady requests are held back until any steady stream commits
  its 4th token; their scheduled times become trigger + fixture offset.
- If no admitted or queued work remains, wait until the next release.
- Stop after the step that completes every request's budget.

The driver also enforces the contract: integer tokens, known request ids, no
token past the budget, at most 8 commits per request per step.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import torch

WARMUP = [
    dict(request_id="warm-a", arrival_ms=0.0, prompt_ids=[17] * 32, output_tokens=3),
    dict(request_id="warm-b", arrival_ms=0.0, prompt_ids=[21] * 160, output_tokens=3),
]
MAX_COMMITS_PER_STEP = 8


class ContractError(RuntimeError):
    pass


def make_context(model, device="cuda", eos_id=None, max_active=8):
    if eos_id is None:
        eos_id = model.config.eos_token_id
        if isinstance(eos_id, (list, tuple)):
            eos_id = eos_id[0]
    return SimpleNamespace(target=model, device=device, eos_id=int(eos_id), max_active=max_active)


def replay(factory, requests: list[dict], *, pressure: bool = False, deadline_s: float = 90.0,
           measure_memory: bool = True, engine_hook=None) -> dict:
    """Run one timed replay. `requests` are fixture records (request_id, arrival_ms,
    prompt_ids, output_tokens and, for Pressure, steady). Returns raw records."""
    cuda = torch.cuda.is_available()
    engine = factory()
    if engine_hook:
        engine_hook(engine)
    fixture = []
    for i, r in enumerate(requests):
        fixture.append(dict(idx=i, rid=r["request_id"], offset=float(r["arrival_ms"]), prompt=list(r["prompt_ids"]),
                            budget=int(r["output_tokens"]), steady=bool(r.get("steady", False))))
    by_id = {f["rid"]: f for f in fixture}
    if pressure:
        released = [f for f in fixture if f["steady"]]
        held = [f for f in fixture if not f["steady"]]
    else:
        released, held = list(fixture), []
    for f in released:
        f["sched"] = f["offset"]
    pending = sorted(released, key=lambda f: (f["sched"], f["idx"]))
    tokens = {f["rid"]: [] for f in fixture}
    commits = {f["rid"]: [] for f in fixture}
    step_commits: dict[str, int] = {}
    state = dict(trigger=None, delivered=0, finished=0)

    if cuda and measure_memory:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()

    def now_ms():
        return (time.monotonic() - t0) * 1e3

    def emit(rid, tok):
        t = now_ms()
        if not isinstance(rid, str) or rid not in by_id:
            raise ContractError(f"emit for unknown request {rid!r}")
        if type(tok) is not int:
            raise ContractError(f"token for {rid} is {type(tok).__name__}, not int")
        f = by_id[rid]
        if "sched" not in f or f.get("delivered") is not True:
            raise ContractError(f"emit for undelivered request {rid}")
        if len(tokens[rid]) >= f["budget"]:
            raise ContractError(f"{rid} emitted past its budget of {f['budget']}")
        step_commits[rid] = step_commits.get(rid, 0) + 1
        if step_commits[rid] > MAX_COMMITS_PER_STEP:
            raise ContractError(f"{rid} committed more than {MAX_COMMITS_PER_STEP} tokens in one step")
        tokens[rid].append(tok)
        commits[rid].append(t)
        if len(tokens[rid]) == f["budget"]:
            state["finished"] += 1
        if pressure and state["trigger"] is None and f["steady"] and len(tokens[rid]) == 4:
            state["trigger"] = t
            for h in held:
                h["sched"] = t + h["offset"]
            pending.extend(held)
            pending.sort(key=lambda g: (g["sched"], g["idx"]))

    total = len(fixture)
    while state["finished"] < total:
        now = now_ms()
        if now > deadline_s * 1e3:
            raise TimeoutError(f"replay exceeded {deadline_s} s")
        due = []
        while pending and pending[0]["sched"] <= now:
            due.append(pending.pop(0))
        if not due and state["delivered"] == state["finished"]:
            if not pending:
                raise ContractError("no pending arrivals and no unfinished work, but requests are incomplete")
            time.sleep(max(0.0, (pending[0]["sched"] - now) / 1e3))
            continue
        arrivals = []
        for f in due:
            f["delivered"] = True
            state["delivered"] += 1
            arrivals.append(dict(request_id=f["rid"], arrival_ms=f["sched"], prompt_ids=list(f["prompt"]),
                                 output_tokens=f["budget"]))
        step_commits.clear()
        engine.step(arrivals, emit)

    peak = None
    if cuda and measure_memory:
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**20
    return dict(
        peak_allocated_mib=peak,
        token_ids=tokens,
        scheduled_arrival_ms={f["rid"]: f["sched"] for f in fixture},
        commit_ms=commits,
        trigger_ms=state["trigger"],
        steady={f["rid"]: f["steady"] for f in fixture},
        engine=engine,
    )


def warmup(factory) -> None:
    replay(factory, WARMUP, measure_memory=False)
