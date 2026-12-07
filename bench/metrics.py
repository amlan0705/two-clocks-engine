"""Metrics exactly as the scoring rules define them."""
from __future__ import annotations

import math
import statistics


def p95(values):
    xs = sorted(values)
    return xs[math.ceil(0.95 * len(xs)) - 1]


def trial_metrics(trial: dict, steady: dict | None = None) -> dict:
    sched = trial["scheduled_arrival_ms"]
    commits = trial["commit_ms"]
    ttft = {rid: commits[rid][0] - sched[rid] for rid in sched}
    out = dict(
        ttft_p95=p95(list(ttft.values())),
        makespan=max(c for cs in commits.values() for c in cs) - min(sched.values()),
        ttft=ttft,
    )
    if steady:
        worst = {rid: max((b - a for a, b in zip(commits[rid], commits[rid][1:])), default=0.0)
                 for rid, s in steady.items() if s}
        out["worst_gap"] = worst
        out["gap_p95"] = p95(list(worst.values()))
    return out


def summarize(trials: list[dict], steady: dict | None = None) -> dict:
    ms = [trial_metrics(t, steady) for t in trials]
    keys = ["ttft_p95", "makespan"] + (["gap_p95"] if steady else [])
    return {k: statistics.median(m[k] for m in ms) for k in keys} | {"per_trial": [{k: m[k] for k in keys} for m in ms]}


def exact_fraction(trial: dict, reference: dict[str, list[int]]) -> float:
    ok = sum(1 for rid, toks in reference.items() if trial["token_ids"].get(rid) == toks)
    return ok / len(reference)


def latency_points(base: float, opt: float) -> float:
    return 20.0 * min(1.0, base / (2.0 * max(0.001, opt)))


def score_trace(family: str, base: dict, opt: dict, exact_all: bool) -> dict:
    """Estimated latency points for one trace (0..20), with the guard checks."""
    guards = {"exact": exact_all, "makespan": opt["makespan"] <= 1.25 * base["makespan"]}
    if family == "pressure":
        guards["ttft"] = opt["ttft_p95"] <= 1.25 * base["ttft_p95"]
        metric = "gap_p95"
    else:
        metric = "ttft_p95"
    pts = latency_points(base[metric], opt[metric]) if all(guards.values()) else 0.0
    return dict(metric=metric, baseline=base[metric], optimized=opt[metric], speedup=base[metric] / max(opt[metric], 1e-3),
                guards=guards, points=pts)
