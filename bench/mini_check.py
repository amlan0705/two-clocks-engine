"""Rehearse the live technical check on a T4.

The judges run a fixed mini-trace once with the optimized adapter: four short
burst requests, and four steady streams followed by two long prompts. Their
exact trace is not public, so this script builds a stand-in from the public
inputs, runs it once per workload, checks every token against the oracle and
prints the timestamp records and engine counters to show the judges.

    python -m bench.mini_check                 # optimized, both workloads
    python -m bench.mini_check --variant ablation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench import common, driver, metrics, oracle  # noqa: E402
from submission import make_engine  # noqa: E402


def mini_traces(inputs: dict, burst_out: int = 8, steady_out: int = 16, long_out: int = 8) -> dict:
    """Four shortest burst requests; four steady streams plus the two longest other prompts."""
    burst = sorted(inputs["burst"], key=lambda r: (len(r["prompt_ids"]), r["request_id"]))[:4]
    burst = [dict(r, arrival_ms=0.0, output_tokens=min(burst_out, r["output_tokens"])) for r in burst]
    steady = [r for r in inputs["pressure"] if r.get("steady")][:4]
    others = sorted((r for r in inputs["pressure"] if not r.get("steady")),
                    key=lambda r: (-len(r["prompt_ids"]), r["request_id"]))[:2]
    pressure = [dict(r, arrival_ms=0.0, output_tokens=min(steady_out, r["output_tokens"])) for r in steady]
    pressure += [dict(r, arrival_ms=float(i * 20), output_tokens=min(long_out, r["output_tokens"]))
                 for i, r in enumerate(others)]
    return dict(burst=burst, pressure=pressure)


def run_one(model, ctx, device, reqs: list[dict], pressure: bool, variant: str) -> dict:
    ref = oracle.run_all(model, reqs, device)

    def factory():
        e = make_engine(ctx, variant)
        if hasattr(e, "counters"):
            e.counters.trace = True
        return e

    driver.warmup(factory)
    raw = driver.replay(factory, reqs, pressure=pressure, measure_memory=(device == "cuda"))
    steady = {r["request_id"]: bool(r.get("steady")) for r in reqs} if pressure else None
    m = metrics.trial_metrics(raw, steady)
    rows = []
    for r in reqs:
        rid = r["request_id"]
        c = raw["commit_ms"][rid]
        gaps = [b - a for a, b in zip(c, c[1:])]
        rows.append(dict(request=rid, steady=bool(r.get("steady")), prompt_tokens=len(r["prompt_ids"]),
                         exact=raw["token_ids"][rid] == ref[rid], scheduled_ms=raw["scheduled_arrival_ms"][rid],
                         first_commit_ms=c[0], ttft_ms=c[0] - raw["scheduled_arrival_ms"][rid],
                         worst_gap_ms=max(gaps, default=0.0), tokens=len(c)))
    c = getattr(raw["engine"], "counters", None)
    counters = {}
    if c is not None:
        counters = dict(steps=c.steps, decode_rounds=c.decode_rounds, decode_tokens=c.decode_tokens,
                        chunks_run=c.chunks_run, chunks_reused=c.chunks_reused)
        if c.step_log:
            t0 = c.step_log[0][0]
            counters["step_log"] = [dict(t_ms=(t - t0) * 1e3, decodes=d, chunks=k, reused=u, step_ms=s)
                                    for t, d, k, u, s in c.step_log]
    return dict(exact_fraction=metrics.exact_fraction(raw, ref), ttft_p95=m["ttft_p95"], makespan=m["makespan"],
                gap_p95=m.get("gap_p95"), trigger_ms=raw["trigger_ms"], peak_allocated_mib=raw["peak_allocated_mib"],
                requests=rows, counters=counters,
                raw={k: raw[k] for k in ("token_ids", "scheduled_arrival_ms", "commit_ms")})


def print_report(name: str, res: dict) -> None:
    print(f"\n== {name}: exact {res['exact_fraction']:.3f}  ttft_p95 {res['ttft_p95']:.1f} ms  "
          f"makespan {res['makespan']:.1f} ms" + (f"  gap_p95 {res['gap_p95']:.1f} ms" if res["gap_p95"] else "")
          + (f"  trigger at {res['trigger_ms']:.1f} ms" if res["trigger_ms"] else ""))
    print(f"{'request':>8} {'steady':>6} {'prompt':>6} {'exact':>5} {'sched_ms':>9} {'first_ms':>9} "
          f"{'ttft_ms':>8} {'worst_gap':>9} {'tokens':>6}")
    for r in res["requests"]:
        print(f"{r['request']:>8} {str(r['steady']):>6} {r['prompt_tokens']:>6} {str(r['exact']):>5} "
              f"{r['scheduled_ms']:>9.1f} {r['first_commit_ms']:>9.1f} {r['ttft_ms']:>8.1f} "
              f"{r['worst_gap_ms']:>9.1f} {r['tokens']:>6}")
    c = res["counters"]
    if c:
        print(f"counters: steps={c['steps']} decode_rounds={c['decode_rounds']} decode_tokens={c['decode_tokens']} "
              f"chunks_run={c['chunks_run']} chunks_reused={c['chunks_reused']}")
        log = c.get("step_log", [])
        if log:
            worst = max(log, key=lambda s: s["step_ms"])
            print(f"slowest step: {worst['step_ms']:.1f} ms with {worst['decodes']} decodes, "
                  f"{worst['chunks']} chunks, {worst['reused']} reused, at t={worst['t_ms']:.1f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="optimized")
    ap.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mini_check.json")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("A CUDA T4 is required for the live-check rehearsal.")
    model = common.load_target("cuda")
    ctx = driver.make_context(model, device="cuda")
    traces = mini_traces(common.public_inputs(args.inputs))
    out = dict(environment=common.environment(), variant=args.variant, workloads={})
    for wl, reqs in traces.items():
        res = run_one(model, ctx, "cuda", reqs, wl == "pressure", args.variant)
        print_report(f"{wl}/{args.variant}", res)
        out["workloads"][wl] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    ok = all(w["exact_fraction"] == 1.0 for w in out["workloads"].values())
    print(f"\n{'ALL EXACT' if ok else 'NOT EXACT'}; wrote {args.out}")


if __name__ == "__main__":
    main()
