"""Reproduce results/practice.json: baseline, optimized and ablation on the
public Burst and Pressure traces, three fresh timed replays each, on one T4.

    python -m bench.run_practice --out results/practice.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench import common, driver, metrics, oracle  # noqa: E402
from submission import make_engine  # noqa: E402

RAW_KEYS = ("peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms")


def counters_of(engine) -> dict:
    c = getattr(engine, "counters", None)
    if c is None:
        return {}
    out = dict(steps=c.steps, decode_rounds=c.decode_rounds, decode_tokens=c.decode_tokens,
               chunks_run=c.chunks_run, chunks_reused=c.chunks_reused)
    if c.trace:
        t0 = c.step_log[0][0] if c.step_log else 0.0
        out["step_log"] = [dict(t_ms=(t - t0) * 1e3, decodes=d, chunks=k, reused=u, step_ms=s)
                           for t, d, k, u, s in c.step_log]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    ap.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["baseline", "optimized", "ablation"])
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--trace", action="store_true", help="record per-step counters in the summary file")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("A CUDA T4 is required for timed practice runs.")
    inputs = common.public_inputs(args.inputs)
    model = common.load_target("cuda")
    ctx = driver.make_context(model, device="cuda")

    result = dict(environment=common.environment(), workloads={})
    summary = dict(environment=result["environment"], workloads={})
    for wl in args.workloads:
        reqs = inputs[wl]
        pressure = wl == "pressure"
        steady = {r["request_id"]: bool(r.get("steady", False)) for r in reqs} if pressure else None
        t = time.time()
        ref = oracle.run_all(model, reqs, "cuda")
        print(f"[{wl}] oracle replica done in {time.time() - t:.1f}s", flush=True)
        result["workloads"][wl] = {}
        summary["workloads"][wl] = {}
        for variant in args.variants:
            def factory(v=variant):
                e = make_engine(ctx, v)
                if args.trace and hasattr(e, "counters"):
                    e.counters.trace = True
                return e
            driver.warmup(factory)
            trials, extra = [], []
            for i in range(args.trials):
                common.sync()
                raw = driver.replay(factory, reqs, pressure=pressure)
                trials.append({k: raw[k] for k in RAW_KEYS})
                extra.append(dict(exact_fraction=metrics.exact_fraction(raw, ref), trigger_ms=raw["trigger_ms"],
                                  counters=counters_of(raw["engine"])))
                m = metrics.trial_metrics(raw, steady)
                msg = f"[{wl}/{variant}] trial {i + 1}: exact={extra[-1]['exact_fraction']:.3f} " \
                      f"ttft_p95={m['ttft_p95']:.1f}ms makespan={m['makespan']:.1f}ms"
                if steady:
                    msg += f" gap_p95={m['gap_p95']:.1f}ms"
                print(msg + f" peak={raw['peak_allocated_mib']:.0f}MiB", flush=True)
            result["workloads"][wl][variant] = dict(trials=trials)
            summary["workloads"][wl][variant] = dict(medians=metrics.summarize(trials, steady),
                                                     trials=extra)
        if "baseline" in args.variants:
            base = summary["workloads"][wl]["baseline"]["medians"]
            for variant in args.variants:
                if variant == "baseline":
                    continue
                s = summary["workloads"][wl][variant]
                exact_all = all(x["exact_fraction"] == 1.0 for x in s["trials"])
                s["estimated_score"] = metrics.score_trace(wl, base, s["medians"], exact_all)
                print(f"[{wl}/{variant}] estimate: {s['estimated_score']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result) + "\n", encoding="utf-8")
    side = args.out.with_name(args.out.stem + "_summary.json")
    side.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {side}")


if __name__ == "__main__":
    main()
