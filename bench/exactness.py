"""Measure whether a decode path reproduces the single-request oracle.

Two checks, both on many varied prompts:

  bitwise   step the fast runner and the reference forward side by side from
            the same state; count steps whose logits differ in any bit and
            whose argmax differs. A path is safe when every logit is equal.
  replay    run full engine replays (TCE_DECODE=fast|batched) on synthetic
            traces with up to 8 concurrent decoders and compare every token
            with the oracle; also record the oracle's top-1/top-2 margins.

    python -m bench.exactness --mode bitwise --batch 1
    python -m bench.exactness --mode bitwise --batch 8
    python -m bench.exactness --mode replay --decode batched --traces 30

Run this on the Colab T4: CPU results say nothing about CUDA kernels.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench import common, driver, oracle  # noqa: E402
from engine import fast_decode, hf_ops  # noqa: E402


def prompt_pool(seed: int, n: int, vocab: int, inputs: dict | None):
    rng = random.Random(seed)
    texts = []
    if inputs:
        texts = [r["prompt_ids"] for wl in ("burst", "pressure") for r in inputs[wl]]
    pool = []
    for i in range(n):
        kind = i % 4
        L = rng.choice([1, 2, 7, 31, 64, 127, 128, 129, 200, 255, 256, 300, 384, 511, 512, 640, 768])
        if kind == 0 and texts:
            src = rng.choice(texts)
            start = rng.randrange(0, max(1, len(src) - 1))
            p = (src[start:] + src)[:L]
        elif kind == 1:
            p = [rng.randrange(0, vocab) for _ in range(L)]
        elif kind == 2:
            unit = [rng.randrange(0, vocab) for _ in range(rng.randint(1, 12))]
            p = (unit * (L // len(unit) + 1))[:L]
        else:
            p = [rng.choice([17, 21, 198, 13, 11, 220]) for _ in range(L)]
        pool.append(p or [1])
    return pool


@torch.no_grad()
def bitwise(model, pool, batch: int, steps: int, device):
    runner = fast_decode.get_runner(model, batch)
    stats = dict(steps=0, logit_mismatch_steps=0, argmax_mismatch=0, max_abs_diff=0.0, min_ref_margin=float("inf"))
    for g in range(0, len(pool) - batch + 1, batch):
        group = pool[g:g + batch]
        ref_caches, fast_caches, toks = [], [], []
        for p in group:
            cr, cf = hf_ops.new_cache(model), hf_ops.new_cache(model)
            for s, e in hf_ops.prefill_chunks(len(p)):
                t = hf_ops.forward_tokens(model, p[s:e], cr, device)
                hf_ops.forward_tokens(model, p[s:e], cf, device)
            ref_caches.append(cr)
            fast_caches.append(cf)
            toks.append(t)
        for _ in range(steps):
            ref_logits = [model(input_ids=t.view(1, 1), past_key_values=c, use_cache=True).logits[0, -1]
                          for t, c in zip(toks, ref_caches)]
            runner.step(toks, fast_caches)
            fl = runner.last_logits()
            new = []
            for i, rl in enumerate(ref_logits):
                stats["steps"] += 1
                if not torch.equal(fl[i], rl):
                    stats["logit_mismatch_steps"] += 1
                    stats["max_abs_diff"] = max(stats["max_abs_diff"], float((fl[i].float() - rl.float()).abs().max()))
                top2 = torch.topk(rl.float(), 2).values
                stats["min_ref_margin"] = min(stats["min_ref_margin"], float(top2[0] - top2[1]))
                rt = hf_ops.greedy(rl)
                if int(rt) != int(torch.argmax(fl[i])):
                    stats["argmax_mismatch"] += 1
                new.append(rt)   # both paths continue on the reference token
            # keep the fast caches in step with the reference token stream
            toks = new
    return stats


def replay_check(model, pool, decode: str, n_traces: int, seed: int, device):
    os.environ["TCE_DECODE"] = decode
    from submission import make_engine

    rng = random.Random(seed)
    ctx = driver.make_context(model, device=device)
    tot = dict(requests=0, exact=0, tokens=0, first_divergence=[], margins_below=dict())
    all_margins = []
    for t in range(n_traces):
        reqs = []
        for i in range(rng.randint(6, 16)):
            p = rng.choice(pool)
            reqs.append(dict(request_id=f"t{t}r{i}", arrival_ms=float(rng.choice([0, 0, 0, 10, 50, 200])),
                             prompt_ids=p, output_tokens=rng.randint(12, 64)))
        ref = oracle.run_all(model, reqs, device, with_margins=True)
        res = driver.replay(lambda: make_engine(ctx, "optimized"), reqs, measure_memory=False)
        for r in reqs:
            rid = r["request_id"]
            want, margins = ref[rid]
            all_margins += margins
            got = res["token_ids"][rid]
            tot["requests"] += 1
            tot["tokens"] += len(want)
            if got == want:
                tot["exact"] += 1
            else:
                k = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
                tot["first_divergence"].append(dict(request=rid, position=k, ref_margin=margins[k]))
        print(f"trace {t}: exact {tot['exact']}/{tot['requests']}", flush=True)
    for thr in (0.0, 0.01, 0.02, 0.05, 0.1, 0.25):
        tot["margins_below"][str(thr)] = sum(m <= thr for m in all_margins)
    tot["margin_count"] = len(all_margins)
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["bitwise", "replay"], default="bitwise")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--decode", choices=["fast", "batched"], default="fast")
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--traces", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = common.load_target(device)
    inputs = common.public_inputs()
    pool = prompt_pool(args.seed, args.prompts, model.config.vocab_size, inputs)
    if args.mode == "bitwise":
        res = bitwise(model, pool, args.batch, args.steps, device)
        name = f"bitwise_b{args.batch}"
    else:
        res = replay_check(model, pool, args.decode, args.traces, args.seed, device)
        name = f"replay_{args.decode}"
    res["environment"] = common.environment()
    print(json.dumps({k: v for k, v in res.items() if k != "first_divergence"}, indent=1))
    out = args.out or ROOT / "results" / f"exactness_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
