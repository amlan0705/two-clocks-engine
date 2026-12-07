"""Step-time table on the T4: what one forward costs on each path.

    python -m bench.profile_step

Rows: eager reference decode (M=1), fast runner decode (M=1), shared-dense
decode for 2..8 requests, and a 128-token prefill chunk, each at several KV
lengths. Times are medians of CUDA-synchronized wall time in ms.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench import common  # noqa: E402
from engine import fast_decode, hf_ops  # noqa: E402


def timed(fn, reps=15):
    xs = []
    for _ in range(reps):
        common.sync()
        t = time.perf_counter()
        fn()
        common.sync()
        xs.append((time.perf_counter() - t) * 1e3)
    return statistics.median(xs[3:])


def cache_at(model, length, device):
    c = hf_ops.new_cache(model)
    ids = list(range(100, 100 + length))
    for s, e in hf_ops.prefill_chunks(length):
        t = hf_ops.forward_tokens(model, ids[s:e], c, device)
    return c, t


def cloned(c, model):
    n = hf_ops.new_cache(model)
    for li, layer in enumerate(c.layers):
        n.update(layer.keys.clone(), layer.values.clone(), li)
    return n


@torch.no_grad()
def main():
    device = "cuda"
    model = common.load_target(device)
    rows = []
    for kv in (128, 512, 768):
        base, tok = cache_at(model, kv, device)

        def eager():
            c = cloned(base, model)
            hf_ops.forward_token_tensor(model, tok, c)
        rows.append(dict(path="eager_decode", batch=1, kv=kv, ms=timed(eager)))
        for b in (1, 2, 4, 8):
            runner = fast_decode.get_runner(model, b)

            def fast():
                cs = [cloned(base, model) for _ in range(b)]
                runner.step([tok] * b, cs)
            rows.append(dict(path="fast_decode" if b == 1 else "shared_dense_decode", batch=b, kv=kv, ms=timed(fast)))

        def chunk():
            c = cloned(base, model)
            hf_ops.forward_tokens(model, list(range(7, 135)), c, device)
        rows.append(dict(path="prefill_chunk_128", batch=1, kv=kv, ms=timed(chunk)))

        def clone_only():
            cloned(base, model)
        rows.append(dict(path="cache_clone_overhead", batch=1, kv=kv, ms=timed(clone_only)))
    for r in rows:
        print(f"{r['path']:22s} b={r['batch']} kv={r['kv']:4d}  {r['ms']:7.2f} ms")
    out = ROOT / "results" / "profile_step.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(environment=common.environment(), rows=rows), indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
