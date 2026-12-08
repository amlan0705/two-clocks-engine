"""List the places where the engine makes the CPU wait for the GPU.

    python -m bench.sync_check

Runs a short Pressure-like replay with torch.cuda.set_sync_debug_mode("warn"),
which prints a warning with a stack trace for every synchronizing CUDA call.
Expected: only the per-token waits in engine.engine._Emitter.flush (and the
one-time mask build per request). Anything else is a stall worth removing.
"""
from __future__ import annotations

import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench import common, driver  # noqa: E402
from submission import make_engine  # noqa: E402


def main():
    model = common.load_target("cuda")
    ctx = driver.make_context(model)
    inputs = common.public_inputs()
    reqs = inputs["pressure"][:6]
    factory = lambda: make_engine(ctx, "optimized")  # noqa: E731
    driver.warmup(factory)
    where = Counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            driver.replay(factory, reqs, pressure=True, measure_memory=False)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    import traceback  # noqa: F401
    for w in caught:
        msg = str(w.message).splitlines()
        frame = next((ln for ln in msg if "two-clocks-engine" in ln or "/engine/" in ln), msg[0] if msg else "?")
        where[f"{w.filename}:{w.lineno} | {frame.strip()[:120]}"] += 1
    print(f"{sum(where.values())} synchronizing calls")
    for k, n in where.most_common(25):
        print(f"{n:6d}  {k}")


if __name__ == "__main__":
    main()
