"""CPU check of the live-check rehearsal script with a tiny random Qwen2."""
import random

from bench import driver, mini_check


def fake_inputs(seed=0):
    rng = random.Random(seed)
    ids = lambda n: [rng.randrange(1, 512) for _ in range(n)]
    burst = [dict(request_id=f"b{i}", arrival_ms=float(i * 10), prompt_ids=ids(L), output_tokens=24)
             for i, L in enumerate([128, 300, 40, 256, 128, 70])]
    pressure = [dict(request_id=f"s{i}", arrival_ms=0.0, prompt_ids=ids(128), output_tokens=48, steady=True)
                for i in range(4)]
    pressure += [dict(request_id=f"p{i}", arrival_ms=float(i * 40), prompt_ids=ids(L), output_tokens=16)
                 for i, L in enumerate([200, 400, 300])]
    return dict(burst=burst, pressure=pressure)


def test_mini_trace_shape():
    t = mini_check.mini_traces(fake_inputs())
    assert len(t["burst"]) == 4 and all(len(r["prompt_ids"]) <= 128 for r in t["burst"])
    assert sum(r.get("steady", False) for r in t["pressure"]) == 4
    longs = [r for r in t["pressure"] if not r.get("steady")]
    assert [len(r["prompt_ids"]) for r in longs] == [400, 300]


def test_mini_check_runs_exact(model):
    ctx = driver.make_context(model, device="cpu")
    for wl, reqs in mini_check.mini_traces(fake_inputs(1)).items():
        res = mini_check.run_one(model, ctx, "cpu", reqs, wl == "pressure", "optimized")
        assert res["exact_fraction"] == 1.0
        assert len(res["requests"]) == len(reqs)
        assert res["counters"]["steps"] > 0 and res["counters"]["step_log"]
        if wl == "pressure":
            assert res["trigger_ms"] is not None and res["gap_p95"] is not None
        mini_check.print_report(wl, res)
