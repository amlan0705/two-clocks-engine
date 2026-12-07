"""CPU checks with a tiny random Qwen2: every variant must reproduce the oracle
token for token, keep the contract, and start fresh on every make_engine."""
import pytest
import torch

from bench import driver, oracle
from engine import fast_decode, hf_ops
from submission import make_engine
from tests.conftest import random_trace


def run(model, variant, reqs, **kw):
    ctx = driver.make_context(model, device="cpu")
    return driver.replay(lambda: make_engine(ctx, variant), reqs, **kw)


@pytest.mark.parametrize("variant", ["baseline", "optimized", "ablation", "nocache"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_oracle(model, variant, seed):
    reqs = random_trace(seed)
    ref = oracle.run_all(model, reqs, "cpu")
    res = run(model, variant, reqs)
    for r in reqs:
        assert res["token_ids"][r["request_id"]] == ref[r["request_id"]], r["request_id"]
        assert len(res["commit_ms"][r["request_id"]]) == r["output_tokens"]


def test_more_than_eight_queued_and_active_limit(model):
    reqs = [dict(request_id=f"q{i}", arrival_ms=0.0, prompt_ids=[i + 1] * (10 + i), output_tokens=3) for i in range(20)]
    ctx = driver.make_context(model, device="cpu")
    seen = []

    def hook(e):
        orig = e.step

        def step(arr, emit):
            orig(arr, emit)
            seen.append(len(e.active))
        e.step = step
    res = driver.replay(lambda: make_engine(ctx, "optimized"), reqs, engine_hook=hook)
    assert max(seen) <= 8
    ref = oracle.run_all(model, reqs, "cpu")
    assert all(res["token_ids"][k] == v for k, v in ref.items())


def test_pressure_trigger_and_prefix_hits(model):
    base = list(range(1, 400))
    reqs = [dict(request_id=f"s{i}", arrival_ms=0.0, prompt_ids=base[i:i + 128], output_tokens=12, steady=True)
            for i in range(4)]
    reqs += [dict(request_id=f"p{i}", arrival_ms=float(off), prompt_ids=base[i % 4:i % 4 + 300], output_tokens=4)
             for i, off in enumerate([0, 0, 40, 40])]
    res = run(model, "optimized", reqs, pressure=True)
    assert res["trigger_ms"] is not None
    for r in reqs[4:]:
        assert res["scheduled_arrival_ms"][r["request_id"]] >= res["trigger_ms"]
    assert res["engine"].counters.chunks_reused >= 4   # each long prompt reuses its steady stream's 128-token chunk
    ref = oracle.run_all(model, reqs, "cpu")
    assert all(res["token_ids"][k] == v for k, v in ref.items())


def test_whole_prompt_hit_commits_first_token(model):
    p = list(range(5, 200))
    reqs = [dict(request_id="a", arrival_ms=0.0, prompt_ids=p, output_tokens=3),
            dict(request_id="b", arrival_ms=30.0, prompt_ids=p, output_tokens=3)]
    res = run(model, "optimized", reqs)
    assert res["engine"].counters.chunks_reused == 2
    assert res["token_ids"]["a"] == res["token_ids"]["b"]


def test_fresh_state_each_make_engine(model):
    ctx = driver.make_context(model, device="cpu")
    e1 = make_engine(ctx, "optimized")
    e1.step([dict(request_id="x", arrival_ms=0.0, prompt_ids=[1, 2, 3], output_tokens=2)], lambda *a: None)
    e2 = make_engine(ctx, "optimized")
    assert not e2.active and not e2.queue and not e2.prefix._full and not e2.prefix._tail


def test_fast_decode_bitwise_equal_to_reference(model):
    prompt = list(range(3, 140))
    c_ref, c_fast = hf_ops.new_cache(model), hf_ops.new_cache(model)
    t_ref = hf_ops.forward_tokens(model, prompt[:128], c_ref, "cpu")
    t_ref = hf_ops.forward_tokens(model, prompt[128:], c_ref, "cpu")
    hf_ops.forward_tokens(model, prompt[:128], c_fast, "cpu")
    t_fast = hf_ops.forward_tokens(model, prompt[128:], c_fast, "cpu")
    runner = fast_decode.DecodeRunner(model, 1, use_graphs=False)
    for _ in range(10):
        with torch.no_grad():
            out = model(input_ids=t_ref.view(1, 1), past_key_values=c_ref, use_cache=True).logits[0, -1]
        t_fast = runner.step([t_fast], [c_fast])[0].clone()
        assert torch.equal(runner.last_logits()[0], out)
        t_ref = hf_ops.greedy(out)
        assert int(t_ref) == int(t_fast)
    for a, b in zip(c_ref.layers, c_fast.layers):
        assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)


def test_driver_rejects_too_many_commits(model):
    class Bad:
        def step(self, arrivals, emit):
            for a in arrivals:
                for _ in range(9):
                    emit(a["request_id"], 1)
    with pytest.raises(driver.ContractError):
        driver.replay(lambda: Bad(), [dict(request_id="z", arrival_ms=0.0, prompt_ids=[1], output_tokens=20)])
