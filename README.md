# Two Clocks engine

This is an exact-greedy inference engine for the *Drafts on Two Clocks* challenge. It runs Qwen2.5-1.5B in FP16 on one Colab T4. Its job is to shorten time to first token (Burst) and the worst gap between tokens (Pressure) while emitting exactly the tokens of the single-request greedy oracle.

## Reproduce `results/practice.json`

On a Colab **T4** runtime:

```bash
git clone https://github.com/amlan0705/two-clocks-engine.git && cd two-clocks-engine
python benchmark/setup_t4.py          # pinned torch 2.12.0+cu126 / transformers 5.15.1, checks the T4
python -m bench.run_practice          # writes results/practice.json and results/practice_summary.json
```

`run_practice` tokenizes the public workloads with the kit converter if `public-inputs.json` is missing. It then runs the oracle replica, and finally runs baseline, optimized and ablation on Burst and Pressure, three fresh timed replays each. Every trial is checked token by token against the oracle. The script prints per-trial metrics and the estimated score for each trace. `colab.ipynb` runs the same steps.

## Design in one step

`submission.py` exports `make_engine(context, variant)`. One `step(arrivals, emit)` of the **optimized** engine does the following:

1. Queue arrivals and admit them FIFO while fewer than 8 requests are active.
2. **Decode first.** For every decoding request, run one decode through the fast exact runner (`engine/fast_decode.py`). Copy each token to the host asynchronously and `emit` it as soon as it is ready.
3. **Bounded prefill.** If nothing is decoding, run 128-token chunks for the oldest prefilling request until its prompt is done. Otherwise run exactly one chunk, so each stream's gap is at most one decode round plus one chunk.
4. **Prefix cache** (`engine/prefix_cache.py`). Before running a chunk, look up the exact token prefix. A hit appends the stored K/V and skips the forward. If the hit ends the prompt, it also commits the stored first token.

**Why outputs stay exact.** The oracle runs each request alone. It prefills in 128-token chunks, takes the first token from the final chunk's logits, and then decodes one token per forward. This engine never changes those shapes:

- Prefill is the model's own forward on the same 128-token chunk boundaries.
- The fast decode runner executes the same Qwen2 operations as `Qwen2ForCausalLM.forward`, on the same M=1 shapes. The dense parts of each layer (norms, projections, RoPE, MLP, lm_head) replay from CUDA graphs. Attention stays eager and calls the model's own `DynamicCache.update` and SDPA interface with the same mask.
- Prefix reuse only takes whole chunks produced by the identical forward.

`tests/test_engine.py::test_fast_decode_bitwise_equal_to_reference` checks that logits and KV are bit-identical to the reference forward. `bench/exactness.py --mode bitwise` checks the same thing on the T4 with the real model.

| Variant | Decode | Scheduler | Prefix cache |
| --- | --- | --- | --- |
| `baseline` (practice only) | eager reference forward | spec baseline: all decodes, then one chunk | off |
| `optimized` | fast exact runner (graph-replayed dense layers) | decode-first, bounded prefill | on |
| `ablation` | eager reference forward | same as optimized | on |
| `nocache` (report only) | fast exact runner | same as optimized | off |

The ablation switches off exactly one mechanism, the decode path, and holds everything else fixed.

`TCE_DECODE=batched` makes `optimized` share the dense layers across all decoding requests (M = number of decoders). This changes GEMM shapes, so do not use it for scored runs unless `bench/exactness.py --mode replay --decode batched` shows zero divergences. On CPU in FP16 it already changes logit bits.

## Files

```text
submission.py            judge adapter
engine/engine.py         request state, schedulers (baseline + optimized), token emission, counters
engine/fast_decode.py    CUDA-graph decode runner with reference numerics (the claimed mechanism)
engine/prefix_cache.py   per-replay exact-prefix chunk cache
engine/hf_ops.py         reference forwards, greedy argmax (lowest id wins ties)
bench/driver.py          practice replay driver per the brief (warmup, trigger, contract checks)
bench/run_practice.py    the practice command
bench/oracle.py          single-request oracle replica
bench/exactness.py       bitwise and replay exactness checks on the T4
bench/profile_step.py    step-time table (eager vs fast vs shared-dense decode, chunk cost)
bench/mini_check.py      live-check rehearsal on a public-derived mini-trace
bench/metrics.py         nearest-rank p95, worst gap, makespan, guards, score estimate
benchmark/               kit files as shipped (prepare_inputs.py, setup_t4.py, requirements)
tests/                   CPU tests with a tiny random Qwen2 (pytest -q)
```

## Other commands

```bash
pytest -q                                              # CPU: canary, contract, oracle equality, bitwise runner check
python -m bench.profile_step                           # T4 step-time table -> results/profile_step.json
python -m bench.exactness --mode bitwise --batch 1     # fast runner vs reference, real model
python -m bench.exactness --mode replay --decode batched --traces 30
python -m bench.run_practice --trace                   # adds per-step counters to the summary
python -m bench.mini_check                             # live-check rehearsal: mini-trace, exactness, timestamps, counters
```

`requirements.txt` is empty on purpose: the supplied T4 environment is enough.
