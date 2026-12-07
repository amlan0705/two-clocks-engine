"""Single-request oracle replica: each request alone, 128-token prefill chunks,
first token from the final chunk's logits, then one-token decode forwards that
feed each committed token back in. EOS is an ordinary token."""
from __future__ import annotations

import torch

from engine import hf_ops


@torch.no_grad()
def run_request(model, prompt_ids: list[int], output_tokens: int, device, with_margins: bool = False):
    cache = hf_ops.new_cache(model)
    margins = []
    logits = None
    for s, e in hf_ops.prefill_chunks(len(prompt_ids)):
        ids = torch.tensor([prompt_ids[s:e]], dtype=torch.long, device=device)
        logits = model(input_ids=ids, past_key_values=cache, use_cache=True).logits[0, -1]
    out = []
    for i in range(output_tokens):
        tok = hf_ops.greedy(logits)
        if with_margins:
            top2 = torch.topk(logits.float(), 2).values
            margins.append(float(top2[0] - top2[1]))
        out.append(int(tok.item()))
        if i + 1 == output_tokens:
            break
        logits = model(input_ids=tok.view(1, 1), past_key_values=cache, use_cache=True).logits[0, -1]
    return (out, margins) if with_margins else out


def run_all(model, requests: list[dict], device, with_margins: bool = False):
    res = {}
    for r in requests:
        res[r["request_id"]] = run_request(model, r["prompt_ids"], r["output_tokens"], device, with_margins)
    return res
