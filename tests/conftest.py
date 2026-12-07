import os
import random
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def tiny_model(dtype=torch.float32, device="cpu", seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True, eos_token_id=0)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    return m


@pytest.fixture(scope="session")
def model():
    return tiny_model()


def random_trace(seed, n=12, max_prompt=300, max_out=12, shared=True):
    rng = random.Random(seed)
    base = [rng.randrange(1, 512) for _ in range(800)]
    reqs = []
    for i in range(n):
        L = rng.choice([1, 5, 127, 128, 129, 200, 256, 300])
        L = min(L, max_prompt)
        if shared and rng.random() < 0.5:
            prompt = base[:L]
        else:
            prompt = [rng.randrange(1, 512) for _ in range(L)]
        reqs.append(dict(request_id=f"r{i}", arrival_ms=float(rng.choice([0, 0, 5, 20, 40])),
                         prompt_ids=prompt, output_tokens=rng.randint(1, max_out)))
    return reqs
