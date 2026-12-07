import json
import os

import torch

from engine.hf_ops import greedy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_canary_tokens():
    c = json.load(open(os.path.join(ROOT, "adapter-canary.json")))
    got = [int(greedy(torch.tensor(row, dtype=torch.float16))) for row in c["next_token_logits"]]
    assert got == c["expected_token_ids"] == [5, 2, 0, 7]
    # Step 3 picks EOS and decoding continues: the engine never looks at eos_id.
    assert got[2] == c["eos_id"] and len(got) == c["request"]["output_tokens"]


def test_fp16_exact_tie_lowest_id():
    row = torch.zeros(10, dtype=torch.float16)
    row[3] = row[8] = 12.5
    assert int(greedy(row)) == 3
