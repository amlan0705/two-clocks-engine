from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DRAFT = "Qwen/Qwen2.5-0.5B"
DRAFT_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def load_target(device="cuda"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                                 attn_implementation="sdpa")
    return model.to(device).eval()


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)


def public_inputs(path: Path | None = None) -> dict:
    """Load tokenized practice inputs, generating them with the kit converter if needed."""
    path = Path(path or ROOT / "public-inputs.json")
    if not path.exists():
        spec = importlib.util.spec_from_file_location("prepare_inputs", ROOT / "benchmark" / "prepare_inputs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        manifest = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
        data = mod.prepare(manifest, load_tokenizer())
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def environment() -> dict:
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return dict(gpu=gpu, torch=torch.__version__, transformers=transformers.__version__,
                target_revision=TARGET_REVISION)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
