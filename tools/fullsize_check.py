"""Run both public traces on a random model with the real 1.5B shape.

Needs no download. It checks memory use and gives rough local timings. The
tokens are meaningless, and these numbers must not be reported as T4 results.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practice import run_practice
from tests.helpers import public_fixture

config = Qwen2Config(vocab_size=151936, hidden_size=1536, intermediate_size=8960, num_hidden_layers=28,
                     num_attention_heads=12, num_key_value_heads=2, max_position_embeddings=131072,
                     tie_word_embeddings=True, attn_implementation="sdpa")
torch.manual_seed(0)
torch.set_default_dtype(torch.float16)
with torch.device("cuda"):
    target = Qwen2ForCausalLM(config).eval()
torch.set_default_dtype(torch.float32)
print(f"{torch.cuda.get_device_name(0)}: model {torch.cuda.memory_allocated() / 2**20:.0f} MiB")
context = SimpleNamespace(target=target, device="cuda", eos_id=0, max_active=8)
inputs = {name: public_fixture(name) for name in ("burst", "pressure")}
_, summary = run_practice(context, inputs, ["baseline"], trials=1)
print(json.dumps(summary, indent=2))
