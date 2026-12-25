"""Small random Qwen2 models and traces. No downloads needed."""
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 997


def tiny_context(device="cpu", dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                         tie_word_embeddings=False, initializer_range=0.3, attn_implementation="sdpa")
    model = Qwen2ForCausalLM(config).to(device=device, dtype=dtype).eval()
    return SimpleNamespace(target=model, device=device, eos_id=0, max_active=8)


def public_fixture(name, seed=0):
    """The public trace with random token IDs in place of tokenized text.

    As in the kit, prompts on the same topic are prefixes of one another.
    """
    rng = random.Random(seed)
    topics = [[rng.randrange(VOCAB) for _ in range(768)] for _ in range(8)]
    rows = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))[name]
    return [dict(request_id=r["request_id"], arrival_ms=r["arrival_ms"], steady=r.get("steady", False),
                 prompt_ids=topics[r["topic"]][:r["prompt_tokens"]],
                 output_tokens=r["output_tokens"]) for r in rows]


def random_fixture(seed, pressure=False, sharing=True, spread_ms=300):
    """A trace drawn from the official envelope, with or without shared prefixes."""
    rng = random.Random(seed)
    shared = [rng.randrange(VOCAB) for _ in range(768)]
    edges = [1, 2, 127, 128, 129, 255, 256, 257, 767, 768]
    rows = []
    for i in range(rng.randint(12, 24)):
        steady = pressure and i < 4
        length = rng.choice(edges) if rng.random() < 0.5 else rng.randint(1, 768)
        keep = rng.choice([0, length // 2, length])
        if not sharing:
            keep = 0
        prompt = shared[:keep] + [rng.randrange(VOCAB) for _ in range(length - keep)]
        first_delayed = pressure and i == 4
        rows.append(dict(request_id=f"r{i}", steady=steady, prompt_ids=prompt,
                         arrival_ms=0 if steady or first_delayed else rng.randint(0, spread_ms),
                         output_tokens=rng.randint(12, 64) if steady else rng.randint(1, 64)))
    return rows
