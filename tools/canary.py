"""Check the organizers' official Qwen canary on a T4, and a detail of the oracle.

The rules do not say whether the reference computes logits for the whole final
prefill chunk or only its last position. The values can differ slightly in
FP16, so this counts how often the first token would change.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from practice import load_context
from submission import VARIANTS, make_engine
from twoclocks.driver import replay
from twoclocks.greedy import lowest_argmax
from twoclocks.oracle import oracle_tokens


@torch.inference_mode()
def compare_first_token(target, prompts):
    counts = Counter()
    for kind, prompt in prompts:
        cache = DynamicCache()
        *head, last = torch.tensor([prompt], device="cuda").split(128, dim=1)
        for chunk in head:
            target(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        hidden = target.model(input_ids=last, past_key_values=cache, use_cache=True).last_hidden_state
        one, full = target.lm_head(hidden[:, -1:])[0, -1], target.lm_head(hidden)[0, -1]
        counts[kind, "prompts"] += 1
        counts[kind, "values differ"] += not torch.equal(one, full)
        counts[kind, "first token differs"] += lowest_argmax(one) != lowest_argmax(full)
    return counts


def main():
    context = load_context()
    canary = json.loads((ROOT / "public-oracle.json").read_text(encoding="utf-8"))
    request, expected = canary["request"], canary["expected_token_ids"]
    got = {"oracle": oracle_tokens(context.target, "cuda", request)}
    for variant in VARIANTS:
        got[variant] = replay(make_engine(context, variant), [request])["token_ids"][request["request_id"]]
    for name, tokens in got.items():
        print(f"canary {name:9} {'PASS' if tokens == expected else 'FAIL'} {tokens} expected {expected}")

    data = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    public = [r["prompt_ids"] for rows in data.values() for r in rows]
    long = [p for p in public if len(p) >= 512]
    rng = random.Random(0)
    prompts = [("public", p) for p in public]
    for _ in range(300):
        text, start = rng.choice(long), rng.randrange(200)
        prompts.append(("text slices", text[start:start + rng.randint(1, 300)]))
        prompts.append(("random ids", [rng.randrange(151000) for _ in range(rng.randint(1, 300))]))
    for (kind, what), count in sorted(compare_first_token(context.target, prompts).items()):
        print(f"last chunk, {kind:11} {what:19} {count}")
    sys.exit(any(tokens != expected for tokens in got.values()))


if __name__ == "__main__":
    main()
