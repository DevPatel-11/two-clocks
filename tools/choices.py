"""Measure two design choices on a T4: chunk reuse, and not batching requests."""
import json
import statistics
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from practice import WARMUP, load_context
from twoclocks.driver import replay
from twoclocks.engine import Engine
from twoclocks.greedy import lowest_argmax
from twoclocks.metrics import summarize


class NoReuse(Engine):
    def reuse(self, request, emit):
        pass


def cache_of(rows):
    """One batched cache made from several single-request caches."""
    cache = DynamicCache()
    for i in range(len(rows[0].layers)):
        cache.update(torch.cat([r.layers[i].keys for r in rows]), torch.cat([r.layers[i].values for r in rows]), i)
    return cache


@torch.inference_mode()
def batching(target, prompts, steps=16):
    """Decode the same requests alone and together, feeding both the same tokens."""
    run = lambda ids, cache: target(input_ids=torch.tensor(ids, device="cuda"), past_key_values=cache,
                                    use_cache=True, logits_to_keep=1).logits[:, -1]
    alone, fed, caches = [], [], []
    for prompt in prompts:
        cache = DynamicCache()
        for at in range(0, len(prompt), 128):
            row = run([prompt[at:at + 128]], cache)
        caches.append(cache_of([cache]))
        logits, tokens = [], []
        for _ in range(steps):
            tokens.append(lowest_argmax(row[0]))
            row = run([[tokens[-1]]], cache)
            logits.append(row[0])
        alone.append(logits)
        fed.append(tokens)
    for size in (2, 4, 8):
        equal = changed = total = 0
        for at in range(0, len(prompts), size):
            rows = range(at, at + size)
            cache = cache_of([caches[r] for r in rows])
            for step in range(steps):
                logits = run([[fed[r][step]] for r in rows], cache)
                for r, row in zip(rows, logits):
                    total += 1
                    equal += torch.equal(row, alone[r][step])
                    changed += lowest_argmax(row) != lowest_argmax(alone[r][step])
        print(f"batch of {size}: {equal} of {total} decodes bit-identical, {changed} chose another token")


def main():
    context = load_context()
    data = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    prompts = [r["prompt_ids"][:256] for rows in data.values() for r in rows if len(r["prompt_ids"]) >= 256]
    batching(context.target, prompts[:16])

    for name, rows in data.items():
        expected = json.loads((ROOT / "results/practice.json").read_text(encoding="utf-8"))
        expected = expected["workloads"][name]["baseline"]["trials"][0]["token_ids"]
        for label, engine in (("with reuse", Engine), ("no reuse", NoReuse)):
            replay(engine(context), WARMUP)
            engines, trials = [], []
            for _ in range(3):
                engines.append(engine(context))
                trials.append(summarize(rows, replay(engines[-1], rows), expected))
            shown = {k: round(statistics.median(t[k] for t in trials), 1) for k in trials[0] if k != "peak_allocated_mib"}
            print(f"{name} {label}: chunks copied {engines[-1].chunks.hits}, {shown}")


if __name__ == "__main__":
    main()
