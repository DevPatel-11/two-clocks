"""Would speculative decoding or batching help, and would the tokens stay exact?

Drafts come from prompt lookup: find the last few tokens earlier in the prompt
or output, and guess that the same continuation follows. Nothing here is used by
the engine. Run it on a T4.
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from practice import TARGET, TARGET_REVISION, load_context
from tests.helpers import random_fixture
from tools.choices import cache_of
from twoclocks.greedy import lowest_argmax
from twoclocks.lean import LeanModel, State


def lookup(tokens, most, longest=3):
    """Guess `most` tokens: what followed the latest earlier match of the last n-gram.

    Copying may run into the guess itself, which continues a repeating pattern.
    """
    for n in range(min(longest, len(tokens) - 1), 0, -1):
        tail = tokens[-n:]
        for at in range(len(tokens) - n - 1, -1, -1):
            if tokens[at:at + n] == tail:
                grown = list(tokens)
                for i in range(most):
                    grown.append(grown[at + n + i])
                return grown[len(tokens):]
    return []


def forward(target, rows, cache, keep=1):
    return target(input_ids=torch.tensor(rows, device="cuda"), past_key_values=cache,
                  use_cache=True, logits_to_keep=keep).logits


def prefill(target, prompt):
    cache = DynamicCache()
    for at in range(0, len(prompt), 128):
        logits = forward(target, [prompt[at:at + 128]], cache)
    return cache, logits[0, -1]


def drift(logits, exact):
    """Largest change among the exact pass's ten best tokens."""
    best = exact.topk(10).indices
    return float((logits[best].float() - exact[best].float()).abs().max())


def study(target, prompt, count, most):
    cache, first = prefill(target, prompt)
    start = cache_of([cache])
    exact, tokens = [first], [lowest_argmax(first)]
    while len(tokens) < count:
        exact.append(forward(target, [[tokens[-1]]], cache)[0, -1])
        tokens.append(lowest_argmax(exact[-1]))
    margins = [float(a - b) for a, b in (x.float().topk(2).values for x in exact[1:])]
    # The real loop: rounding differences stay in the cache, as they would in an engine.
    out, sizes, drifts, wrong = tokens[:1], [], [], 0
    while len(out) < count:
        draft = lookup(prompt + out, min(most, count - len(out) - 1))
        logits = forward(target, [out[-1:] + draft], start, keep=len(draft) + 1)[0]
        sizes.append(len(draft) + 1)
        for i in range(len(draft) + 1):
            at = len(out)
            token = lowest_argmax(logits[i])
            if draft:
                drifts.append(drift(logits[i], exact[at]))
            wrong += token != tokens[at]
            out.append(tokens[at])  # stay on the exact path so later positions compare
            if i < len(draft) and draft[i] != tokens[at]:
                break
        start.crop(len(prompt) + len(out) - 1)
    return dict(tokens=count - 1, passes=len(sizes), sizes=sizes, drifts=drifts, wrong=wrong, margins=margins)


def batched(target, prompts, steps=32):
    alone = [prefill(target, p) for p in prompts]
    cache = cache_of([c for c, _ in alone])
    last, drifts, margins, wrong = [lowest_argmax(x) for _, x in alone], [], [], 0
    for _ in range(steps):
        rows = forward(target, [[t] for t in last], cache)[:, -1]
        for r, (own, _) in enumerate(alone):
            exact = forward(target, [[last[r]]], own)[0, -1]
            top = exact.float().topk(2).values
            margins.append(float(top[0] - top[1]))
            drifts.append(drift(rows[r], exact))
            last[r] = lowest_argmax(exact)
            wrong += lowest_argmax(rows[r]) != last[r]
    return drifts, margins, wrong


def show_rounding(name, drifts, margins, wrong):
    drifts = sorted(drifts) or [0.0]
    small = {f"<={t}": sum(m <= t for m in margins) for t in (0, 0.0625, 0.125, 0.25, 0.5)}
    print(f"ROUND {name}: wrong {wrong} of {len(margins)}, drift median {drifts[len(drifts) // 2]:.4f} "
          f"p99 {drifts[int(len(drifts) * .99)]:.4f} max {drifts[-1]:.4f}, margins {small}", flush=True)


@torch.inference_mode()
def main():
    from transformers import AutoTokenizer
    target = load_context().target
    encode = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION).encode
    public = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    rng = random.Random(5)
    text = []
    sources = [ROOT / "README.md", ROOT / "twoclocks/engine.py", ROOT / "twoclocks/lean.py", Path(statistics.__file__),
               Path(random.__file__), *sorted(Path("/usr/share/common-licenses").glob("[AGM]*"))[:4]]
    for path in sources:
        ids = encode(path.read_text(encoding="utf-8", errors="ignore")[:60000])
        for _ in range(2):
            size = rng.randint(60, 500)
            at = rng.randrange(max(1, len(ids) - size))
            text.append((ids[at:at + size], 32))
    groups = {name: [(r["prompt_ids"], r["output_tokens"]) for r in rows] for name, rows in public.items()}
    groups["text and code"] = text
    groups["random tokens"] = [(r["prompt_ids"], r["output_tokens"]) for r in random_fixture(40, sharing=False)
                               if r["output_tokens"] > 1][:10]
    for name, rows in groups.items():
        done = [study(target, prompt, count, 7) for prompt, count in rows]
        tokens, passes = sum(d["tokens"] for d in done), sum(d["passes"] for d in done)
        print(f"DRAFT {name}: {tokens} tokens in {passes} passes, {tokens / passes:.2f} per pass, "
              f"mean pass size {statistics.mean(s for d in done for s in d['sizes']):.1f}, "
              f"by request {[round(d['tokens'] / d['passes'], 1) for d in done]}", flush=True)
        show_rounding(name, *(sum((d[k] for d in done), []) for k in ("drifts", "margins")), sum(d["wrong"] for d in done))

    same = [(p * 9)[:256] for p, _ in text[:16]]
    for size in (4, 8):
        parts = [batched(target, same[at:at + size]) for at in range(0, 16, size)]
        show_rounding(f"batch of {size}", sum((p[0] for p in parts), []), sum((p[1] for p in parts), []),
                      sum(p[2] for p in parts))

    # Time of one pass over n tokens with the engine's own graphs.
    lean = LeanModel(target, "cuda")
    ids = same[0] * 3
    for start in (128, 640):
        times = {}
        for n in (1, 2, 3, 4, 6, 8, 12, 16):
            state = State(lean, 768)
            for at in range(0, start, 128):
                lean.advance(lean.begin(state, ids[at:at + 128], False), 99)
            took = []
            for _ in range(12):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                if n == 1:
                    lean.decode(state, 17)
                else:
                    chunk = lean.begin(state, ids[:n], True)
                    lean.advance(chunk, 99)
                    lean.first_token(chunk)
                took.append(1000 * (time.perf_counter() - begin))
                state.length = start
            times[n] = round(statistics.median(took), 1)
        print(f"TIME after {start} tokens, ms by pass size: {times}", flush=True)
    # GPU time a batched decode needs, without its launch overhead, is at most this.
    for size in (1, 4, 8):
        cache = cache_of([prefill(target, p)[0] for p in same[:size]])
        took = []
        for _ in range(12):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            forward(target, [[17]] * size, cache)[0, -1].argmax().item()
            took.append(1000 * (time.perf_counter() - begin))
        print(f"TIME Transformers batch of {size}: {statistics.median(took):.1f} ms", flush=True)


if __name__ == "__main__":
    main()
