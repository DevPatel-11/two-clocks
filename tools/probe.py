"""Measure forward costs, and whether lean and batched passes are bit-identical.

--random uses random weights of the real shape (no download, local only).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.lean import LeanModel, State


def load(random):
    if random:
        config = Qwen2Config(vocab_size=151936, hidden_size=1536, intermediate_size=8960, num_hidden_layers=28,
                             num_attention_heads=12, num_key_value_heads=2, max_position_embeddings=131072,
                             tie_word_embeddings=True, attn_implementation="sdpa")
        torch.manual_seed(0)
        torch.set_default_dtype(torch.float16)
        with torch.device("cuda"):
            model = Qwen2ForCausalLM(config).eval()
        torch.set_default_dtype(torch.float32)
        return model
    from practice import TARGET, TARGET_REVISION
    return Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                            attn_implementation="sdpa").to("cuda").eval()


def timed(fn, n=8):
    rows = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        launch = time.perf_counter() - t
        torch.cuda.synchronize()
        rows.append((1000 * launch, 1000 * (time.perf_counter() - t)))
    launch, total = zip(*rows[2:])
    return {"launch_ms": round(statistics.median(launch), 2), "total_ms": round(statistics.median(total), 2)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    args = parser.parse_args()
    target = load(args.random)
    lean = LeanModel(target, "cuda")
    if args.random:
        g = torch.Generator().manual_seed(1)
        prompts = [torch.randint(0, 151000, (n,), generator=g).tolist() for n in (128, 200, 512, 300, 129, 768, 77, 256)]
    else:
        inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
        prompts = [r["prompt_ids"] for r in inputs["burst"][:7] + inputs["pressure"][4:5]]

    # Reference pass: Transformers, one request at a time.
    steps, ref_logits, ref_tokens = 16, [], []
    for p in prompts:
        cache, rows, toks = DynamicCache(), [], []
        for i in range(0, len(p), 128):
            out = target(input_ids=torch.tensor([p[i:i + 128]], device="cuda"), past_key_values=cache,
                         use_cache=True, logits_to_keep=1).logits[0, -1]
        for _ in range(steps):
            rows.append(out.cpu())
            toks.append(int(out.argmax()))
            out = target(input_ids=torch.tensor([[toks[-1]]], device="cuda"), past_key_values=cache,
                         use_cache=True, logits_to_keep=1).logits[0, -1]
        ref_logits.append(rows)
        ref_tokens.append(toks)

    def prefill(p, slice_layers=5):
        state = State(lean, 832)
        for i in range(0, len(p), 128):
            chunk = lean.begin(state, p[i:i + 128])
            while not lean.advance(chunk, slice_layers):
                pass
        return state, lean.logits(chunk.hidden)[0]

    report = {"gpu": torch.cuda.get_device_name(0)}
    prefilled = [prefill(p) for p in prompts]
    report["prefill_bit_identical"] = sum(torch.equal(l.cpu(), r[0]) for (_, l), r in zip(prefilled, ref_logits))
    margins = [float(torch.topk(r.float(), 2).values.diff().abs()) for rows in ref_logits for r in rows]
    report["margins_below"] = {str(m): sum(x <= m for x in margins) for m in (0, 0.016, 0.032, 0.07, 0.13, 0.25)}

    # Forced decoding on the reference tokens, so every row stays comparable.
    for size in (1, 2, 3, 4, 8):
        same = flips = total = 0
        worst = 0.0
        for g in range(0, len(prompts), size):
            group = list(range(g, min(g + size, len(prompts))))
            if len(group) < size:
                continue
            states = [prefilled[j][0] for j in group]
            for j, s in zip(group, states):
                s.length = len(prompts[j])
            for t in range(steps - 1):
                out = lean.decode(states, [ref_tokens[j][t] for j in group]).cpu()
                for row, j in zip(out, group):
                    want = ref_logits[j][t + 1]
                    total += 1
                    same += torch.equal(row, want)
                    flips += int(row.argmax()) != int(want.argmax())
                    worst = max(worst, float((row.float() - want.float()).abs().max()))
        report[f"decode_batch_{size}"] = {"rows": total, "bit_identical": same, "argmax_flips": flips,
                                          "max_logit_diff": round(worst, 4)}

    def hf_decode():
        cache_hf.crop(400)
        target(input_ids=one, past_key_values=cache_hf, use_cache=True, logits_to_keep=1)

    ids = (prompts[2] * 2)[:768]
    cache_hf, one = DynamicCache(), torch.tensor([[5]], device="cuda")
    target(input_ids=torch.tensor([ids[:400]], device="cuda"), past_key_values=cache_hf, use_cache=True, logits_to_keep=1)
    report["hf_decode"] = timed(hf_decode)

    states = [s for s, _ in prefilled]
    for size in (1, 2, 4, 8):
        def run():
            for s in states[:size]:
                s.length = 400
            lean.decode(states[:size], [5] * size)
        report[f"lean_decode_{size}"] = timed(run)

    for n, start in ((32, 384), (64, 384), (128, 0), (128, 384), (128, 640)):
        def run():
            states[0].length = start
            lean.advance(lean.begin(states[0], ids[:n]), 99)
        report[f"lean_prefill_{n}_after_{start}"] = timed(run)
    print(json.dumps(report, indent=1))


main()
