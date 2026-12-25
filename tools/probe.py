"""Measure forward costs, and check that lean passes are bit-identical.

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
from twoclocks.greedy import lowest_argmax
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
    in_use = lambda: (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**20
    begin, before = time.perf_counter(), in_use()
    lean = LeanModel(target, "cuda")
    torch.cuda.synchronize()
    build_s, build_mib = time.perf_counter() - begin, in_use() - before
    if args.random:
        g = torch.Generator().manual_seed(1)
        prompts = [torch.randint(0, 151000, (n,), generator=g).tolist() for n in (128, 200, 512, 300, 129, 768, 77, 256)]
    else:
        inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
        prompts = [r["prompt_ids"] for r in inputs["burst"][:7] + inputs["pressure"][4:5]]

    # Reference pass: Transformers, one request at a time.
    steps, ref_caches, ref_tokens = 16, [], []
    for p in prompts:
        cache, toks = DynamicCache(), []
        for i in range(0, len(p), 128):
            out = target(input_ids=torch.tensor([p[i:i + 128]], device="cuda"), past_key_values=cache,
                         use_cache=True, logits_to_keep=1).logits[0, -1]
        for _ in range(steps):
            toks.append(lowest_argmax(out))
            out = target(input_ids=torch.tensor([[toks[-1]]], device="cuda"), past_key_values=cache,
                         use_cache=True, logits_to_keep=1).logits[0, -1]
        ref_caches.append(cache)
        ref_tokens.append(toks)

    def prefill(p, slice_layers=5):
        state = State(lean, 832)
        for i in range(0, len(p), 128):
            chunk = lean.begin(state, p[i:i + 128], final=i + 128 >= len(p))
            while not lean.advance(chunk, slice_layers):
                pass
        return state, lean.first_token(chunk)

    report = {"gpu": torch.cuda.get_device_name(0), "build_s": round(build_s, 1), "build_gpu_mib": round(build_mib),
              "fast_attention": lean.fast_attention}
    states, wrong = [], 0
    for p, cache, want in zip(prompts, ref_caches, ref_tokens):
        state, token = prefill(p)
        for t in want:
            wrong += token != t
            token = lean.decode(state, t)
        states.append(state)
    report["wrong_tokens"] = wrong
    report["caches_bit_identical"] = sum(
        all(torch.equal(s.kv[i, 0, :, :, :s.length], c.layers[i].keys)
            and torch.equal(s.kv[i, 1, :, :, :s.length], c.layers[i].values) for i in range(lean.layer_count))
        for s, c in zip(states, ref_caches))

    ids = (prompts[2] * 2)[:768]
    state = states[0]

    def hf(n, start):
        cache = DynamicCache()
        target(input_ids=torch.tensor([ids[:start]], device="cuda"), past_key_values=cache, use_cache=True, logits_to_keep=1)
        x = torch.tensor([ids[:n]], device="cuda")
        return lambda: target(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def decode():
        state.length = 400
        lean.decode(state, 5)

    def chunk(n, start, final=False):
        def run():
            state.length = start
            lean.advance(lean.begin(state, ids[:n], final), 99)
        return run

    # Every length a last chunk can have: same first token and same cache bits.
    text, same, first_use = (prompts[2] * 2)[:768], 0, []
    for n in range(1, 129):
        for start in (0, 256):
            cache, state_n = DynamicCache(), State(lean, start + n)
            for i in range(0, start + n, 128):
                piece = text[i:min(i + 128, start + n)]
                out = target(input_ids=torch.tensor([piece], device="cuda"), past_key_values=cache,
                             use_cache=True, logits_to_keep=1).logits[0, -1]
                torch.cuda.synchronize()
                t = time.perf_counter()
                piece_chunk = lean.begin(state_n, piece, i + 128 >= start + n)
                lean.advance(piece_chunk, 99)
                lean.wait()
            first_use.append(1000 * (time.perf_counter() - t))
            same += lean.first_token(piece_chunk) == lowest_argmax(out) and all(
                torch.equal(state_n.kv[i, 0], c.keys) and torch.equal(state_n.kv[i, 1], c.values)
                for i, c in enumerate(cache.layers))
    report["last_chunks_bit_identical"] = f"{same} of {len(first_use)}"
    report["last_chunk_ms_median_max"] = [round(statistics.median(first_use), 1), round(max(first_use), 1)]

    report["hf_decode"] = timed(hf(1, 400))
    report["hf_chunk_128"] = timed(hf(128, 128), 6)
    report["decode"] = timed(decode)
    for n, start in ((32, 384), (100, 384), (128, 0), (128, 384), (128, 640)):
        report[f"chunk_{n}_after_{start}"] = timed(chunk(n, start))
    report["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
