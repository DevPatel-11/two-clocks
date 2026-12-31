"""Run the public practice workloads and write the raw trials as JSON."""
import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers

from submission import make_engine
from twoclocks.driver import replay
from twoclocks.metrics import summarize
from twoclocks.oracle import first_mismatch, oracle_tokens

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
WARMUP = [
    {"request_id": "w0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "w1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


def run_variant(context, variant, fixture, trials):
    """Warm up, then replay the fixture with fresh engine state each time."""
    replay(make_engine(context, variant), WARMUP)
    records = []
    for _ in range(trials):
        engine = make_engine(context, variant)
        cuda = context.device == "cuda"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        trial = replay(engine, fixture)
        trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
        records.append(trial)
    return records


def run_practice(context, inputs, variants, trials=3):
    expected = {name: {r["request_id"]: oracle_tokens(context.target, context.device, r) for r in fixture}
                for name, fixture in inputs.items()}
    workloads, summary = {name: {} for name in inputs}, {name: {} for name in inputs}
    # Our engines keep their buffers between replays. Running a whole variant at a time
    # finishes the baseline before they exist, so its peak memory is its own.
    for variant in variants:
        for name, fixture in inputs.items():
            records = run_variant(context, variant, fixture, trials)
            for n, trial in enumerate(records):
                for rid, want in expected[name].items():
                    at = first_mismatch(want, trial["token_ids"][rid])
                    if at is not None:
                        print(f"MISMATCH {name}/{variant} trial {n} {rid}: first differs at token {at}")
            rows = [summarize(fixture, t, expected[name]) for t in records]
            merged = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
            merged["exact_fraction"] = min(r["exact_fraction"] for r in rows)
            merged["peak_allocated_mib"] = max(t["peak_allocated_mib"] for t in records)
            workloads[name][variant] = {"trials": records}
            summary[name][variant] = merged
    return workloads, summary


def load_context():
    """The same target and context the judge provides."""
    target = transformers.Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()
    return SimpleNamespace(target=target, device="cuda", eos_id=target.config.eos_token_id, max_active=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--variants", nargs="+", default=["baseline", "optimized", "ablation"])
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    gpu = torch.cuda.get_device_name(0)
    if gpu.split()[-1] != "T4":
        print(f"WARNING: running on {gpu}. Submitted measurements must come from a Colab T4.")
    context = load_context()

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    workloads, summary = run_practice(context, inputs, args.variants, args.trials)
    environment = {"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__,
                   "target_revision": TARGET_REVISION}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"environment": environment, "workloads": workloads}) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Raw trials written to {args.out}")


if __name__ == "__main__":
    main()
