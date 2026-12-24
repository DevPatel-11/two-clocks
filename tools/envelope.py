"""Score the optimized engine on random traces drawn from the official limits.

This stands in for the private suite. It runs one trial per trace by default,
so expect some noise. Run it on a T4.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practice import TARGET, TARGET_REVISION, run_practice
from tests.helpers import random_fixture
from twoclocks.metrics import latency_points

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13])
parser.add_argument("--trials", type=int, default=1)
parser.add_argument("--no-sharing", action="store_true", help="give every prompt unrelated tokens")
args = parser.parse_args()

target = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                          attn_implementation="sdpa").to("cuda").eval()
context = SimpleNamespace(target=target, device="cuda", eos_id=target.config.eos_token_id, max_active=8)
totals = {"burst": [], "pressure": []}
for seed in args.seeds:
    for family in totals:
        fixture = random_fixture(seed, pressure=family == "pressure", sharing=not args.no_sharing)
        _, summary = run_practice(context, {family: fixture}, ["baseline", "optimized"], args.trials)
        base, ours = summary[family]["baseline"], summary[family]["optimized"]
        points, speedup = latency_points(base, ours)
        totals[family].append(points)
        ratios = " ".join(f"{k[:-3]} {ours[k] / base[k]:.2f}" for k in base if k.endswith("_ms"))
        print(f"{family:8} seed {seed} requests {len(fixture):2} exact {ours['exact_fraction']:.3f} "
              f"speedup {speedup:.2f} points {points:5.2f}/20  ratios: {ratios}", flush=True)
print({k: round(sum(v) / len(v), 2) for k, v in totals.items()})
