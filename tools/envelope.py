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
from submission import VARIANTS
from twoclocks import engine
from twoclocks.metrics import latency_points

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13])
parser.add_argument("--trials", type=int, default=1)
parser.add_argument("--no-sharing", action="store_true", help="give every prompt unrelated tokens")
parser.add_argument("--overloads", type=float, nargs="+", default=[engine.OVERLOAD],
                    help="scheduler settings to compare against one shared baseline")
args = parser.parse_args()


def with_overload(value):
    def build(context):
        engine.OVERLOAD = value  # engines are built and run one at a time
        return engine.Engine(context)
    return build


settings = {f"overload {value}": value for value in args.overloads}
VARIANTS.update({name: with_overload(value) for name, value in settings.items()})

target = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                          attn_implementation="sdpa").to("cuda").eval()
context = SimpleNamespace(target=target, device="cuda", eos_id=target.config.eos_token_id, max_active=8)
totals = {(name, family): [] for name in settings for family in ("burst", "pressure")}
for seed in args.seeds:
    for family in ("burst", "pressure"):
        fixture = random_fixture(seed, pressure=family == "pressure", sharing=not args.no_sharing)
        _, summary = run_practice(context, {family: fixture}, ["baseline", *settings], args.trials)
        base = summary[family]["baseline"]
        for name in settings:
            ours = summary[family][name]
            points, speedup = latency_points(base, ours)
            totals[name, family].append(points)
            ratios = " ".join(f"{k[:-3]} {ours[k] / base[k]:.2f}" for k in base if k.endswith("_ms"))
            print(f"{family:8} seed {seed} {name} requests {len(fixture):2} exact {ours['exact_fraction']:.3f} "
                  f"speedup {speedup:.2f} points {points:5.2f}/20  ratios: {ratios}", flush=True)
for (name, family), points in totals.items():
    print(f"mean over seeds: {name} {family} {sum(points) / len(points):.2f} lowest {min(points):.2f}")
