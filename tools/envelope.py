"""Score the optimized engine on random traces drawn from the official limits.

This stands in for the private suite. It runs one trial per trace by default,
so expect some noise. Run it on a T4.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practice import load_context, run_practice
from tests.helpers import random_fixture
from submission import VARIANTS
from twoclocks import engine
from twoclocks.metrics import latency_points

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13])
parser.add_argument("--trials", type=int, default=1)
parser.add_argument("--no-sharing", action="store_true", help="give every prompt unrelated tokens")
parser.add_argument("--spread", type=int, default=300, help="latest release time in ms, up to 5000")
parser.add_argument("--settings", nargs="+", default=["default"],
                    help="scheduler settings to compare on one shared baseline, such as TOKEN_WAIT_MS=0")
args = parser.parse_args()
defaults = {k: getattr(engine, k) for k in ("GAP_TARGET_MS", "OVERLOAD", "TOKEN_WAIT_MS")}


def with_settings(text):
    changes = {} if text == "default" else {k: float(v) for k, v in (c.split("=") for c in text.split(","))}
    assert changes.keys() <= defaults.keys(), f"unknown setting in {text}"

    def build(context):
        vars(engine).update({**defaults, **changes})  # engines are built and run one at a time
        return engine.Engine(context)
    return build


settings = args.settings
VARIANTS.update({name: with_settings(name) for name in settings})
context = load_context()
totals = {(name, family): [] for name in settings for family in ("burst", "pressure")}
for seed in args.seeds:
    for family in ("burst", "pressure"):
        fixture = random_fixture(seed, pressure=family == "pressure", sharing=not args.no_sharing,
                                 spread_ms=args.spread)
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
