"""Time the optimized engine on fixed random traces, to compare two versions.

Run it from each version's folder on the same T4, alternating between them.
"""
import statistics
import sys

sys.path.insert(0, ".")
from practice import WARMUP, load_context
from submission import make_engine
from tests.helpers import random_fixture
from twoclocks.driver import replay
from twoclocks.metrics import p95
ctx = load_context()
replay(make_engine(ctx, "optimized"), WARMUP)
for seed in (40, 41, 42):
    for pressure in (False, True):
        fx = random_fixture(seed, pressure=pressure, sharing=False, spread_ms=5000)
        rows = []
        for _ in range(2):
            t = replay(make_engine(ctx, "optimized"), fx)
            a, c = t["scheduled_arrival_ms"], t["commit_ms"]
            row = [p95([c[r][0] - a[r] for r in a])]
            if pressure:
                row.append(p95([max(y - x for x, y in zip(c[r["request_id"]], c[r["request_id"]][1:])) for r in fx if r.get("steady")]))
            rows.append(row)
        print("AB", sys.argv[1] if len(sys.argv) > 1 else "", seed, "pressure" if pressure else "burst", "ttft/gap", [round(statistics.median(x), 1) for x in zip(*rows)], [[round(v) for v in r] for r in rows], "short", sum(len(r["prompt_ids"]) % 128 != 0 for r in fx), "of", len(fx), flush=True)
