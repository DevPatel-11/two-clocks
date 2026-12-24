"""Try scheduling policies on a virtual clock. Runs the real engine and driver.

Costs are in ms and should come from tools/probe.py on a T4.
"""
import argparse
import itertools
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.helpers import public_fixture, random_fixture
from twoclocks import driver, engine
from twoclocks.baseline import BaselineEngine
from twoclocks.metrics import latency_points, summarize

clock = SimpleNamespace(now=0.0)
fake_time = SimpleNamespace(perf_counter=lambda: clock.now / 1000,
                            sleep=lambda s: setattr(clock, "now", clock.now + 1000 * s + 1e-6))
driver.time = engine.time = fake_time


class FakeState:
    def __init__(self, model, capacity):
        self.length = 0


engine.State = FakeState


class FakeModel:
    layer_count = 28

    def __init__(self, costs):
        self.costs = costs

    def begin(self, state, ids, final=True):
        return SimpleNamespace(state=state, n=len(ids), layer=0)

    def advance(self, chunk, layers):
        ran = min(layers, 28 - chunk.layer)
        chunk.layer += ran
        clock.now += ran / 28 * self.costs.chunk(chunk.n)
        if chunk.layer == 28:
            chunk.state.length += chunk.n
        return chunk.layer == 28

    def first_token(self, chunk):
        return 0

    def decode(self, state, token):
        clock.now += self.costs.decode
        return 0

    def snapshot(self, state, start, end):
        return end - start

    def restore(self, state, saved):
        state.length += saved

    def wait(self):
        pass


class FakeTarget:
    def __init__(self, costs):
        self.costs = costs

    def __call__(self, input_ids, **_):
        n = input_ids.shape[1]
        clock.now += self.costs.hf_decode if n == 1 else self.costs.hf_chunk(n)
        return SimpleNamespace(logits=torch.zeros(1, 1, 4))


def run(eng, fixture):
    clock.now = 0.0
    out = driver.replay(eng, fixture)
    return summarize(fixture, out, out["token_ids"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decode", type=float, default=20)
    p.add_argument("--hf-decode", type=float, default=38)
    p.add_argument("--chunk", type=float, default=28)
    p.add_argument("--short-chunk", type=float, default=32, help="any chunk under 128 tokens")
    p.add_argument("--hf-chunk", type=float, default=36)
    p.add_argument("--no-sharing", action="store_true", help="give every prompt unrelated tokens")
    p.add_argument("--traces", type=int, default=12)
    p.add_argument("--gaps", type=float, nargs="+", default=[60, 80, 100, 130, 160])
    p.add_argument("--overloads", type=float, nargs="+", default=[1.2, 1.5, 2.0])
    a = p.parse_args()
    costs = SimpleNamespace(decode=a.decode, hf_decode=a.hf_decode, hf_chunk=lambda n: a.hf_chunk,
                            chunk=lambda n: a.chunk if n == 128 else a.short_chunk)
    context = SimpleNamespace(target=FakeTarget(costs), device="cpu", eos_id=0, max_active=8)
    model = FakeModel(costs)
    burst = [public_fixture("burst")] + [random_fixture(s, sharing=not a.no_sharing) for s in range(a.traces)]
    pressure = [public_fixture("pressure")] + [random_fixture(s, pressure=True, sharing=not a.no_sharing) for s in range(a.traces)]
    base = {id(f): run(BaselineEngine(context), f) for f in burst + pressure}

    def score(make):
        rows = [[latency_points(base[id(f)], run(make(), f)) for f in family] for family in (burst, pressure)]
        return "  ".join(f"{name} mean {statistics.mean(r[0] for r in row):5.2f} min {min(r[0] for r in row):5.2f} "
                         f"public x{row[0][1]:.2f}" for name, row in zip(("burst", "pressure"), rows))

    print("public baseline", {k: round(v) for k, v in base[id(burst[0])].items()},
          {k: round(v) for k, v in base[id(pressure[0])].items()})
    print(f"{'ablation':22}", score(lambda: engine.BaselineOrderEngine(context, model)))
    for gap, over in itertools.product(a.gaps, a.overloads):
        engine.GAP_TARGET_MS, engine.OVERLOAD = gap, over
        print(f"gap {gap:4.0f} overload {over:3.1f}  ", score(lambda: engine.Engine(context, model)))


if __name__ == "__main__":
    main()
