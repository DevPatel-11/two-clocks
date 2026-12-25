"""Driver, metrics, canary and tie-rule checks. No model needed."""
import json
import time
import unittest
from types import SimpleNamespace

import torch

from tests.helpers import ROOT, tiny_context
from submission import make_engine
from twoclocks.driver import ContractViolation, ReplayTimeout, replay
from twoclocks.greedy import lowest_argmax
from twoclocks.metrics import p95, summarize


def req(rid, at=0, n=1, prompt=(1,), **extra):
    return dict(request_id=rid, arrival_ms=at, prompt_ids=list(prompt), output_tokens=n, **extra)


class Echo:
    """Commits one token per live request per step and records what it was given."""

    def __init__(self):
        self.live, self.seen = {}, []

    def step(self, arrivals, emit):
        self.seen.append(arrivals)
        self.live.update({r["request_id"]: r["output_tokens"] for r in arrivals})
        for rid in [r for r, n in self.live.items() if n]:
            self.live[rid] -= 1
            emit(rid, 7)
        time.sleep(0.001)


def engine_of(fn):
    return SimpleNamespace(step=fn)


class CanaryTarget:
    """Serves the kit's synthetic logits and checks the engine feeds tokens back."""

    def __init__(self, fixture):
        self.rows = torch.tensor(fixture["next_token_logits"], dtype=torch.float32)
        self.stream = fixture["request"]["prompt_ids"] + fixture["expected_token_ids"]
        self.prompt_length = len(fixture["request"]["prompt_ids"])
        self.used = 0

    def __call__(self, input_ids, **_):
        ids = input_ids[0].tolist()
        assert ids == self.stream[self.used:self.used + len(ids)], "wrong token fed to the model"
        self.used += len(ids)
        return SimpleNamespace(logits=self.rows[self.used - self.prompt_length][None, None])


class Tests(unittest.TestCase):
    def test_canary(self):
        fixture = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
        context = SimpleNamespace(target=CanaryTarget(fixture), device="cpu",
                                  eos_id=fixture["eos_id"], max_active=8)
        out = replay(make_engine(context, "baseline"), [fixture["request"]])
        self.assertEqual(out["token_ids"]["adapter-canary"], fixture["expected_token_ids"])

    def test_idle_step_does_nothing(self):
        context = tiny_context("cpu", torch.float32)
        for variant in ("baseline", "optimized", "ablation"):
            with self.subTest(variant):
                make_engine(context, variant).step([], lambda *a: self.fail("emitted while idle"))

    def test_lowest_id_wins_ties(self):
        for device in ["cpu"] + ["cuda"] * torch.cuda.is_available():
            logits = torch.zeros(151936, dtype=torch.float16, device=device)
            logits[[140000, 90001, 517]] = 3.0
            self.assertEqual(lowest_argmax(logits), 517)
        with self.assertRaises(FloatingPointError):
            lowest_argmax(torch.tensor([1.0, float("nan")]))

    def test_arrivals_ordered_once_and_without_steady(self):
        engine = Echo()
        out = replay(engine, [req("c", 20), req("a", 0, 3), req("b", 0), req("d", 20)])
        flat = [r for batch in engine.seen for r in batch]
        self.assertEqual([r["request_id"] for r in flat], ["a", "b", "c", "d"])
        self.assertEqual(set(flat[0]), {"request_id", "arrival_ms", "prompt_ids", "output_tokens"})
        self.assertGreaterEqual(out["commit_ms"]["c"][0], 20)

    def test_trigger_is_first_fourth_token(self):
        engine = Echo()
        out = replay(engine, [req("s0", n=12, steady=True), req("s1", n=12, steady=True),
                              req("p0", 0), req("p1", 5)])
        fourth = min(out["commit_ms"][s][3] for s in ("s0", "s1"))
        self.assertEqual(out["scheduled_arrival_ms"]["p0"], fourth)
        self.assertEqual(out["scheduled_arrival_ms"]["p1"], fourth + 5)

    def test_contract_violations(self):
        bad = {
            "over budget": lambda a, emit: [emit("x", 1) for _ in range(3)],
            "nine in a step": lambda a, emit: [emit("y", 1) for _ in range(9)],
            "unknown request": lambda a, emit: emit("nope", 1),
            "tensor token": lambda a, emit: emit("x", torch.tensor(1)),
        }
        for name, fn in bad.items():
            with self.subTest(name), self.assertRaises(ContractViolation):
                replay(engine_of(fn), [req("x", n=2), req("y", n=20)])

    def test_stalled_engine_times_out(self):
        with self.assertRaises(ReplayTimeout):
            replay(engine_of(lambda a, emit: time.sleep(0.005)), [req("x")], deadline_ms=30)

    def test_p95_matches_published_examples(self):
        self.assertEqual(p95(list(range(1, 13))), 12)
        self.assertEqual(p95([3, 1, 4, 2]), 4)
        self.assertEqual(p95(list(range(1, 21))), 19)
        self.assertEqual(p95([5]), 5)

    def test_summary_by_hand(self):
        fixture = [req("s", n=3, steady=True), req("p", n=1)]
        trial = {"token_ids": {"s": [1, 2, 3], "p": [9]},
                 "scheduled_arrival_ms": {"s": 0.0, "p": 10.0},
                 "commit_ms": {"s": [5.0, 7.0, 30.0], "p": [50.0]}}
        self.assertEqual(summarize(fixture, trial, {"s": [1, 2, 3], "p": [8]}),
                         {"exact_fraction": 0.5, "makespan_ms": 50.0,
                          "p95_ttft_ms": 40.0, "p95_worst_gap_ms": 23.0})


if __name__ == "__main__":
    unittest.main()
