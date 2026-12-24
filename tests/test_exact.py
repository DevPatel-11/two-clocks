"""Every committed token must match the oracle, and the oracle must be right."""
import unittest

import torch

from tests.helpers import public_fixture, random_fixture, tiny_context
from submission import make_engine
from twoclocks.baseline import BaselineEngine
from twoclocks.driver import replay
from twoclocks.oracle import first_mismatch, oracle_tokens


def mismatches(context, fixture, engine):
    out = replay(engine, fixture)["token_ids"]
    found = {}
    for r in fixture:
        at = first_mismatch(oracle_tokens(context.target, context.device, r), out[r["request_id"]])
        if at is not None:
            found[r["request_id"]] = at
    return found


class SkipsAToken(BaselineEngine):
    """Broken on purpose: drops the last prompt token of long prompts."""

    def step(self, arrivals, emit):
        for r in arrivals:
            if len(r["prompt_ids"]) > 128:
                r["prompt_ids"] = r["prompt_ids"][:-1]
        super().step(arrivals, emit)


class SharesACache(BaselineEngine):
    """Broken on purpose: two requests write to one KV cache."""

    def step(self, arrivals, emit):
        super().step(arrivals, emit)
        if len(self.active) > 1:
            self.active[1].cache = self.active[0].cache


class CpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = tiny_context()

    @torch.inference_mode()
    def test_oracle_matches_cache_free_recompute(self):
        """Full recompute in float64, with no KV cache, chunking or shared code."""
        seen = set()
        for r in random_fixture(1)[:8]:
            ids = list(r["prompt_ids"])
            want = []
            for _ in range(min(r["output_tokens"], 16)):
                row = self.context.target(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].tolist()
                want.append(row.index(max(row)))
                ids.append(want[-1])
            got = oracle_tokens(self.context.target, "cpu", {**r, "output_tokens": len(want)})
            self.assertEqual(got, want)
            seen.update(want)
        self.assertGreater(len(seen), 20, "outputs too repetitive for this test to mean much")

    def test_public_shapes(self):
        for name in ("burst", "pressure"):
            with self.subTest(name):
                self.assertEqual(mismatches(self.context, public_fixture(name),
                                            make_engine(self.context, "baseline")), {})

    def test_broken_engines_are_caught(self):
        for broken in (SkipsAToken, SharesACache):
            with self.subTest(broken.__name__):
                self.assertNotEqual(mismatches(self.context, public_fixture("burst"), broken(self.context)), {})


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class GpuFp16Tests(unittest.TestCase):
    """Same precision and device type as the judge, on the small model."""

    def test_public_and_envelope_traces(self):
        context = tiny_context("cuda", torch.float16)
        traces = {name: public_fixture(name) for name in ("burst", "pressure")}
        for seed in range(3):
            traces[f"random burst {seed}"] = random_fixture(seed)
            traces[f"random pressure {seed}"] = random_fixture(seed, pressure=True)
        for name, fixture in traces.items():
            with self.subTest(name):
                self.assertEqual(mismatches(context, fixture, make_engine(context, "baseline")), {})


if __name__ == "__main__":
    unittest.main()
