"""Every committed token must match the oracle, and the oracle must be right."""
import random
import unittest

import torch
from transformers import DynamicCache

from tests.helpers import public_fixture, random_fixture, tiny_context
from submission import VARIANTS, make_engine
from twoclocks.baseline import BaselineEngine
from twoclocks.driver import replay
from twoclocks.lean import LeanModel, State
from twoclocks.oracle import first_mismatch, oracle_tokens


def expected_tokens(context, fixture):
    return {r["request_id"]: oracle_tokens(context.target, context.device, r) for r in fixture}


def mismatches(expected, fixture, engine):
    """First wrong token index by request, for requests that are not exact."""
    out = replay(engine, fixture)["token_ids"]
    found = {rid: first_mismatch(want, out[rid]) for rid, want in expected.items()}
    return {rid: at for rid, at in found.items() if at is not None}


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
            fixture = public_fixture(name)
            expected = expected_tokens(self.context, fixture)
            for variant in VARIANTS:
                with self.subTest(name, variant=variant):
                    self.assertEqual(mismatches(expected, fixture, make_engine(self.context, variant)), {})

    def test_broken_engines_are_caught(self):
        fixture = public_fixture("burst")
        expected = expected_tokens(self.context, fixture)
        for broken in (SkipsAToken, SharesACache):
            with self.subTest(broken.__name__):
                self.assertNotEqual(mismatches(expected, fixture, broken(self.context)), {})


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class GpuFp16Tests(unittest.TestCase):
    """Same precision and device type as the judge, on the small model."""

    @torch.inference_mode()
    def test_lean_model_keeps_the_same_bits(self):
        """KV caches must equal Transformers' bit for bit, whatever the slicing."""
        context = tiny_context("cuda", torch.float16)
        lean, runs = LeanModel(context.target, "cuda"), []
        self.assertNotEqual(lean.decode_kind, "plain", "the fast decode failed its own check")
        # Ten requests, more than the decode stage has cache slots.
        for n, layers in ((1, 1), (127, 2), (128, 1), (129, 3), (300, 2), (768, 1), (2, 1), (64, 3), (200, 2), (257, 1)):
            prompt = [(7 * i * i + n) % 997 for i in range(n)]
            cache, state = DynamicCache(), State(lean, n + 6)
            for i in range(0, n, 128):
                context.target(input_ids=torch.tensor([prompt[i:i + 128]], device="cuda"),
                               past_key_values=cache, use_cache=True)
                chunk = lean.begin(state, prompt[i:i + 128], final=i + 128 >= n)
                while not lean.advance(chunk, layers):
                    pass
            runs.append((n, cache, state))
        for step in range(6):  # interleaved, so slots are taken over every time
            for n, cache, state in runs:
                out = context.target(input_ids=torch.tensor([[step + n]], device="cuda"),
                                     past_key_values=cache, use_cache=True).logits[0, -1]
                self.assertEqual(lean.decode(state, step + n), out.tolist().index(float(out.max())))
        for n, cache, state in runs:
            for i, layer in enumerate(cache.layers):
                self.assertTrue(torch.equal(state.kv[i, 0], layer.keys), f"keys, prompt {n}, layer {i}")
                self.assertTrue(torch.equal(state.kv[i, 1], layer.values), f"values, prompt {n}, layer {i}")

    @torch.inference_mode()
    def test_every_chunk_length_keeps_the_same_bits(self):
        """Each length has its own graphs, and they share buffers."""
        context = tiny_context("cuda", torch.float16)
        lean = LeanModel(context.target, "cuda")
        for start in (0, 128, 640):
            prompt = [(11 * i * i + start) % 997 for i in range(start + 128)]
            for n in random.Random(start).sample(range(1, 129), 128):
                cache, state = DynamicCache(), State(lean, start + n)
                for i in range(0, start + n, 128):
                    piece = prompt[i:min(i + 128, start + n)]
                    out = context.target(input_ids=torch.tensor([piece], device="cuda"), past_key_values=cache,
                                         use_cache=True, logits_to_keep=1).logits[0, -1]
                    chunk = lean.begin(state, piece, final=i + 128 >= start + n)
                    while not lean.advance(chunk, 1):
                        pass
                self.assertEqual(lean.first_token(chunk), out.tolist().index(float(out.max())), f"{n} after {start}")
                for i, layer in enumerate(cache.layers):
                    self.assertTrue(torch.equal(state.kv[i, 0], layer.keys), f"keys, {n} after {start}")
                    self.assertTrue(torch.equal(state.kv[i, 1], layer.values), f"values, {n} after {start}")

    def check(self, fixtures):
        context = tiny_context("cuda", torch.float16)
        for fixture in fixtures:
            expected = expected_tokens(context, fixture)
            for variant in VARIANTS:
                with self.subTest(variant=variant, requests=len(fixture)):
                    self.assertEqual(mismatches(expected, fixture, make_engine(context, variant)), {})

    def test_public_burst(self):
        self.check([public_fixture("burst")])

    def test_public_pressure(self):
        self.check([public_fixture("pressure")])

    def test_chunk_reuse_is_exact(self):
        context = tiny_context("cuda", torch.float16)
        rng = random.Random(3)
        base = [rng.randrange(997) for _ in range(768)]
        near = base[:300] + [(base[300] + 1) % 997] + base[301:]
        prompts = [base, base, base[:256], base[:256], base[:384], base[:300], base[:300], near, base[:128], base[:1]]
        fixture = [dict(request_id=f"r{i}", arrival_ms=5 * i, prompt_ids=p, output_tokens=6)
                   for i, p in enumerate(prompts)]
        expected = expected_tokens(context, fixture)
        for variant in ("optimized", "ablation"):
            engine = make_engine(context, variant)
            self.assertEqual(mismatches(expected, fixture, engine), {})
            # Chunks computed: 6 for base, 3 final-token repeats (256, 384, 128),
            # 1 short tail (300), 4 after the changed token, 1 for the single token.
            self.assertEqual(engine.chunks.misses, 15)
            self.assertGreater(engine.chunks.hits, 15)

    def test_random_burst(self):
        self.check([random_fixture(seed) for seed in range(2)])

    def test_random_pressure(self):
        self.check([random_fixture(seed, pressure=True) for seed in range(2)])


if __name__ == "__main__":
    unittest.main()
