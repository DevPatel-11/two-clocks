"""The baseline's forward order must match the problem statement exactly."""
import unittest
from types import SimpleNamespace

import torch

from tests.helpers import tiny_context
from submission import make_engine
from twoclocks.engine import Request


class Tests(unittest.TestCase):
    def trace(self, requests, steps):
        """Run steps and return (cached length, input length) for every forward, by step."""
        context = tiny_context(dtype=torch.float32)
        model, calls = context.target, []

        def spy(input_ids, past_key_values, **kw):
            self.assertEqual(input_ids.shape[0], 1)
            calls.append((past_key_values.get_seq_length(), input_ids.shape[1]))
            return model(input_ids=input_ids, past_key_values=past_key_values, **kw)

        engine = make_engine(SimpleNamespace(**{**vars(context), "target": spy}), "baseline")
        out, emitted = [], []
        for n in range(steps):
            calls.clear()
            engine.step(requests if n == 0 else [], lambda rid, tok: emitted.append(rid))
            out.append(list(calls))
        return out, emitted, engine

    def test_decode_first_then_one_chunk(self):
        requests = [dict(request_id=r, arrival_ms=0, prompt_ids=[5] * n, output_tokens=k)
                    for r, n, k in (("a", 130, 3), ("b", 100, 2), ("c", 1, 1))]
        steps, emitted, engine = self.trace(requests, 6)
        self.assertEqual(steps, [
            [(0, 128)],            # a, first chunk
            [(128, 2)],            # a, final chunk and first token
            [(130, 1), (0, 100)],  # a decodes, then b prefills
            [(131, 1), (100, 1), (0, 1)],
            [],
            [],
        ])
        self.assertEqual(emitted, ["a", "a", "b", "a", "b", "c"])
        self.assertEqual(engine.active, [])

    def test_admits_at_most_eight_fifo(self):
        requests = [dict(request_id=str(i), arrival_ms=0, prompt_ids=[i + 1], output_tokens=2) for i in range(10)]
        _, _, engine = self.trace(requests, 1)
        self.assertEqual([r.id for r in engine.active], [str(i) for i in range(8)])
        self.assertEqual([r["request_id"] for r in engine.queue], ["8", "9"])

    def test_optimized_admits_short_outputs_first_within_a_bound(self):
        engine = make_engine(tiny_context(dtype=torch.float32), "optimized")
        ablation = make_engine(tiny_context(dtype=torch.float32), "ablation")
        rows = [("long", 0, 64), ("short", 100, 1), ("tie", 100, 1), ("late", 631, 1)]
        for e in (engine, ablation):
            e.queue.extend(Request(dict(request_id=r, arrival_ms=at, prompt_ids=[1], output_tokens=n)) for r, at, n in rows)
        self.assertEqual([engine.next_queued().id for _ in rows], ["short", "tie", "long", "late"])
        self.assertEqual([ablation.next_queued().id for _ in rows], [r[0] for r in rows])


if __name__ == "__main__":
    unittest.main()
