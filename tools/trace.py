"""Replay one workload and show every scheduling decision with its timestamps.

"mini" is our guess at the live check: four short burst requests, then four
steady streams followed by two long prompts. Use --random for a tiny local model.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from practice import WARMUP, load_context
from tests.helpers import public_fixture, tiny_context
from twoclocks import engine
from twoclocks.driver import replay
from twoclocks.metrics import summarize
from twoclocks.oracle import oracle_tokens


def traced(base):
    """Record what `base` does without changing what it decides."""
    class Traced(base):
        def __init__(self, context):
            super().__init__(context)
            self.events, self.counts = [], Counter()

        def note(self, start, what, request, detail=""):
            self.events.append((start, engine._now_ms(), what, request.id, detail))

        def next_queued(self):
            first = self.queue[0]
            request = super().next_queued()
            self.counts["admitted ahead of an earlier arrival"] += request is not first
            return request

        def reuse(self, request, emit):
            start, before = engine._now_ms(), self.chunks.hits
            super().reuse(request, emit)
            if self.chunks.hits > before:
                self.counts["prefill chunks copied"] += self.chunks.hits - before
                self.note(start, "copy", request, f"{self.chunks.hits - before} chunks")

        def prefill(self, request, layers, emit):
            start, resumed = engine._now_ms(), request.chunk is not None
            super().prefill(request, layers, emit)
            paused = request.chunk is not None
            self.counts["prefill chunks computed"] += not paused and not (request.decoding and request.chunk is None and self.copied(start))
            self.counts["prefill pauses"] += paused
            self.note(start, "prefill", request, f"{'resumed ' * resumed}{'paused at layer %d' % request.chunk.layer if paused else 'chunk done'}")

        def copied(self, start):
            return bool(self.events) and self.events[-1][2] == "copy" and self.events[-1][0] >= start

        def decode(self, request, emit):
            start = engine._now_ms()
            oldest = min((r for r in self.active if r.decoding and r.remaining), key=lambda r: r.committed_at)
            super().decode(request, emit)
            self.counts["decodes"] += 1
            self.counts["decodes out of turn, to finish a stream"] += request is not oldest
            self.note(start, "decode", request, f"{request.remaining} left")
    return Traced


def mini(inputs):
    steady = [r for r in inputs["pressure"] if r["steady"]]
    late = [r for r in inputs["pressure"] if not r["steady"]]
    return {"mini burst": sorted(inputs["burst"], key=lambda r: len(r["prompt_ids"]))[:4],
            "mini pressure": steady + late[:2]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workload", choices=["mini", "burst", "pressure"], default="mini")
    parser.add_argument("--variant", choices=["optimized", "ablation"], default="optimized")
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--events", type=int, default=25, help="how many decisions to print")
    parser.add_argument("--out", type=Path, help="also write every decision and commit time as JSON")
    parser.add_argument("--random", action="store_true")
    args = parser.parse_args()
    if args.random:
        context = tiny_context("cuda" if torch.cuda.is_available() else "cpu", torch.float16)
        inputs = {name: public_fixture(name) for name in ("burst", "pressure")}
    else:
        context, inputs = load_context(), json.loads(args.inputs.read_text(encoding="utf-8"))
    workloads = mini(inputs) if args.workload == "mini" else {args.workload: inputs[args.workload]}
    make = traced({"optimized": engine.Engine, "ablation": engine.BaselineOrderEngine}[args.variant])
    replay(make(context), WARMUP)
    saved = {}
    for name, fixture in workloads.items():
        expected = {r["request_id"]: oracle_tokens(context.target, context.device, r) for r in fixture}
        eng = make(context)
        zero = engine._now_ms()
        trial = replay(eng, fixture)
        print(f"\n== {name}, {args.variant}")
        for start, end, what, rid, detail in eng.events[:args.events]:
            print(f"{start - zero:8.1f} ms  +{end - start:5.1f}  {what:7} {rid:4} {detail}")
        print("counters:", dict(eng.counts))
        for rid, times in trial["commit_ms"].items():
            gaps = [b - a for a, b in zip(times, times[1:])]
            exact = trial["token_ids"][rid] == expected[rid]
            print(f"  {rid:4} {'exact' if exact else 'WRONG'}  arrived {trial['scheduled_arrival_ms'][rid]:7.1f}  "
                  f"first token {times[0]:7.1f}  last {times[-1]:7.1f}  worst gap {max(gaps, default=0):5.1f}")
        print("summary:", {k: round(v, 3) for k, v in summarize(fixture, trial, expected).items()})
        saved[name] = {"counters": eng.counts, "trial": trial,
                       "events": [(round(s - zero, 3), round(e - zero, 3), *rest) for s, e, *rest in eng.events]}
    if args.out:
        args.out.write_text(json.dumps(saved) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
