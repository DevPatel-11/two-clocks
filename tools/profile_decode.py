"""Show where one decode's time goes: CPU launch by part, and GPU kernels."""
import argparse
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv, args = [sys.argv[0]], sys.argv[1:]
from tools.probe import load
from twoclocks.lean import LeanModel, State


@torch.inference_mode()
def main():
    lean = LeanModel(load("--random" in args), "cuda")
    state = State(lean, 832)
    for i in range(3):
        lean.advance(lean.begin(state, list(range(1, 129)), False), 99)
    lean.decode(state, 5)
    stage, end = lean.single, state.length + 1

    def cost(fn, n=200):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for k in range(n):
            fn()
            if k % 20 == 19:  # keep the launch queue from filling up
                pause = time.perf_counter()
                torch.cuda.synchronize()
                start += time.perf_counter() - pause
        return (time.perf_counter() - start) / n * 1e6

    print("launch us: replay %.0f  attention+copy %.0f  sdpa only %.0f  views only %.0f" % (
        cost(stage.pieces[5]), cost(lambda: stage.attend(5, end, None)),
        cost(lambda: lean.attend(5, stage.query, stage.kv, end, None)),
        cost(lambda: (stage.kv[5, 0, :, :, :end], stage.kv[5, 1, :, :, :end]))))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        lean.decode(state, 5)
    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    print(f"GPU busy {sum(e.device_time for e in kernels) / 1000:.1f} ms over {len(kernels)} events")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        stage.attend(5, end, None)
    print("one attention:", [(e.name[:60], round(e.device_time)) for e in prof.events()
                             if e.device_type == torch.autograd.DeviceType.CUDA])
    print("aten ops:", [e.name for e in prof.events() if e.name.startswith("aten::")])


main()
