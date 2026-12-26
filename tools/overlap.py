"""Do two pieces of work finish sooner side by side on two CUDA streams, with the same bits?

Uses random weights with the real layer sizes, and half the layers so that it fits
on a 4 GB laptop GPU. Nothing here is used by the engine.
"""
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks import lean as lean_module
from twoclocks.lean import FastDecodeStage, LeanModel, State

LAYERS, CACHED, CHUNK, TRIALS, WARMUPS = 14, 384, 128, 24, 4


def random_model():
    config = Qwen2Config(vocab_size=151936, hidden_size=1536, intermediate_size=8960, num_hidden_layers=LAYERS,
                         num_attention_heads=12, num_key_value_heads=2, tie_word_embeddings=True,
                         attn_implementation="sdpa")
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float16)
    with torch.device("cuda"):
        model = Qwen2ForCausalLM(config).eval()
    torch.set_default_dtype(torch.float32)
    return model


def skip_short_chunk_graphs():
    """Only full chunks, and single tokens for the self-check, are needed here. The rest would not fit."""
    build = lean_module.Stage.__init__

    def init(self, model, n, home=None):
        if home is None or n == 1:
            build(self, model, n, home)
    lean_module.Stage.__init__ = init


def decode_parts(lean, stage, state, token):
    """The engine's decode, yielding after every layer so that another job can launch."""
    n = state.length
    stage.load(state)
    stage.tokens.fill_(token)
    stage.positions.fill_(n)
    attend = stage.attend_all(n + 1)
    for i in range(lean.layer_count):
        stage.pieces[i]()
        attend(i)
        yield
    stage.pieces[-1]()
    stage.store(state, n, n + 1)
    yield


def chunk_parts(lean, state, ids):
    chunk = lean.begin(state, ids, False)
    for _ in range(lean.layer_count):
        lean.advance(chunk, 1)
        yield


def run(jobs, together):
    """Run (stream, parts) jobs. Returns when each job's GPU work ended, in ms."""
    torch.cuda.synchronize()
    ends, begin = [], time.perf_counter()

    def finish(stream):
        stream.synchronize()
        ends.append(1000 * (time.perf_counter() - begin))

    if together:
        live = list(jobs)
        while live:
            for job in list(live):
                with torch.cuda.stream(job[0]):
                    if next(job[1], "end") == "end":
                        live.remove(job)
        for stream, _ in jobs:
            finish(stream)
    else:
        for stream, parts in jobs:
            with torch.cuda.stream(stream):
                for _ in parts:
                    pass
            finish(stream)
    return ends


@torch.inference_mode()
def main():
    skip_short_chunk_graphs()
    FastDecodeStage.SLOTS = 1  # each decode here has a stage of its own
    lean = LeanModel(random_model(), "cuda")
    one, two = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(two):
        second = FastDecodeStage(lean, lean.single.stack)  # a second decode needs graphs of its own
    torch.cuda.synchronize()

    noise = torch.Generator("cuda").manual_seed(1)
    originals = [State(lean, 832) for _ in range(2)]
    for state in originals:
        state.kv.normal_(generator=noise)

    def fresh():
        lean.forget()
        second.forget()
        states = [State(lean, 832) for _ in range(2)]
        for state, original in zip(states, originals):
            state.kv.copy_(original.kv)
            state.length = CACHED
        return states

    ids = [(i * 7919) % 150000 for i in range(CHUNK)]
    pairs = {"decode + chunk": lambda s: [(one, decode_parts(lean, lean.single, s[0], 5)), (two, chunk_parts(lean, s[1], ids))],
             "decode + decode": lambda s: [(one, decode_parts(lean, lean.single, s[0], 5)), (two, decode_parts(lean, second, s[1], 9))]}
    print("decode kind", lean.decode_kind, flush=True)
    for name, jobs in pairs.items():
        expected = None
        for together in (False, True):
            times, same, largest = [], 0, 0.0
            for _ in range(TRIALS):
                states = fresh()
                times.append(run(jobs(states), together))
                got = torch.stack([s.kv for s in states])
                if expected is None:
                    expected = got.clone()
                same += torch.equal(got, expected)
                largest = max(largest, (got.float() - expected.float()).abs().max().item())
            done = [round(statistics.median(t[WARMUPS:]), 1) for t in zip(*times)]
            print(f"{name:15} {'together' if together else 'in turn':8} finished at {done} ms, "
                  f"same bits {same} of {TRIALS}, largest difference {largest:.4g}", flush=True)


if __name__ == "__main__":
    main()
