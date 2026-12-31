# Drafts on Two Clocks

An exact-output serving engine for Qwen2.5-1.5B on one T4. It has three parts:

1. **Cheaper passes.** Everything between two attention calls is captured once as a CUDA graph and replayed. Each running request also keeps its attention cache ready to use, so switching between requests copies nothing. FP16 results stay bit-identical, and the engine checks that at startup before it uses its fastest decode.
2. **Deadline scheduling.** Each stream has a deadline for its next token. Spare time goes to prefill, which can pause between layers, or to the stream closest to finishing. Queued requests with short outputs are admitted a little early, because they free a slot sooner.
3. **Chunk reuse.** A prefill chunk is copied when an earlier request in the same replay had the same tokens up to that point.

Requests are never batched together. On a T4, none of 768 batched decodes matched the reference bits. None of them chose a different token either, but one wrong token would lose a trace's latency points, so we did not take that risk.

| Variant | Model passes and chunk reuse | Order of work |
| --- | --- | --- |
| `baseline` | Transformers, no reuse | Fixed |
| `ablation` | Ours | Fixed, same as the baseline |
| `optimized` | Ours | Deadline scheduler and short-first admission |

## Results

Public workloads on a Colab T4, 31 December, median of three trials. Every token matches the reference. The raw trials are in `results/practice.json`.

| | `baseline` | `ablation` | `optimized` | Speedup |
| --- | --- | --- | --- | --- |
| Burst p95 time to first token | 8,516 ms | 3,903 ms | 3,602 ms | 2.36x |
| Pressure p95 worst gap | 392 ms | 165 ms | 147 ms | 2.67x |
| Pressure p95 time to first token | 12,417 ms | 6,233 ms | 6,188 ms | |
| Burst makespan | 12,003 ms | 5,876 ms | 5,832 ms | |
| Pressure makespan | 13,810 ms | 7,201 ms | 7,293 ms | |
| Peak memory, Burst / Pressure | 3,044 / 3,058 MiB | 6,866 / 6,975 MiB | 6,866 / 6,965 MiB | |

On 16 random traces that were not used for tuning, every token was exact. The speedup was 2.07x to 3.16x on Burst and 1.72x to 2.62x on Pressure, with one trial each (`results/random-traces.txt`).

Times vary between Colab sessions, and within one: a decode got about 9% slower as the GPU warmed up. The baseline always runs first, so this should not flatter our speedup. Our fastest baseline so far, on 25 December, took 7,910 ms and 362 ms. Against it, the times above would give 2.20x and 2.47x.

**What the decode change did.** The old decode copied a request's whole attention cache each time the engine switched requests. Its cost grew with the prompt, and a benchmark on one request could not show it. In one session on 26 December, removing the copy cut Burst p95 time to first token from 3,932 to 3,550 ms and the Pressure p95 worst gap from 183 to 156 ms (`results/decode-versions.txt`).

Every prefill chunk length has its own graphs. All public prompts are multiples of 128 tokens, so this does not show above. On random traces with other lengths it cut Burst p95 time to first token by 4 to 13% (`results/short-chunks.txt`). Setup takes about 13 s and about 5.3 GiB of GPU memory in total. PyTorch's peak counter shows about 7 GiB with the model, and misses the memory the driver holds for the graphs.

## Run on a Colab T4

Open `colab.ipynb` in Colab, select a T4 GPU and run every cell. It clones this repository, so there is nothing to upload.

Or run the same steps yourself on a T4 runtime. To test one exact commit, run `git checkout <sha>` after the `cd`.

```bash
git clone https://github.com/DevPatel-11/two-clocks.git
cd two-clocks
python benchmark/setup_t4.py
```

After that, this one command reproduces `results/practice.json`:

```bash
python benchmark/prepare_inputs.py --out public-inputs.json && python practice.py
```

## Test locally

These use small random models and download nothing. The GPU test is skipped without CUDA.

```bash
python -m unittest tests.test_contract tests.test_schedule tests.test_exact
```

Other tools:

| Command | Use |
| --- | --- |
| `python tools/canary.py` | The organizers' official four-token test case, for every variant |
| `python tools/trace.py` | Every scheduling decision with timestamps and counters. The default is a small trace like the live check |
| `python tools/choices.py` | Measures chunk reuse, and what batching does to the bits. Saved output: `results/design-choices.txt` |
| `python tools/version_times.py` | Times two versions of the engine on the same random traces |
| `python tools/probe.py` | Cost of each pass, and whether caches are bit-identical |
| `python tools/profile_decode.py` | GPU kernels inside one decode |
| `python tools/envelope.py` | Scores random traces drawn from the official limits. Saved output: `results/random-traces.txt` |
| `python tools/speculation.py` | Would guessing several tokens per pass be faster, and still exact? Not used. Saved output: `results/speculation-t4.txt` |
| `python tools/overlap.py` | Would two passes on two CUDA streams be faster? Not used. Saved output: `results/overlap-laptop.txt` |
| `python tools/simulate.py` | Tries scheduler settings on a virtual clock |
| `python tools/gaps.py results/practice.json` | Explains the worst streaming gaps |
| `python tools/fullsize_check.py` | Memory check on a random model of the real size |

## Where things are

| File | What it does |
| --- | --- |
| `submission.py` | Judge adapter, `make_engine(context, variant)` |
| `twoclocks/baseline.py` | FIFO baseline: decode every stream, then one 128-token prefill chunk |
| `twoclocks/engine.py` | Optimized and ablation engines: scheduler and chunk reuse |
| `twoclocks/lean.py` | Graph-based passes with the reference's bits |
| `twoclocks/oracle.py` | Expected tokens: each request run alone |
| `twoclocks/greedy.py` | Argmax with the lowest ID winning ties |
| `twoclocks/driver.py` | Replay, pressure trigger, contract checks, timestamps |
| `twoclocks/metrics.py` | p95 TTFT, p95 worst gap, makespan, exact fraction |
| `practice.py` | Runs the public workloads and writes the raw JSON |

`benchmark/`, `public-workloads.json` and `adapter-canary.json` are unchanged copies from the participant kit.
