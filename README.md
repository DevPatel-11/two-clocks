# Drafts on Two Clocks

Status: the target-only baseline is done. The optimized and ablation engines are not written yet.

## Run on a Colab T4

Open `colab.ipynb` in Colab, select a T4 GPU, upload `two-clocks.zip` to `/content`, and run every cell.

Once the environment is set up, this one command reproduces `results/practice.json`:

```bash
python benchmark/prepare_inputs.py --out public-inputs.json && python practice.py
```

## Test locally

These use small random models and download nothing. The GPU test is skipped without CUDA.

```bash
python -m unittest tests.test_contract tests.test_schedule tests.test_exact
```

`python tools/fullsize_check.py` runs both traces on a random model of the real size, to check memory.

## Where things are

| File | What it does |
| --- | --- |
| `submission.py` | Judge adapter, `make_engine(context, variant)` |
| `twoclocks/baseline.py` | FIFO baseline: decode every stream, then one 128-token prefill chunk |
| `twoclocks/oracle.py` | Expected tokens: each request run alone |
| `twoclocks/greedy.py` | Argmax with the lowest ID winning ties |
| `twoclocks/driver.py` | Replay, pressure trigger, contract checks, timestamps |
| `twoclocks/metrics.py` | p95 TTFT, p95 worst gap, makespan, exact fraction |
| `practice.py` | Runs the public workloads and writes the raw JSON |

`benchmark/`, `public-workloads.json` and `adapter-canary.json` are unchanged copies from the participant kit.
