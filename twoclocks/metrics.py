"""Scoring metrics, computed from committed tokens and driver timestamps."""

def p95(values):
    """Nearest-rank p95: the value at one-based index ceil(0.95 n)."""
    # Integer arithmetic: 0.95 * 20 is not exactly 19 in every float path.
    return sorted(values)[-(-95 * len(values) // 100) - 1]


def summarize(fixture, trial, expected):
    arrival, commit = trial["scheduled_arrival_ms"], trial["commit_ms"]
    exact = sum(trial["token_ids"][rid] == expected[rid] for rid in expected)
    result = {
        "exact_fraction": exact / len(expected),
        "makespan_ms": max(c[-1] for c in commit.values()) - min(arrival.values()),
        "p95_ttft_ms": p95([commit[rid][0] - arrival[rid] for rid in arrival]),
    }
    steady = [r["request_id"] for r in fixture if r.get("steady")]
    if steady:
        result["p95_worst_gap_ms"] = p95(
            [max(b - a for a, b in zip(commit[rid], commit[rid][1:])) for rid in steady])
    return result


def latency_points(base, ours):
    """One trace's normalized score out of 20, and the speedup behind it."""
    pressure = "p95_worst_gap_ms" in base
    metric = "p95_worst_gap_ms" if pressure else "p95_ttft_ms"
    guards = ["makespan_ms", "p95_ttft_ms"] if pressure else ["makespan_ms"]
    speedup = base[metric] / ours[metric]
    eligible = ours["exact_fraction"] == 1 and all(ours[g] <= 1.25 * base[g] for g in guards)
    return (20 * min(1, speedup / 2) if eligible else 0.0), speedup
