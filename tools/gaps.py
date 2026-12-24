"""Print the largest streaming gaps in a practice.json, with what ran during each."""
import json
import sys

data = json.load(open(sys.argv[1]))["workloads"]["pressure"]
for variant, runs in data.items():
    for n, trial in enumerate(runs["trials"]):
        commits = trial["commit_ms"]
        gaps = sorted(((b - a, rid, a) for rid, c in commits.items() if rid.startswith("s")
                       for a, b in zip(c, c[1:])), reverse=True)
        worst, rid, at = gaps[0]
        others = sum(at < t < at + worst for c in commits.values() for t in c)
        started = sum(c[0] < at for c in commits.values()) - sum(c[-1] < at for c in commits.values())
        middle = gaps[len(gaps) // 2][0]
        print(f"{variant:9} trial {n}: top gaps {[round(g[0]) for g in gaps[:6]]} median {middle:.0f}  "
              f"worst: {rid} at {at:.0f} ms, {started} streams live, {others} commits inside")
