"""Paired statistics for the ablation (paper Sec. 5.8).

Every ablated condition is compared with the full model on the same seeded
episodes. For each metric this prints the condition mean and the mean paired
difference from the full model with a 95% percentile bootstrap interval
(episodes resampled, 10,000 resamples, seed 0).

    python evaluation/ablation_stats.py [results/ablation_seeded.json]
"""
import json
import os
import sys

import numpy as np

from _common import RESULTS_DIR, paired_bootstrap_ci

BASELINE = "Full Cross-Layer"
METRICS = ["triage_efficiency", "both_landed", "patients_delivered",
           "battery_avg", "obstacle_collisions", "agent_collisions",
           "died_w3", "ls_steps", "ls_entries", "ls_failures", "wind_steps",
           "wind_entries", "steps"]


def report(data):
    eps = data["episodes"]
    base = eps[BASELINE]
    for cond, E in eps.items():
        print(f"== {cond}")
        for m in METRICS:
            if m not in E[0]:
                continue
            x = np.array([float(e[m]) for e in E])
            if cond == BASELINE:
                print(f"  {m:20s} {x.mean():9.3f}")
                continue
            d = x - np.array([float(e[m]) for e in base])
            lo, hi = paired_bootstrap_ci(d)
            print(f"  {m:20s} {x.mean():9.3f}   diff {d.mean():+9.3f}  "
                  f"95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    path = (sys.argv[1] if len(sys.argv) > 1
            else os.path.join(RESULTS_DIR, "ablation_seeded.json"))
    with open(path) as f:
        report(json.load(f))
