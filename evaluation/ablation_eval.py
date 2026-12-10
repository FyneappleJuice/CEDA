"""Cross-layer information awareness ablation (paper Sec. 5.8, Fig. 8).

The released policy is evaluated greedily (epsilon = 0) under six conditions.
In each ablated condition one group of observation features is set to zero
before the policy sees it; the environment itself is unchanged.

  Full Cross-Layer        nothing removed
  Blind Network Layer     local-grid channel 2 (low signal), drone feature 20
                          (currently_in_low_signal)
  Blind Wind/Physical     local-grid channel 1 (wind), drone feature 19
                          (currently_in_wind); obstacles are kept
  Blind Battery State     drone features 2 (battery), 18 (safe-return battery
                          margin), 21 (energy-return mode)
  Blind Triage Weights    patient features 3 (current weight), 4 (initial
                          weight)
  Blind Patient Timers    patient features 2 (timer ratio), 9 (elapsed
                          response fraction)

Episode i of every condition uses seed 1000 + i, so all conditions see the
same 100 layouts, spawns and stochastic events and can be compared pairwise.
Besides the outcome metrics, hazard-exposure counters are recorded (steps in
and entries into low-signal and wind zones, failed low-signal moves).

    python evaluation/ablation_eval.py               # 100 episodes / condition
    python evaluation/ablation_eval.py --episodes 5  # quick check

Writes results/ablation_seeded.json, then prints the paired statistics
(see ablation_stats.py). Plot with ablation_figure.py.
"""
import argparse
import copy
import json
import os
import time

import numpy as np

from _common import (RESULTS_DIR, ceda_fgcs, load_agent, run_metadata,
                     seed_all, triage_outcomes)

BASE_SEED = 1000


def _zero(state, key, idx, grid=False):
    s = copy.deepcopy(state)
    for i in idx:
        if grid:
            s[key][:, i, :, :] = 0
        else:
            s[key][:, i] = 0.0
    return s


def blind_network(s):
    return _zero(_zero(s, "local_grids", [2], grid=True), "drones", [20])


def blind_wind(s):
    return _zero(_zero(s, "local_grids", [1], grid=True), "drones", [19])


def blind_battery(s):
    return _zero(s, "drones", [2, 18, 21])


def blind_triage(s):
    return _zero(s, "patients", [3, 4])


def blind_timers(s):
    return _zero(s, "patients", [2, 9])


CONDITIONS = [
    ("Full Cross-Layer", None),
    ("Blind Network Layer", blind_network),
    ("Blind Wind/Physical", blind_wind),
    ("Blind Battery State", blind_battery),
    ("Blind Triage Weights", blind_triage),
    ("Blind Patient Timers", blind_timers),
]

SUMMARY_METRICS = ["triage_efficiency", "both_landed", "patients_delivered",
                   "battery_avg", "obstacle_collisions", "agent_collisions",
                   "died_w1", "died_w2", "died_w3"]


def run_episode(agent, transform, seed):
    seed_all(seed)
    env = ceda_fgcs.Environment(fixed_layout=False)
    state = env.reset()
    counts = dict(obstacle_collisions=0, agent_collisions=0, ls_steps=0,
                  ls_entries=0, ls_failures=0, wind_steps=0, wind_entries=0,
                  steps=0)
    for _ in range(ceda_fgcs.MAX_STEPS):
        obs = transform(state) if transform else state
        state, _, done, sd = env.step(agent.select_actions(obs, epsilon=0.0))
        counts["obstacle_collisions"] += sd["obstacle_collisions"]
        counts["agent_collisions"] += sd["agent_collisions"]
        counts["ls_steps"] += sum(sd["low_signal_exposure_steps"])
        counts["ls_entries"] += sum(sd["low_signal_entries"])
        counts["ls_failures"] += sum(sd["low_signal_failures"])
        counts["wind_steps"] += sum(sd["wind_exposure_steps"])
        counts["wind_entries"] += sum(sd["wind_entries"])
        counts["steps"] += 1
        if done:
            break
    out = triage_outcomes(env)
    out.update({k: int(v) for k, v in counts.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR,
                                                  "ablation_seeded.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    agent = load_agent()
    episodes = {}
    for name, transform in CONDITIONS:
        t0 = time.time()
        eps = []
        for i in range(args.episodes):
            eps.append(run_episode(agent, transform, BASE_SEED + i))
            if (i + 1) % 10 == 0:
                eta = np.mean([e["triage_efficiency"] for e in eps])
                print(f"{name:22s} {i + 1:4d}  eta={eta:.4f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        episodes[name] = eps

    summary = {
        c: {m: {"mean": float(np.mean([float(e[m]) for e in E])),
                "std": float(np.std([float(e[m]) for e in E]))}
            for m in SUMMARY_METRICS}
        for c, E in episodes.items()}
    data = {
        "metadata": run_metadata(
            n_episodes=args.episodes,
            seeds=f"episode i uses seed {BASE_SEED}+i in every condition",
            conditions=[c for c, _ in CONDITIONS],
            description="Cross-layer awareness ablation (evaluation-time "
                        "feature zeroing, greedy policy)"),
        "summary": summary,
        "episodes": episodes,
    }
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {args.out}\n")

    from ablation_stats import report
    report(data)


if __name__ == "__main__":
    main()
