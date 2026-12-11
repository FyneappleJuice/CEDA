"""CEDA task-performance metrics for the baseline comparison table (paper Table 6).

Runs the released policy greedily (epsilon = 0) for the same 100 held-out
episodes as Fig. 7 (episode i uses seed 12345 + i), so the patient deaths
reported here are exactly the expired patients in Fig. 7.

Per episode it records delivery rate, triage efficiency, patient deaths,
drones landed, obstacle and agent collisions (summed from the per-step
counters), episode length and mission success. Mission success is
broken into its two parts as defined in ceda_fgcs.py:
  * safe return: every patient resolved and all drones landed;
  * rescue success: every patient resolved and seven outcome thresholds met
    (delivery, triage efficiency, lower-triage floor, acuity priority,
    priority fairness, delivery ordering, response-time ordering);
and the pass rate of each rescue threshold is reported separately.

    python evaluation/table_eval.py

Writes results/table_ceda.json and results/table_ceda_episodes.csv.
"""
import csv
import json
import os

import numpy as np

import _common
from _common import RESULTS_DIR, ceda_fgcs, load_agent, seed_all

N_EPISODES = 100
BASE_SEED = 12345

C = ceda_fgcs
THRESHOLDS = {
    "delivery_utilization": C.APPLICATION_DELIVERY_SUCCESS_THRESHOLD,
    "triage_efficiency": C.APPLICATION_TRIAGE_SUCCESS_THRESHOLD,
    "lower_triage_delivery_floor": C.APPLICATION_LOWER_TRIAGE_FLOOR,
    "acuity_priority_score": C.APPLICATION_ACUITY_PRIORITY_THRESHOLD,
    "priority_fairness_attainment": C.APPLICATION_PRIORITY_FAIRNESS_THRESHOLD,
    "triage_delivery_ordering_score": C.APPLICATION_TRIAGE_ORDERING_THRESHOLD,
    "triage_response_time_ordering_score":
        C.APPLICATION_TRIAGE_RESPONSE_THRESHOLD,
}


def run_episode(agent, seed):
    seed_all(seed)
    env = C.Environment(fixed_layout=False)
    state = env.reset()
    oc = ac = steps = 0
    for step in range(C.MAX_STEPS):
        state, _, done, sd = env.step(agent.select_actions(state, epsilon=0.0))
        oc += int(sd["obstacle_collisions"])
        ac += int(sd["agent_collisions"])
        steps = step + 1
        if done:
            break
    n = env.episode_max_patients
    spawned = int(sum(env.patient_active[:n]))
    delivered = int(sum(env.patients_actually_delivered[:n]))
    outcome = env.mission_outcome_metrics()
    row = {
        "seed": seed,
        "spawned": spawned,
        "delivered": delivered,
        "died": int(sum(env.patients_died[:n])),
        "delivery_rate": delivered / max(1, spawned),
        "triage_efficiency": float(outcome["triage_efficiency"]),
        "landed": int(sum(env.landed)),
        "obstacle_collisions": oc,
        "agent_collisions": ac,
        "episode_length": steps,
        "all_resolved": int(env.all_patients_resolved()),
        "safe_return": int(env.safe_return_complete()),
        "rescue_success": int(env.rescue_success()),
        "mission_success": int(env.mission_success()),
        "termination_reason": getattr(env, "termination_reason", ""),
    }
    for k, thr in THRESHOLDS.items():
        row[k] = float(outcome[k])
        row["pass_" + k] = int(float(outcome[k]) >= thr)
    return row


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    agent = load_agent()
    rows = []
    for i in range(N_EPISODES):
        rows.append(run_episode(agent, BASE_SEED + i))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{N_EPISODES} episodes", flush=True)

    with open(os.path.join(RESULTS_DIR, "table_ceda_episodes.csv"), "w",
              newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def stat(k):
        x = np.array([r[k] for r in rows], float)
        return {"mean": float(x.mean()), "sd": float(x.std(ddof=1))}

    keys = ["delivery_rate", "triage_efficiency", "mission_success", "died",
            "landed", "obstacle_collisions", "agent_collisions",
            "episode_length", "safe_return", "rescue_success", "all_resolved"]
    results = {
        "metadata": _common.run_metadata(
            n_episodes=N_EPISODES,
            seeds=f"episode i uses seed {BASE_SEED}+i (same as Fig. 7)",
            mission_success="rescue_success AND safe_return",
            safe_return="all patients resolved AND all drones landed",
            rescue_success="all patients resolved AND all thresholds met",
            thresholds=THRESHOLDS),
        "total_spawned": int(sum(r["spawned"] for r in rows)),
        "total_died": int(sum(r["died"] for r in rows)),
        "metrics": {k: stat(k) for k in keys},
        "threshold_pass_rate": {
            k: float(np.mean([r["pass_" + k] for r in rows]))
            for k in THRESHOLDS},
        "termination_reasons": {
            t: sum(1 for r in rows if r["termination_reason"] == t)
            for t in sorted({r["termination_reason"] for r in rows})},
    }
    out = os.path.join(RESULTS_DIR, "table_ceda.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out}\n")
    for k, v in results["metrics"].items():
        print(f"{k:22s} {v['mean']:8.3f}  (sd {v['sd']:.3f})")
    print(f"total died {results['total_died']} / {results['total_spawned']}")
    for k, v in results["threshold_pass_rate"].items():
        print(f"pass {k:36s} {v:.2f}")
    print(results["termination_reasons"])


if __name__ == "__main__":
    main()
