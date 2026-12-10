"""Per-class response times and waiting-time distribution (paper Sec. 5.4, Fig. 7).

Runs the released policy greedily (epsilon = 0) for 100 held-out episodes
(episode i uses seed 12345 + i) under the default final-stage conditions and
records every spawned patient with its spawn-time triage class, outcome
(delivered / died / waiting at episode end) and wait in environment steps.

From these records it reports
  * response time of delivered patients per class: n, mean, SD, median;
  * the cumulative delivery proportion per class,
        F_w(t) = #{class-w patients delivered within t steps of spawning}
                 / #{class-w patients spawned},
    with every spawned patient (including expired and undelivered ones) in
    the denominator, and 95% bands from an episode-level bootstrap that
    resamples whole episodes (2,000 resamples, seed 0);
and draws Fig. 7: (a) waiting-time density of delivered patients with class
medians, (b) the cumulative delivery proportions.

    python evaluation/fairness_eval.py                       # simulate + analyse
    python evaluation/fairness_eval.py --records results/fairness_records.csv
                                                             # re-analyse only

Writes results/fairness_records.csv, results/fairness_by_class.json and
figures/fairness_wait_by_class.png/.pdf.
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

import _common
from _common import FIGURES_DIR, RESULTS_DIR, ceda_fgcs, load_agent, seed_all

N_EPISODES = 100
BASE_SEED = 12345
CLASSES = (1, 2, 3)
LABEL = {1: "W1 Stable", 2: "W2 Urgent", 3: "W3 Critical"}
COLOR = {1: "#0072B2", 2: "#E69F00", 3: "#D55E00"}
KDE_BANDWIDTH = 8.0          # steps, same Gaussian bandwidth for all classes
T_MAX_PLOT = 225
REPORT_TIMES = (25, 50, 75, 100, 125, 150, 175, 200, 220)
N_BOOT = 2000
BOOT_SEED = 0


# ----------------------------------------------------------------- simulate
def run_episode(agent, seed):
    """One record (weight, outcome, wait) per spawned patient."""
    seed_all(seed)
    env = ceda_fgcs.Environment(fixed_layout=False)
    state = env.reset()
    for _ in range(ceda_fgcs.MAX_STEPS):
        state, _, done, _ = env.step(agent.select_actions(state, epsilon=0.0))
        if done:
            break
    end_step = env.episode_step
    records = []
    for p in range(ceda_fgcs.MAX_PATIENTS):
        if not env.patient_active[p]:
            continue
        w = int(env.initial_patient_weights[p])
        spawn = env.patient_spawn_steps[p]
        res = env.patient_resolution_steps[p]
        if env.patients_actually_delivered[p] and res >= 0:
            records.append((w, "delivered", max(0, res - spawn)))
        elif env.patients_died[p] and res >= 0:
            records.append((w, "died", max(0, res - spawn)))
        else:
            records.append((w, "waiting", max(0, end_step - spawn)))
    return records


def simulate(path):
    agent = load_agent()
    rows = []
    for i in range(N_EPISODES):
        rows += [(i, w, o, t) for w, o, t in run_episode(agent, BASE_SEED + i)]
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{N_EPISODES} episodes", flush=True)
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["episode", "weight", "outcome", "wait_steps"])
        wr.writerows(rows)
    print(f"wrote {path}")
    return rows


def load_records(path):
    with open(path, newline="") as f:
        return [(int(r["episode"]), int(r["weight"]), r["outcome"],
                 int(r["wait_steps"])) for r in csv.DictReader(f)]


# ----------------------------------------------------------------- analyse
def cum_delivery(waits_delivered, n_spawned, t_grid):
    w = np.sort(np.asarray(waits_delivered))
    return np.searchsorted(w, t_grid, side="right") / max(1, n_spawned)


def first_time_reaching(t_grid, curve, level):
    idx = np.nonzero(curve >= level)[0]
    return int(t_grid[idx[0]]) if idx.size else None


def reflected_kde(x, grid, bw):
    x = np.asarray(x, float)
    xx = np.concatenate([x, -x])
    kde = gaussian_kde(xx, bw_method=bw / np.std(xx, ddof=1))
    return 2.0 * kde(grid)


def analyse(rows):
    episodes = sorted({r[0] for r in rows})
    t_grid = np.arange(0, T_MAX_PLOT + 1)
    delivered = {w: np.array([r[3] for r in rows
                              if r[1] == w and r[2] == "delivered"])
                 for w in CLASSES}
    spawned = {w: sum(1 for r in rows if r[1] == w) for w in CLASSES}
    expired = {w: sum(1 for r in rows if r[1] == w and r[2] == "died")
               for w in CLASSES}
    curves = {w: cum_delivery(delivered[w], spawned[w], t_grid)
              for w in CLASSES}

    by_ep = {e: {w: ([], 0) for w in CLASSES} for e in episodes}
    for e, w, outcome, wait in rows:
        waits, n = by_ep[e][w]
        if outcome == "delivered":
            waits.append(wait)
        by_ep[e][w] = (waits, n + 1)
    rng = np.random.default_rng(BOOT_SEED)
    boot = {w: np.empty((N_BOOT, t_grid.size)) for w in CLASSES}
    ep_arr = np.array(episodes)
    for b in range(N_BOOT):
        sample = rng.choice(ep_arr, size=ep_arr.size, replace=True)
        for w in CLASSES:
            waits = [x for e in sample for x in by_ep[e][w][0]]
            n = sum(by_ep[e][w][1] for e in sample)
            boot[w][b] = cum_delivery(waits, n, t_grid)
    bands = {w: (np.percentile(boot[w], 2.5, axis=0),
                 np.percentile(boot[w], 97.5, axis=0)) for w in CLASSES}

    per_class = {}
    for w in CLASSES:
        d, c = delivered[w], curves[w]
        lo, hi = bands[w]
        per_class[LABEL[w]] = {
            "n_spawned": spawned[w],
            "n_delivered": int(d.size),
            "n_expired": expired[w],
            "response_time_mean": float(d.mean()),
            "response_time_sd": float(d.std(ddof=1)),
            "response_time_median": float(np.median(d)),
            "final_delivered_proportion": float(c[-1]),
            "delivered_proportion_at_t": {
                str(t): {"value": round(float(c[t]), 4),
                         "ci95": [round(float(lo[t]), 4),
                                  round(float(hi[t]), 4)]}
                for t in REPORT_TIMES},
            "steps_to_reach_proportion": {
                str(p): first_time_reaching(t_grid, c, p)
                for p in (0.25, 0.50, 0.75, 0.90)},
        }
    results = {
        "metadata": _common.run_metadata(
            n_episodes=len(episodes),
            seeds=f"episode i uses seed {BASE_SEED}+i",
            class_basis="initial (spawn-time) triage weight",
            response_time="steps from spawn to delivery, delivered patients",
            cumulative_definition=(
                "F_w(t) = (# class-w patients delivered within t steps of "
                "spawn) / (# class-w patients spawned)"),
            bands=(f"95% percentile interval, episode-level bootstrap, "
                   f"{N_BOOT} resamples, seed {BOOT_SEED}")),
        "total_delivered": int(sum(delivered[w].size for w in CLASSES)),
        "total_spawned": int(sum(spawned.values())),
        "per_class": per_class,
    }
    return results, t_grid, delivered, spawned, curves, bands


def figure(t_grid, delivered, spawned, curves, bands, stem):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))

    def finish(ax, label):
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(label, y=-0.25, fontsize=11, fontweight="bold")

    ax = axes[0]
    grid = np.linspace(0, T_MAX_PLOT, 451)
    peak = 0.0
    for w in CLASSES:
        dens = reflected_kde(delivered[w], grid, KDE_BANDWIDTH)
        peak = max(peak, dens.max())
        ax.plot(grid, dens, color=COLOR[w], lw=1.8,
                label=f"{LABEL[w]} (n={delivered[w].size:,})")
    for w in CLASSES:
        med = float(np.median(delivered[w]))
        ax.axvline(med, color=COLOR[w], ls="--", lw=1.2)
        left = w == 3
        ax.text(med - 2 if left else med + 2, peak * (1.03 + 0.08 * (3 - w)),
                f"{med:.0f}", ha="right" if left else "left",
                color=COLOR[w], fontsize=10, fontweight="bold")
    ax.set_xlabel("Waiting time to delivery (environment steps)")
    ax.set_ylabel("Density")
    ax.set_xlim(0, T_MAX_PLOT)
    ax.set_ylim(0, peak * 1.3)
    ax.legend(loc="upper right")
    finish(ax, "(a) Waiting-Time Density by Triage Class")

    ax = axes[1]
    for w in CLASSES:
        lo, hi = bands[w]
        ax.fill_between(t_grid, lo, hi, step="post", color=COLOR[w],
                        alpha=0.2, lw=0)
        ax.step(t_grid, curves[w], where="post", color=COLOR[w], lw=1.8,
                label=f"{LABEL[w]} (n={spawned[w]:,} spawned)")
    ax.set_xlabel("Time since spawn (environment steps)")
    ax.set_ylabel("Cumulative proportion delivered")
    ax.set_xlim(0, T_MAX_PLOT)
    ax.set_ylim(0, 1.03)
    ax.legend(loc="lower right")
    finish(ax, "(b) Cumulative Delivery Proportion by Triage Class")

    fig.tight_layout(w_pad=2.5)
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    print(f"wrote {stem}.png/.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", help="saved per-patient CSV; skip simulation")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    if args.records:
        rows = load_records(args.records)
    else:
        rows = simulate(os.path.join(RESULTS_DIR, "fairness_records.csv"))

    results, t_grid, delivered, spawned, curves, bands = analyse(rows)
    if args.records:
        results["metadata"]["records_csv"] = os.path.basename(args.records)
    out = os.path.join(RESULTS_DIR, "fairness_by_class.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out}")
    figure(t_grid, delivered, spawned, curves, bands,
           os.path.join(FIGURES_DIR, "fairness_wait_by_class"))

    print(f"\ndelivered {results['total_delivered']} of "
          f"{results['total_spawned']} spawned patients")
    for name, r in results["per_class"].items():
        at = r["delivered_proportion_at_t"]
        print(f"{name:12s} n={r['n_delivered']:5d}/{r['n_spawned']:5d}  "
              f"response {r['response_time_mean']:.1f} +/- "
              f"{r['response_time_sd']:.1f} (median "
              f"{r['response_time_median']:.0f})  "
              f"F(50)={at['50']['value']:.3f} F(100)={at['100']['value']:.3f}"
              f"  t50={r['steps_to_reach_proportion']['0.5']}  "
              f"final={r['final_delivered_proportion']:.3f}")


if __name__ == "__main__":
    main()
