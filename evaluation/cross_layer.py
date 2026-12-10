"""Cross-layer stress interaction (paper Sec. 5.7, Supplementary S2).

Runs the released policy (full observation, no ablation) on a 3x3 grid of
network-layer stress (columns) x application-layer stress (rows). Every cell
uses the same seeds (12345 + i), so cells differ only in the stress settings.

    python evaluation/cross_layer.py            # full grid, 100 episodes/cell
    python evaluation/cross_layer.py --check    # quick check of each level

Writes results/crosslayer_stress.json and figures/crosslayer_heatmap.png.
"""
import argparse
import contextlib
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _common
from _common import FIGURES_DIR, RESULTS_DIR, ceda_fgcs as ceda
from ceda_fgcs import (
    Environment, CTDEAgent,
    MAX_PATIENTS, NUM_AGENTS, MAX_STEPS,
    ACTION_DIM, LEARNING_RATE, GAMMA,
)

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ==================== RUN SETTINGS ====================
MODE       = "run"   # "check" | "run" (set by --check)

MODEL_PATH = _common.MODEL_PATH
N_EPISODES = 100
N_CHECK    = 5     # episodes per level in check mode
BASE_SEED  = 12345 # same seed list in every cell (common random numbers)


# ==================== STRESS CONFIGURATION ====================
# How ceda_fgcs actually works (from the source):
#   * Network: LOW_SIGNAL_FAILURE_PROB = chance a movement command fails
#     while a drone is inside a low-signal zone (training value 0.5), and
#     NUM_LOW_SIGNAL_ZONE_RECTANGLES = how many low-signal zones are placed
#     (training value 5). Zones are placed across patient routes, always with
#     a safe detour <= 1.5x, so more zones make avoidance cost more steps and
#     battery. Up to ~12 zones place reliably; wind zones are unaffected.
#   * Patients die when their deadline timer (episode_patient_timer, 220
#     steps in the full stage) runs out. SURVIVAL_DECAY_RANGES only controls
#     how fast a patient's visible urgency escalates; it does NOT kill.
#     So "decay" = deadline length + deterioration speed, scaled together.
#   * The env always spawns ALL episode_max_patients by final_patient_spawn_step
#     (any remainder spawns at once), so spawn interval/batch alone never
#     change the load. Load = patient count + how fast they arrive.
#   * Curriculum values are re-applied inside reset(), so stage attributes
#     are overridden by hooking configure_curriculum_stage() (done below);
#     that way the initial patients are affected too.
#
# UPPER_CASE names = module constants in ceda_fgcs.
# lower_case names = Environment attributes set by the curriculum stage.
# VALUE = absolute value, or Scale(k) = k x the full-stage default.
# Keep episode_max_patients <= 50 (the policy's fixed patient slots) and
# episode_patient_timer <= 300 (MAX_PATIENT_TIMER, the timer normaliser).

class Scale:
    def __init__(self, k): self.k = k
    def __repr__(self):    return f"x{self.k:.3g}"

DEFAULT_TIMER = 220   # full-stage patient_timer in CURRICULUM_STAGES

# Columns (left -> right). "Baseline" = training conditions.
# Network stress = low-signal coverage x command failure probability.
NETWORK_LEVELS = {
    "No stress":   {"NUM_LOW_SIGNAL_ZONE_RECTANGLES": 0,
                    "LOW_SIGNAL_FAILURE_PROB":        0.0},
    "Baseline":    {"NUM_LOW_SIGNAL_ZONE_RECTANGLES": 5,
                    "LOW_SIGNAL_FAILURE_PROB":        0.5},
    "High stress": {"NUM_LOW_SIGNAL_ZONE_RECTANGLES": 10,
                    "LOW_SIGNAL_FAILURE_PROB":        0.8},
}

# Rows (top -> bottom).
APP_LEVELS = {
    "Light / Slow decay": {
        "episode_initial_patients": 14,      # 35 patients instead of 50
        "episode_max_patients":     35,
        "episode_patient_timer":    300,     # longer deadline
        "SURVIVAL_DECAY_RANGES":    Scale(DEFAULT_TIMER / 300),
    },
    "Baseline": {},                          # 20 initial, 50 total, 220 steps
    "Heavy / Fast decay": {
        "episode_initial_patients": 30,      # all 50 arrive by ~step 36
        "patient_spawn_interval":   12,
        "patient_spawn_jitter":     1,
        "final_patient_spawn_step": 45,
        "episode_patient_timer":    150,     # shorter deadline
        "SURVIVAL_DECAY_RANGES":    Scale(DEFAULT_TIMER / 150),
    },
}

# Heatmap colour ranges (fixed so figures are comparable across runs).
# vmax=None -> auto from data.
HEATMAP_PANELS = [
    ("triage_efficiency", "Triage Efficiency $\\eta$",  True,  0.0, 1.0),
    ("both_landed",       "Landing Rate",               True,  0.0, 1.0),
    ("died_w3",           "W3 Deaths / Episode",        False, 0.0, None),
]

METRIC_KEYS = ["triage_efficiency", "both_landed", "patients_delivered",
               "battery_avg", "died_w3", "obstacle_collisions"]

# Realised stress values, recorded every episode (sanity checks + paper text)
DIAG_KEYS = ["patients_total", "patients_initial", "last_spawn_step",
             "patient_deadline", "lowsig_zones", "lowsig_cells",
             "lowsig_steps", "lowsig_failure_rate"]


# ==================== PARAMETER PATCHING ====================

KIND = {}   # name -> "module" | "env"

def _scale(default, k):
    if isinstance(default, bool):
        raise ValueError("cannot Scale a boolean")
    if isinstance(default, int):
        return max(1, int(round(default * k)))
    if isinstance(default, float):
        return default * k
    if isinstance(default, (tuple, list)):
        return type(default)(float(x) * k for x in default)
    if isinstance(default, dict):
        return {key: _scale(v, k) for key, v in default.items()}
    raise ValueError(f"cannot Scale a value of type {type(default).__name__}")

def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    return str(v)

def resolve_levels():
    """Turn Scale(k) into absolute values and record where each knob lives."""
    seed_all(BASE_SEED)
    probe = Environment(fixed_layout=False)
    probe.reset()
    missing = []
    for levels in (NETWORK_LEVELS, APP_LEVELS):
        for params in levels.values():
            for name, value in list(params.items()):
                if hasattr(ceda, name):
                    KIND[name], default = "module", getattr(ceda, name)
                elif hasattr(probe, name):
                    KIND[name], default = "env", getattr(probe, name)
                else:
                    missing.append(name)
                    continue
                if isinstance(value, Scale):
                    params[name] = _scale(default, value.k)
    if missing:
        print("\nERROR: parameter names not found in ceda_fgcs or on the "
              "Environment:")
        for b in sorted(set(missing)):
            print("   ", b)
        sys.exit(1)

    for params in APP_LEVELS.values():
        n_max  = params.get("episode_max_patients", probe.episode_max_patients)
        n_init = params.get("episode_initial_patients",
                            probe.episode_initial_patients)
        timer  = params.get("episode_patient_timer", probe.episode_patient_timer)
        if n_max > MAX_PATIENTS or n_init > n_max:
            sys.exit(f"ERROR: need episode_initial_patients <= "
                     f"episode_max_patients <= {MAX_PATIENTS}")
        if timer > ceda.MAX_PATIENT_TIMER:
            sys.exit(f"ERROR: episode_patient_timer must be <= "
                     f"{ceda.MAX_PATIENT_TIMER} (timer feature normaliser)")

    print("\nStress levels (absolute values used in this run):")
    for title, levels in (("Network", NETWORK_LEVELS), ("Application", APP_LEVELS)):
        for lvl, params in levels.items():
            shown = ", ".join(f"{k}={_fmt(v)}" for k, v in params.items()) or "(defaults)"
            print(f"   {title:12s} {lvl:20s} {shown}")

@contextlib.contextmanager
def module_overrides(params):
    """Temporarily patch module-level constants in ceda_fgcs."""
    saved = {}
    try:
        for name, value in params.items():
            if KIND.get(name) == "module":
                saved[name] = getattr(ceda, name)
                setattr(ceda, name, value)
        yield
    finally:
        for name, old in saved.items():
            setattr(ceda, name, old)

def make_env(params):
    """Build env and hook configure_curriculum_stage so stage attributes are
    overridden inside reset(), before patients/timers are created."""
    env = Environment(fixed_layout=False)
    env_params = {k: v for k, v in params.items() if KIND.get(k) == "env"}
    if env_params:
        original = env.configure_curriculum_stage
        def configure_with_overrides(stage_index):
            original(stage_index)
            for name, value in env_params.items():
                setattr(env, name, value)
        env.configure_curriculum_stage = configure_with_overrides
    return env


# ==================== LOAD MODEL ====================

def load_agent(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent  = CTDEAgent(action_dim=ACTION_DIM, lr=LEARNING_RATE,
                       gamma=GAMMA, device=device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'policy_state_dict' in checkpoint:
        agent.policy_net.load_state_dict(checkpoint['policy_state_dict'])
        if 'mixer_state_dict' in checkpoint:
            agent.mixer.load_state_dict(checkpoint['mixer_state_dict'])
    elif isinstance(checkpoint, dict) and 'policy_net' in checkpoint:
        agent.policy_net.load_state_dict(checkpoint['policy_net'])
    elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
    else:
        agent.policy_net.load_state_dict(checkpoint)
    agent.policy_net.eval()
    print(f"Model loaded from {model_path}  (device={device})")
    return agent


# ==================== EPISODE RUNNER ====================

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_episode(agent, params, seed):
    seed_all(seed)
    env   = make_env(params)
    state = env.reset()
    lowsig_zones = len(env.low_signal_rectangles)
    lowsig_cells = len(env.low_signal_zones)
    obs_collisions = 0
    lowsig_steps, lowsig_fail = 0, 0

    for _ in range(MAX_STEPS):
        actions = agent.select_actions(state, epsilon=0.0)
        state, rewards, done, step_data = env.step(actions)
        obs_collisions += step_data['obstacle_collisions']
        lowsig_steps   += step_data.get('low_signal_command_attempts', 0)
        lowsig_fail    += sum(step_data.get('low_signal_failures', [0]))
        if done:
            break

    # Triage metrics (identical to the ablation script)
    ws, wm = 0.0, 0.0
    dw = {1: 0, 2: 0, 3: 0}
    for p in range(MAX_PATIENTS):
        if not env.patient_active[p]:
            continue
        w   = int(env.initial_patient_weights[p])
        wm += w
        if env.patients_actually_delivered[p]:
            ws += w
        elif env.patients_died[p]:
            dw[w] += 1
    eta = ws / wm if wm > 0 else 0.0

    active = [p for p in range(MAX_PATIENTS) if env.patient_active[p]]
    spawn_steps = [env.patient_spawn_steps[p] for p in active]

    return {
        'triage_efficiency':   eta,
        'both_landed':         float(all(env.landed)),
        'patients_delivered':  float(sum(env.patients_actually_delivered)),
        'battery_avg':         float(sum(env.batteries) / NUM_AGENTS),
        'died_w3':             float(dw[3]),
        'obstacle_collisions': float(obs_collisions),
        # realised stress (diagnostics)
        'patients_total':      float(len(active)),
        'patients_initial':    float(sum(s == 0 for s in spawn_steps)),
        'last_spawn_step':     float(max(spawn_steps) if spawn_steps else 0),
        'patient_deadline':    float(np.mean([env.patient_initial_timers[p]
                                              for p in active]) if active else 0),
        'lowsig_zones':        float(lowsig_zones),
        'lowsig_cells':        float(lowsig_cells),
        'lowsig_steps':        float(lowsig_steps),
        'lowsig_failure_rate': (lowsig_fail / lowsig_steps
                                if lowsig_steps else float('nan')),
    }

def run_cell(agent, params, n, label):
    print(f"  Running: {label}")
    results = []
    with module_overrides(params):
        for ep in range(n):
            results.append(run_episode(agent, params, BASE_SEED + ep))
            if (ep + 1) % 25 == 0:
                eta = np.mean([r['triage_efficiency'] for r in results])
                print(f"    ep {ep+1}/{n}  eta={eta:.3f}")
    return results


# ==================== STATS ====================

def summarize(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return {"mean": float('nan'), "std": float('nan'), "ci95": float('nan')}
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {"mean": float(np.mean(vals)), "std": sd,
            "ci95": 1.96 * sd / np.sqrt(len(vals))}

def cell_mean(results, key):
    return summarize([r[key] for r in results])["mean"]

def grid_means(all_results, key):
    rows, cols = list(APP_LEVELS), list(NETWORK_LEVELS)
    return np.array([[cell_mean(all_results[(a, n)], key) for n in cols]
                     for a in rows])


# ==================== CHECK MODE ====================

def check_levels(agent, n=N_CHECK):
    """Run each level on its own (other factor at Baseline) and show the
    realised stress next to the configured value."""
    print(f"\nCheck: {n} episodes per level, other factor at Baseline.\n")
    ok = True

    print("Network levels")
    print(f"   {'':14s}{'zones':>7s}{'placed':>8s}{'cells':>7s}{'p_fail':>8s}"
          f"{'env reads':>11s}{'realised':>10s}{'low-signal steps/ep':>21s}")
    for name, p in NETWORK_LEVELS.items():
        params = {**APP_LEVELS["Baseline"], **p}
        want_p = p["LOW_SIGNAL_FAILURE_PROB"]
        want_z = p.get("NUM_LOW_SIGNAL_ZONE_RECTANGLES",
                       ceda.NUM_LOW_SIGNAL_ZONE_RECTANGLES)
        with module_overrides(params):
            # deterministic check: failure prob the env uses in a zone cell
            seed_all(BASE_SEED)
            env = make_env(params)
            env.reset()
            cells = [c for c in env.low_signal_zones if c not in env.wind_zones]
            reads = (1.0 - env.movement_success_probability(cells[0])
                     if cells else float('nan'))
            res = [run_episode(agent, params, BASE_SEED + i) for i in range(n)]
        placed = cell_mean(res, "lowsig_zones")
        ncells = cell_mean(res, "lowsig_cells")
        steps  = sum(r["lowsig_steps"] for r in res)
        fails  = sum(r["lowsig_failure_rate"] * r["lowsig_steps"]
                     for r in res if r["lowsig_steps"])
        got    = fails / steps if steps else float('nan')
        flag   = ""
        if want_z > 0 and (np.isnan(reads) or abs(reads - want_p) > 1e-6):
            flag = "  <-- MISMATCH (p_fail)"; ok = False
        if placed < 0.9 * want_z:
            flag += "  <-- only some zones placed"; ok = False
        reads_txt = f"{reads:11.2f}" if want_z > 0 else f"{'-':>11s}"
        print(f"   {name:14s}{want_z:7d}{placed:8.1f}{ncells:7.0f}{want_p:8.2f}"
              f"{reads_txt}{got:10.2f}{steps / n:21.1f}{flag}")
    print("   ('realised' failure rate is only meaningful when drones spend "
          "many steps in zones)")

    print("\nApplication levels  (realised per-episode averages)")
    print(f"   {'':20s}{'total':>8s}{'initial':>9s}{'last spawn':>12s}"
          f"{'deadline':>10s}{'W3 deaths':>11s}")
    for name, p in APP_LEVELS.items():
        params = {**p, **NETWORK_LEVELS["Baseline"]}
        with module_overrides(params):
            res = [run_episode(agent, params, BASE_SEED + i) for i in range(n)]
        tot  = cell_mean(res, "patients_total")
        ini  = cell_mean(res, "patients_initial")
        last = cell_mean(res, "last_spawn_step")
        dl   = cell_mean(res, "patient_deadline")
        w3   = cell_mean(res, "died_w3")
        print(f"   {name:20s}{tot:8.1f}{ini:9.1f}{last:12.1f}{dl:10.1f}{w3:11.2f}")
        want_tot = p.get("episode_max_patients")
        want_ini = p.get("episode_initial_patients")
        want_dl  = p.get("episode_patient_timer")
        for label, want, got in (("total", want_tot, tot),
                                 ("initial", want_ini, ini),
                                 ("deadline", want_dl, dl)):
            if want is not None and abs(got - want) > 0.5:
                print(f"      <-- MISMATCH: {label} expected {want}, got {got:.1f}")
                ok = False
    return ok


# ==================== SAVE JSON + PRINT TABLE ====================

def save_json(all_results, n):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = os.path.join(RESULTS_DIR, "crosslayer_stress.json")
    out = {
        "metadata": {
            "timestamp": timestamp, "n_episodes": n,
            **_common.run_metadata(),
            "base_seed": BASE_SEED,
            "network_levels": {k: {p: repr(v) for p, v in d.items()}
                               for k, d in NETWORK_LEVELS.items()},
            "app_levels":     {k: {p: repr(v) for p, v in d.items()}
                               for k, d in APP_LEVELS.items()},
            "description": "Cross-layer stress interaction, FGCS model",
        },
        "summary": {}, "episodes": {},
    }
    for (a, nw), eps in all_results.items():
        key = f"{a} | {nw}"
        out["summary"][key]  = {k: summarize([r[k] for r in eps])
                                for k in METRIC_KEYS + DIAG_KEYS}
        out["episodes"][key] = eps
    with open(fname, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {fname}")

def print_table(all_results):
    rows, cols = list(APP_LEVELS), list(NETWORK_LEVELS)
    print("\n" + "=" * 70)
    print("PASTE EVERYTHING BELOW THIS LINE BACK INTO THE CHAT")
    print("=" * 70)
    print(f"n_episodes per cell = {len(next(iter(all_results.values())))}")
    for title, levels in (("network", NETWORK_LEVELS), ("app", APP_LEVELS)):
        for lvl, params in levels.items():
            shown = ", ".join(f"{k}={_fmt(v)}" for k, v in params.items()) or "(defaults)"
            print(f"{title} | {lvl}: {shown}")
    for key in METRIC_KEYS + DIAG_KEYS:
        print(f"\n[{key}]  mean ± std  (95% CI half-width)")
        print(f"{'':22s}" + "".join(f"{c:>24s}" for c in cols) + f"{'row mean':>12s}")
        g = grid_means(all_results, key)
        for i, a in enumerate(rows):
            line = f"{a:22s}"
            for nw in cols:
                s = summarize([r[key] for r in all_results[(a, nw)]])
                line += f"{s['mean']:>9.3f} ± {s['std']:<5.3f}({s['ci95']:.3f})"
            line += f"{np.nanmean(g[i]):>12.3f}"
            print(line)
        print(f"{'col mean':22s}" + "".join(f"{m:>24.3f}" for m in np.nanmean(g, axis=0)))
    print("=" * 70)


# ==================== FIGURE: HEATMAP ====================

def figure_heatmap(all_results):
    rows, cols = list(APP_LEVELS), list(NETWORK_LEVELS)
    fig, axes = plt.subplots(1, len(HEATMAP_PANELS), figsize=(16, 4.6))

    for i, (ax, (key, title, higher_better, vmin, vmax)) in \
            enumerate(zip(axes, HEATMAP_PANELS)):
        g = grid_means(all_results, key)
        if vmax is None:
            vmax = max(1.0, float(np.ceil(np.nanmax(g))))
        cmap = "RdYlGn" if higher_better else "RdYlGn_r"
        im = ax.imshow(g, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

        for r in range(len(rows)):
            for c in range(len(cols)):
                frac = (g[r, c] - vmin) / (vmax - vmin + 1e-12)
                dark = frac > 0.8 or frac < 0.2
                ax.text(c, r, f"{g[r, c]:.2f}", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if dark else "black")

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=9)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=9)
        ax.set_xlabel("Network Layer Stress", fontsize=10)
        if i == 0:
            ax.set_ylabel("Application Layer Stress", fontsize=10)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "crosslayer_heatmap.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


# ==================== MAIN ====================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--episodes", type=int, default=N_EPISODES)
    cli = ap.parse_args()
    MODE = "check" if cli.check else "run"
    N_EPISODES = cli.episodes
    if MODE not in ("check", "run"):
        sys.exit(f'MODE must be "check" or "run" (got {MODE!r})')

    print("=" * 60)
    print("CEDA FGCS — Cross-Layer Stress Interaction")
    print(f"Model: {MODEL_PATH}   MODE: {MODE}")
    print("=" * 60)

    resolve_levels()
    agent = load_agent(MODEL_PATH)

    if MODE == "check":
        if check_levels(agent):
            print('\nAll levels behave as configured. Set MODE = "run".')
        else:
            print("\nSomething does not match. Paste this output back into the chat.")
        sys.exit(0)

    print(f"\nEpisodes per cell: {N_EPISODES}   (9 cells)")
    all_results = {}
    for a_name, a_params in APP_LEVELS.items():
        for n_name, n_params in NETWORK_LEVELS.items():
            params = {**a_params, **n_params}
            all_results[(a_name, n_name)] = run_cell(
                agent, params, N_EPISODES, f"{a_name}  x  {n_name}")

    save_json(all_results, N_EPISODES)
    figure_heatmap(all_results)
    print_table(all_results)