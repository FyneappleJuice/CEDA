"""Shared setup for the evaluation scripts.

Imports ``ceda_fgcs`` from the repository root in headless mode, loads the
released model, and provides seeding and per-episode triage metrics, so that
every script evaluates the same policy in the same way.
"""
import hashlib
import os
import random
import sys

os.environ.setdefault("CEDA_HEADLESS", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ceda_fgcs  # noqa: E402

MODEL_PATH = os.path.join(REPO_ROOT, "ctde_agent_marl_FGCS.pth")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "figures")


def seed_all(seed):
    """Seed every RNG the environment and the policy use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_agent(model_path=MODEL_PATH, device=None):
    """Load the released policy and mixer for greedy evaluation."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    agent = ceda_fgcs.CTDEAgent(action_dim=ceda_fgcs.ACTION_DIM,
                                lr=ceda_fgcs.LEARNING_RATE,
                                gamma=ceda_fgcs.GAMMA, device=device)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    agent.policy_net.load_state_dict(ckpt["policy_state_dict"])
    agent.mixer.load_state_dict(ckpt["mixer_state_dict"])
    agent.policy_net.eval()
    agent.mixer.eval()
    return agent


def model_sha256(model_path=MODEL_PATH):
    h = hashlib.sha256()
    with open(model_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_metadata(**extra):
    """Provenance recorded in every results file."""
    meta = {
        "model": os.path.basename(MODEL_PATH),
        "model_sha256": model_sha256(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
    meta.update(extra)
    return meta


def triage_outcomes(env):
    """Episode-level outcome metrics, using each patient's initial weight.

    Triage efficiency eta = sum of initial weights of delivered patients /
    sum of initial weights of all spawned patients.
    """
    weighted_served = weighted_total = 0.0
    died = {1: 0, 2: 0, 3: 0}
    for p in range(ceda_fgcs.MAX_PATIENTS):
        if not env.patient_active[p]:
            continue
        w = int(env.initial_patient_weights[p])
        weighted_total += w
        if env.patients_actually_delivered[p]:
            weighted_served += w
        elif env.patients_died[p]:
            died[w] += 1
    return {
        "triage_efficiency": (weighted_served / weighted_total
                              if weighted_total else 0.0),
        "both_landed": bool(all(env.landed)),
        "patients_delivered": int(sum(env.patients_actually_delivered)),
        "battery_avg": float(sum(env.batteries) / ceda_fgcs.NUM_AGENTS),
        "died_w1": died[1],
        "died_w2": died[2],
        "died_w3": died[3],
        "spawned": int(sum(bool(x) for x in env.patient_active)),
    }


def paired_bootstrap_ci(diff, n_boot=10000, seed=0, level=95):
    """Percentile CI of the mean of paired differences (episodes resampled)."""
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    a = (100 - level) / 2
    return float(np.percentile(means, a)), float(np.percentile(means, 100 - a))
