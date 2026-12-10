"""Plot the ablation figure (paper Fig. 8) from results/ablation_seeded.json.

Bars are condition means over the seeded episodes; error bars are +/-1 standard
deviation across episodes. Paired statistics: ablation_stats.py.

    python evaluation/ablation_figure.py [results/ablation_seeded.json]

Writes figures/ablation_figure.png and .pdf.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# JSON condition name -> (display label, color)
CONDITIONS = {
    "Full Cross-Layer":     ("CEDA\n(Full Model)",      "#FF7A33"),
    "Blind Network Layer":  ("No Network\nLayer",       "#3A9BF4"),
    "Blind Wind/Physical":  ("No Wind /\nPhysical Layer", "#1FB5C8"),
    "Blind Battery State":  ("No Battery\nState",       "#E8474C"),
    "Blind Triage Weights": ("No Triage\nWeights",      "#FFA51F"),
    "Blind Patient Timers": ("No Patient\nTimers",      "#9B3FC0"),
}

# (json metric key, panel title, higher_is_better)
PANELS = [
    ("triage_efficiency",  r"(a) Triage Efficiency $\eta$",   True),
    ("both_landed",        "(b) Landing Rate",                True),
    ("patients_delivered", "(c) Avg Patients Delivered",      True),
    ("battery_avg",        "(d) Avg Battery Remaining",       True),
    ("died_w3",            "(e) W3 (Critical) Deaths / Episode", False),
]

BASELINE = "Full Cross-Layer"


def plot(data, out_stem):
    conds = [c for c in CONDITIONS if c in data["summary"]]
    labels = [CONDITIONS[c][0] for c in conds]
    colors = [CONDITIONS[c][1] for c in conds]
    x = np.arange(len(conds))

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()

    for ax, (key, title, _) in zip(axes, PANELS):
        means = [data["summary"][c][key]["mean"] for c in conds]
        stds = [data["summary"][c][key]["std"] for c in conds]
        ax.bar(x, means, yerr=stds, color=colors, width=0.62,
               edgecolor=[_darken(c) for c in colors], linewidth=1.2,
               capsize=3, error_kw=dict(elinewidth=0.8, ecolor="#333333"))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, y=-0.24, fontsize=11, fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color("#999999")

    # legend in the empty sixth cell
    axes[-1].axis("off")
    handles = [Patch(facecolor=col, edgecolor=_darken(col), label=lab.replace("\n", " "))
               for lab, col in zip(labels, colors)]
    axes[-1].legend(handles=handles, title="Ablation Condition", loc="center",
                    fontsize=11, title_fontsize=12, frameon=True,
                    borderpad=1.2, labelspacing=1.1, handlelength=2.2)

    fig.tight_layout(h_pad=3.5)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=300, bbox_inches="tight")
    print(f"Saved {out_stem}.png and {out_stem}.pdf")
    return conds


def _darken(hex_color, f=0.75):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(int(r * f), int(g * f), int(b * f))


if __name__ == "__main__":
    path = (sys.argv[1] if len(sys.argv) > 1
            else os.path.join(REPO_ROOT, "results", "ablation_seeded.json"))
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    os.makedirs(os.path.join(REPO_ROOT, "figures"), exist_ok=True)
    plot(data, os.path.join(REPO_ROOT, "figures", "ablation_figure"))
