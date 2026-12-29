"""
Stress figure: localization and recall under stress, from experiments/v2/stress/*.json.

    python scripts/plot_stress.py --stress experiments/v2/stress --out paper/figures/fig_stress.pdf
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#555555", "#e3e3e3"
STYLE = {"AMI": ("#257de0", "o", "EdgePhyGraph"), "AMI w/o inversion": ("#f47230", "s", "w/o inversion"),
         "PH-STGNN": ("#00b894", "^", "PH-STGNN")}
CASES = (("ieee39", "39-bus"), ("ieee118", "118-bus"))
SIZES = (0.05, 0.10, 0.25, 0.50)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stress", default="experiments/v2/stress")
    ap.add_argument("--out", default="paper/figures/fig_stress.pdf")
    a = ap.parse_args()
    runs = {}
    for p in sorted(glob.glob(os.path.join(a.stress, "ieee*_s*.json"))):
        with open(p) as f:
            r = json.load(f)
        runs.setdefault(r["case"], []).append(r["simulated"])
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 1.8), sharex="col", sharey="row")
    x = np.arange(len(SIZES))
    for j, (case, title) in enumerate(CASES):
        for i, (key, label) in enumerate((("recall", "Recall (%)"), ("loc_f1", "Loc-F1 (%)"))):
            ax = axes[i, j]
            for n, (m, (color, marker, name)) in enumerate(STYLE.items()):
                v = np.array([[r[f"attack_size={s:g}"][m][key] for s in SIZES] for r in runs[case]])
                xs = x + (n - 1) * 0.10
                ax.vlines(xs, v.min(0), v.max(0), color=color, lw=1.0, alpha=0.55)
                ax.plot(xs, v.mean(0), color=color, marker=marker, ms=4.2, lw=1.4, mec="white", mew=0.6, label=name, zorder=3)
            ax.set_ylim(0, 103), ax.set_yticks([0, 50, 100])
            ax.set_xticks(x, [f"{100 * s:g}" for s in SIZES]), ax.set_xlim(-0.35, len(SIZES) - 0.65)
            ax.grid(axis="y", color=GRID, lw=0.6), ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False), ax.tick_params(length=2, width=0.6)
            if i == 0:
                ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)
            if j == 0:
                ax.set_ylabel(label)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", frameon=False, handlelength=1.8, columnspacing=1.4, bbox_to_anchor=(0.55, 1.03))
    fig.supxlabel("Attack size (% of apparent power)", fontsize=7, x=0.55, y=0.005)
    fig.tight_layout(pad=0.3, w_pad=0.9, h_pad=0.7, rect=(0, 0.01, 1, 0.93))
    fig.savefig(a.out, metadata={"CreationDate": None} if a.out.endswith("pdf") else None)


if __name__ == "__main__":
    main()
