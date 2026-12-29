"""
Result figures of the paper that are drawn from files under experiments/v2 (no data set or model needed).

    python scripts/plot_results.py --root experiments/v2 --out paper/figures

fig_example.pdf   one unseen-target window (scripts/example_window.py says how it was picked)
fig_ablation.pdf  change in Loc-F1 when a part is removed (summary.json)
fig_attacks.pdf   recall by attack type (stress/summary.json)
fig_queries.pdf   attacks caught after K queries (adaptive/summary.json)
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK, MUTED, GRID, RED = "#191919", "#555555", "#e3e3e3", "#c8322b"
STYLE = {"AMI": ("#257de0", "o", "EdgePhyGraph"), "AMI w/o inversion": ("#f47230", "s", "w/o inversion"),
         "PH-STGNN": ("#00b894", "^", "PH-STGNN"), "ARMA-GNN": ("#b0439b", "D", "ARMA-GNN")}
CASES = (("ieee39", "39-bus"), ("ieee118", "118-bus"))
PARTS = (("AMI w/o inversion", "Inversion"), ("AMI w/o physics layer", "Inversion + readout"),
         ("AMI w/o sparse prior", "Sparse prior"), ("AMI w/o zero-injection reduction", "Zero-inj. reduction"),
         ("AMI static topology", "Current topology"), ("AMI phy-only", "Traffic features"))
ATTACKS = (("sparse_ac", "Sparse"), ("line_overload", "Line overload"), ("load_redistribution", "Load redistribution"),
           ("partial_knowledge", "Partial knowledge"), ("timing_mimicry", "Timing mimicry"), ("slow_ramp", "Slow ramp"))


def load(root, *path):
    with open(os.path.join(root, *path)) as f:
        return json.load(f)


def clean(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6), ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False), ax.tick_params(length=2, width=0.6)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), metadata={"CreationDate": None})
    plt.close(fig)


def example(root, out):
    e = load(root, "example_window.json")
    xy, y, p = np.array(e["xy"]), np.array(e["y_node"], bool), np.array(e["node_probability"])
    hit = p > e["t_node"]
    fig = plt.figure(figsize=(3.45, 1.9))
    ax = fig.add_axes([0.0, 0.10, 0.595, 0.83])
    for f, t in e["branches"]:
        ax.plot(*xy[[f, t]].T, color="#b9b9b9", lw=0.8, zorder=1, solid_capstyle="round")
    ax.scatter(*xy[~y & ~hit].T, s=13, fc="white", ec="#8d8d8d", lw=0.7, zorder=2)
    ax.scatter(*xy[y & hit].T, s=48, fc="#257de0", ec="#257de0", lw=0.8, zorder=3)
    ax.scatter(*xy[y & ~hit].T, s=48, fc="white", ec=RED, lw=1.3, zorder=3)
    ax.scatter(*xy[~y & hit].T, s=48, fc="#f2a600", ec="#f2a600", lw=0.8, zorder=3)
    for b in np.where(y | hit)[0]:
        ax.text(*xy[b], str(b + 1), ha="center", va="center_baseline", fontsize=5.0, zorder=4,
                color="white" if y[b] and hit[b] else INK, fontweight="bold")
    for b in e["target_buses"]:
        ax.scatter(*xy[b], s=112, fc="none", ec=INK, lw=0.9, zorder=3)
    ax.set_aspect("equal"), ax.axis("off"), ax.margins(0.05)
    dot = dict(marker="o", ls="", ms=5.2)
    items = [Line2D([], [], mfc="#257de0", mec="#257de0", label="changed, found", **dot),
             Line2D([], [], mfc="white", mec=RED, mew=1.2, label="changed, missed", **dot)]
    if (~y & hit).any():
        items.append(Line2D([], [], mfc="#f2a600", mec="#f2a600", label="false", **dot))
    items.append(Line2D([], [], marker="o", ls="", ms=7.0, mfc="none", mec=INK, mew=0.8, label="target"))
    fig.legend(handles=items, loc="lower left", bbox_to_anchor=(-0.01, -0.025), ncol=len(items), frameon=False, fontsize=6.2,
               handletextpad=0.1, columnspacing=0.7)

    ax = fig.add_axes([0.725, 0.265, 0.265, 0.665])
    t, h = np.array(e["true_dP"]), np.array(e["estimated_dP"])
    show = np.where(np.abs(t) > 0.02)[0]
    show = show[np.argsort(t[show])]
    for i, b in enumerate(show):
        ax.plot([t[b], h[b]], [i, i], color="#c9c9c9", lw=1.2, zorder=1, solid_capstyle="butt")
    ax.scatter(t[show], range(len(show)), s=17, fc="white", ec=RED, lw=1.1, zorder=3, label="true")
    ax.scatter(h[show], range(len(show)), s=17, fc="#257de0", ec="white", lw=0.4, zorder=3, label="estimated")
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_yticks(range(len(show)), [f"{b + 1}" for b in show]), ax.set_ylabel("Bus", labelpad=1)
    ax.set_xlabel("Change of $P$ (p.u.)", labelpad=1), ax.set_xlim(-0.4, 0.55), ax.set_xticks([-0.3, 0, 0.3])
    clean(ax, "x")
    ax.legend(loc="lower right", bbox_to_anchor=(1.07, -0.02), frameon=False, fontsize=6.2, handletextpad=0.0, borderpad=0.1, labelspacing=0.2)
    fig.text(0.01, 0.955, "(a) Buses", fontsize=7, fontweight="bold"), fig.text(0.665, 0.955, "(b) Size", fontsize=7, fontweight="bold")
    save(fig, out, "fig_example.pdf")


def ablation(root, out):
    s = load(root, "summary.json")
    s = s.get("detection", s)
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55), sharey=True)
    for ax, (case, title) in zip(axes, CASES):
        for k, (split, face, label) in enumerate((("test", "#257de0", "known targets"), ("zeroday", "white", "unseen targets"))):
            rows = {r["model"]: r for r in s[f"{case}/{split}"]}
            for i, (m, _) in enumerate(PARTS):
                d, lo, hi = (-rows[m]["d_loc"][j] for j in (0, 2, 1))
                yy = i + (k - 0.5) * 0.32
                ax.plot([lo, hi], [yy, yy], color="#257de0", lw=1.2, zorder=2, solid_capstyle="butt")
                ax.plot(d, yy, "o", ms=4.4, mfc=face, mec="#257de0", mew=1.0, zorder=3, label=label if i == 0 else None)
        ax.axvline(0, color=INK, lw=0.7, zorder=1)
        ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3), ax.set_xlim(-22.5, 6.5), ax.set_xticks([-20, -15, -10, -5, 0, 5])
        clean(ax, "x")
    axes[0].set_ylim(len(PARTS) - 0.5, -0.5), axes[0].set_yticks(range(len(PARTS)), [n for _, n in PARTS])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", frameon=False, bbox_to_anchor=(0.6, 1.03), handletextpad=0.1, columnspacing=1.4)
    fig.supxlabel("Change in Loc-F1 when the part is removed (points)", fontsize=7, x=0.6, y=0.005)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.01, 1, 0.915))
    save(fig, out, "fig_ablation.pdf")


def attacks(root, out):
    s = load(root, "stress", "summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55), sharey=True)
    for ax, (case, title) in zip(axes, CASES):
        for i, (key, _) in enumerate(ATTACKS):
            v = {m: s[case]["stored"]["test"][m]["by"][key]["recall"][0] for m in ("PH-STGNN", "AMI w/o inversion", "AMI")}
            for n, (m, x) in enumerate(v.items()):
                c, mk, name = STYLE[m]
                ax.plot(x, i + (1 - n) * 0.24, mk, ms=4.2 if m == "PH-STGNN" else 3.8, color=c, mec="white", mew=0.5, zorder=4 if m == "AMI" else 3, label=name if i == 0 else None)
        ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3), ax.set_xlim(40, 102), ax.set_xticks([50, 75, 100])
        ax.set_xlabel("Recall (%)", labelpad=1), clean(ax, "x")
        for i in range(1, len(ATTACKS)):
            ax.axhline(i - 0.5, color=GRID, lw=0.5, zorder=0)
    axes[0].set_ylim(len(ATTACKS) - 0.5, -0.5), axes[0].set_yticks(range(len(ATTACKS)), [n for _, n in ATTACKS])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.55, 1.035), handletextpad=0.1, columnspacing=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.90))
    save(fig, out, "fig_attacks.pdf")


def queries(root, out):
    s = load(root, "adaptive", "summary.json")
    ks = (1, 10, 100)
    fig, axes = plt.subplots(1, 4, figsize=(3.45, 1.45), sharey=True)
    for j, ((case, title), size) in enumerate((c, z) for c in CASES for z in ("0.25", "0.5")):
        ax = axes[j]
        for m in ("ARMA-GNN", "PH-STGNN", "AMI w/o inversion", "AMI"):
            c, mk, name = STYLE[m]
            v = [s[case]["caught"][m][size][f"K{k}"]["all"][0] for k in ks]
            ax.plot(range(3), v, color=c, marker=mk, ms=4.0, lw=1.3, mec="white", mew=0.5, label=name, zorder=4 if m == "AMI" else 3, clip_on=False)
        ax.set_title(f"{title}\n{100 * float(size):.0f}% size", fontsize=7, pad=3, linespacing=1.05, fontweight="bold")
        ax.set_xticks(range(3), [str(k) for k in ks]), ax.set_xlim(-0.25, 2.25), ax.set_ylim(0, 102), ax.set_yticks([0, 25, 50, 75, 100])
        clean(ax)
    axes[0].set_ylabel("Attacks caught (%)", labelpad=1)
    fig.supxlabel("Number of queries $K$", fontsize=7, x=0.55, y=0.005)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.52, 1.03), fontsize=6.5, handlelength=1.3,
               handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0.01, 1, 0.925))
    save(fig, out, "fig_queries.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="experiments/v2")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "stixsans", "font.size": 7, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "legend.fontsize": 7})
    for draw in (example, ablation, attacks, queries):
        draw(a.root, a.out)


if __name__ == "__main__":
    main()
