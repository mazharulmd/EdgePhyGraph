"""
Vector generator for Fig. 1 (attack-manifold inversion pipeline).
Exports PDF (for Overleaf/IEEEtran) and SVG into paper/figures/.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, BLUE, ORANGE, LINE = "#191919", "#555555", "#257de0", "#c2500f", "#9a9a9a"


def generate_fig1(out_dir: str = "paper/figures", exts=("pdf", "svg")):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "stix", "pdf.fonttype": 42, "svg.fonttype": "path"})
    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100), ax.set_ylim(0, 35.6), ax.axis("off")

    def box(x, y, w, h, title, lines=(), fc="white", ec=LINE, tc=INK, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", facecolor=fc, edgecolor=ec, linewidth=lw))
        ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=tc)
        step, mid = 3.0, y + (h - 3.6) / 2
        for i, t in enumerate(lines):
            ax.text(x + w / 2, mid + step * ((len(lines) - 1) / 2 - i), t, ha="center", va="center", fontsize=6.7, color=INK)

    def arrow(p, q, color=MUTED, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.2,head_width=1.7", color=color, linewidth=0.9,
                                     linestyle=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

    # inputs
    box(0.5, 22.6, 17.5, 12.0, "Received telemetry", (r"$V,\theta,P,Q$ per bus", "15 frames at 30 Hz", "possibly forged"))
    box(0.5, 11.6, 17.5, 9.2, "Gateway traffic", ("8 features per gateway", "delay, jitter, loss, ..."))
    box(0.5, 0.8, 17.5, 9.0, "Breaker status", ("line parameters", r"live $\mathbf{Y}_{\mathrm{bus}}$"))
    # encoder
    box(23.0, 11.6, 15.5, 23.0, "Graph encoder", ("temporal convolution", "per node,", "2 attention layers on", "buses, gateways,", "PDCs, router"))
    # predicted quantities
    box(43.3, 11.6, 16.6, 23.0, "Per-bus estimates", (r"$\hat{\mathbf{s}}$: injections expected", "without an attack", r"$\mathbf{\Sigma}$: their uncertainty", r"$\mathbf{g}$: prior log-odds", "of a forged state"))
    # inversion
    ax.add_patch(FancyBboxPatch((64.6, 0.8), 17.4, 33.8, boxstyle="round,pad=0,rounding_size=0.8", facecolor="#e9f2fc", edgecolor=BLUE, linewidth=1.3))
    ax.text(73.3, 33.6, "Inversion layer", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#1a5fb0")
    for y, t in ((29.9, "reduced AC Jacobian"), (26.9, r"$\mathbf{S}=\mathbf{J}_{FF}-\mathbf{J}_{FZ}\mathbf{J}_{ZZ}^{-1}\mathbf{J}_{ZF}$"),
                 (22.6, "posterior of the state bias"), (19.6, r"$\hat{\mathbf{c}}=\mathrm{E}[\mathbf{c}\,|\,\mathbf{s}_{rx}-\hat{\mathbf{s}},\mathbf{\Sigma},\mathbf{g}]$"),
                 (15.3, r"refine $\mathbf{g}$ from evidence"), (12.5, r"(3 unrolled steps)"),
                 (8.2, "exact forged injections"), (5.2, r"$\hat{\mathbf{a}}=\mathbf{h}(\mathbf{x}_{rx})-\mathbf{h}(\mathbf{x}_{rx}-\hat{\mathbf{c}})$")):
        ax.text(73.3, y, t, ha="center", va="top", fontsize=6.7, color=INK)
    # outputs
    box(86.6, 25.8, 12.9, 8.8, "Alarm", ("window under", "attack or not"), ec=ORANGE, tc=ORANGE)
    box(86.6, 13.6, 12.9, 10.2, "Location", ("forged buses", "and cut-set"), ec=ORANGE, tc=ORANGE)
    box(86.6, 0.8, 12.9, 10.8, "Correction", (r"$\mathbf{x}_{rx}-\hat{\mathbf{c}}$", r"$\mathbf{s}_{rx}-\hat{\mathbf{a}}$"), ec=ORANGE, tc=ORANGE)

    arrow((18.0, 28.6), (23.0, 28.6))
    arrow((18.0, 16.2), (23.0, 16.2))
    arrow((38.5, 23.1), (43.3, 23.1))
    arrow((59.9, 23.1), (64.6, 23.1), BLUE)
    ax.plot([18.0, 30.7], [5.3, 5.3], color=MUTED, lw=0.9, solid_capstyle="butt")
    arrow((30.7, 5.3), (30.7, 11.6))
    arrow((30.7, 5.3), (64.6, 5.3), BLUE)
    ax.text(47.6, 6.0, "topology and line parameters", ha="center", va="bottom", fontsize=6.7, color=MUTED)
    for y in (30.2, 18.7, 6.2):
        arrow((82.0, y), (86.6, y), ORANGE)
    for ext in exts:
        fig.savefig(os.path.join(out_dir, f"fig1_architecture.{ext}"), metadata={"Date": None} if ext == "svg" else {"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    generate_fig1()
    print("Wrote paper/figures/fig1_architecture.pdf and .svg")
