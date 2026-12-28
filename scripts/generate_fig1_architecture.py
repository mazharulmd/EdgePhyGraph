"""
Standalone vector generator for Figure 1 (EdgePhyGraph-SLM System Architecture).
Exports PDF (for Overleaf/IEEEtran), SVG, and 300-DPI PNG into paper/figures/.
(The same diagram is also generated automatically inside Cell 8 of the Colab notebook.)
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def generate_fig1(out_dir: str = "paper/figures"):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "serif"})

    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 35.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#0f172a", fs_t=8.0, fs_b=6.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
                           facecolor=fc, edgecolor=ec, linewidth=1.35)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.55, title, ha="center", va="top",
                fontsize=fs_t, fontweight="bold", color=title_c)
        if body:
            ax.text(x + w / 2, y + (h - 2.3) / 2, body, ha="center", va="center",
                    fontsize=fs_b, color="#1e293b", linespacing=1.28)

    def arrow(x1, y1, x2, y2, label="", color="#334155", ls="-", dy=0.9):
        ar = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                             color=color, linewidth=1.25, linestyle=ls)
        ax.add_patch(ar)
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="center",
                    fontsize=6.5, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

    bands = [
        (0.8, 17.5, "#f1f5f9", "#64748b", "Stage 1: SG-IIoT Ingestion"),
        (19.8, 14.5, "#eff6ff", "#2563eb", "Stage 2: Hetero-Graph"),
        (35.8, 22.0, "#ecfdf5", "#059669", "Stage 3: PH-STGNN (Trainable)"),
        (59.3, 16.0, "#fff7ed", "#d97706", "Stage 4: Alignment"),
        (76.8, 22.4, "#faf5ff", "#7c3aed", "Stage 5: Edge SLM & PCS"),
    ]
    for bx, bw, fc, ec, lbl in bands:
        bg = FancyBboxPatch((bx, 3.4), bw, 27.2, boxstyle="round,pad=0.2,rounding_size=1.0",
                            facecolor=fc, edgecolor=ec, linewidth=1.0, linestyle="--", alpha=0.65)
        ax.add_patch(bg)
        ax.text(bx + bw / 2, 31.6, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=ec)

    ax.add_patch(FancyBboxPatch((0.8, 0.5), 57.0, 2.0, boxstyle="round,pad=0.1,rounding_size=0.4",
                                facecolor="#dcfce7", edgecolor="#15803d", linewidth=0.9))
    ax.text(29.3, 1.5, "FAST PATH — Continuous Edge Screening (< 50 ms / window, 30 Hz PMU stream)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#166534")
    ax.add_patch(FancyBboxPatch((59.3, 0.5), 39.9, 2.0, boxstyle="round,pad=0.1,rounding_size=0.4",
                                facecolor="#f3e8ff", edgecolor="#6d28d9", linewidth=0.9))
    ax.text(79.25, 1.5, "SLOW PATH — Event-Triggered RCA (on alert)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#5b21b6")

    box(1.8, 21.0, 15.5, 7.8, "Physical Telemetry (X_phy)",
        "Pandapower AC PF (30 Hz)\nV, theta, P, Q, f, dP_bal\nShape: N_bus x 15 x 6", "#ffffff", "#0284c7", fs_t=7.1)
    box(1.8, 12.2, 15.5, 7.6, "Cyber Forensics (X_cyber)",
        "SimPy C37.118 UDP / DNP3 TCP\nIAT, jitter, drop, retx, len,\nentropy, seq_gap, RTT (8 ch)", "#ffffff", "#0d9488", fs_t=7.1)
    box(1.8, 4.8, 15.5, 6.2, "Admittance Priors (Y_bus)",
        "G_uv, B_uv, |Y_uv|, S_max\nZero-leakage wire framing", "#ffffff", "#475569", fs_t=7.1)

    box(20.9, 10.5, 12.3, 15.5, "Dynamic Graph G^(t)",
        "V_phy: IEEE 39 / 118\nV_cyber: BFS GWs,\nRegional PDCs, Router\n\nE_phy (lines/trafos)\nE_cyber (LAN/WAN)\nE_cross (GW <-> Bus)",
        "#ffffff", "#2563eb")

    box(37.0, 20.8, 9.2, 7.8, "Dilated 1D-TCN",
        "Type-specific\nd=1,2 + avg/max\nH^(0): |V| x 128", "#ffffff", "#059669", fs_t=7.4)
    box(47.6, 20.8, 9.2, 7.8, "2x Edge-GATv2",
        "4 heads, Y_bus\nadd. bias + gated\nc2p/p2c fusion", "#ffffff", "#059669", fs_t=7.4)
    box(37.0, 11.4, 9.2, 7.4, "Detection Head",
        "y_graph, p_v\nFocal Loss L_det", "#ffffff", "#047857", fs_t=7.4)
    box(47.6, 11.4, 9.2, 7.4, "Top-K Subgraph",
        "Select K=8 buses\nZ_sub: 8 x 128", "#ffffff", "#047857", fs_t=7.4)
    ax.text(46.8, 6.8, "L_det = L_FL(graph) + beta * L_FL(node)\nSeparates FDIA from N-1 / WAN bursts",
            ha="center", va="center", fontsize=6.5, color="#065f46", style="italic")

    box(60.5, 19.6, 13.6, 9.0, "SwiGLU Projector",
        "Z_sub + E_pos^topo\nSiLU(W_g h) * W_u h\nZ_tilde: 8 x d_llm", "#ffffff", "#d97706")
    box(60.5, 8.2, 13.6, 8.4, "SupCon / InfoNCE",
        "De-dup L_align + cos\nvs. frozen SLM\nsummary embeddings\n(Training only)", "#fef3c7", "#b45309")

    box(78.0, 21.8, 20.0, 6.8, "Multimodal Prompt H_in",
        "[Z_tilde_graph ; E_prompt]\n8 soft graph tokens + telemetry", "#ffffff", "#7c3aed")
    box(78.0, 13.2, 20.0, 7.2, "4-Bit NF4 QLoRA SLM",
        "Qwen2.5-7B / 3B (Frozen NF4)\nLoRA r=16 (q,k,v,o) | L_RCA (w_l=2)", "#ffffff", "#6d28d9")
    box(78.0, 4.8, 20.0, 7.0, "RCA + AC-OPF Verifier",
        "Buses, GWs, Bias, Mitigation\nPCS (pp.runopp) & EG-HR audit", "#ede9fe", "#5b21b6")

    arrow(17.4, 24.9, 20.8, 21.5)
    arrow(17.4, 16.0, 20.8, 17.5)
    arrow(17.4, 7.9, 20.8, 13.5)
    arrow(33.3, 19.5, 36.9, 24.0)
    arrow(46.3, 24.7, 47.5, 24.7)
    arrow(49.5, 20.7, 43.0, 18.9)
    arrow(52.2, 20.7, 52.2, 18.9)
    arrow(56.9, 15.1, 60.4, 23.0, label="Z_sub", dy=1.4)
    arrow(67.3, 19.5, 67.3, 16.7, color="#b45309", ls="--")
    arrow(74.2, 24.6, 77.9, 25.0, label="8 x d", dy=1.2)
    arrow(88.0, 21.7, 88.0, 20.5)
    arrow(88.0, 13.1, 88.0, 11.9)

    ax.text(50.0, 34.1, "EdgePhyGraph-SLM: Physics-Grounded Multi-Modal Graph-Language Architecture for Smart Grid IIoT",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0f172a")

    for ext in ("pdf", "svg", "png"):
        path = os.path.join(out_dir, f"fig1_architecture.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    generate_fig1()
