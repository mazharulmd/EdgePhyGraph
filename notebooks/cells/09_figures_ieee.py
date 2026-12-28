# ==============================================================================
# CELL 8: Stage 7 — Publication-Grade IEEE IoT-J Figures (300 DPI PDF & PNG)
# ==============================================================================

FIG_DIR = os.path.join(OUT_ROOT, "figures")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(name: str):
    plt.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.show()


# ------------------------------------------------------------------------------
# FIGURE 1: EdgePhyGraph-SLM System Architecture Diagram (Full-Width IEEE Fig. 1)
# ------------------------------------------------------------------------------
def draw_architecture_fig1():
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

    # Stage headers & background bands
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

    # Fast-path vs Slow-path dual-timescale bars
    ax.add_patch(FancyBboxPatch((0.8, 0.5), 57.0, 2.0, boxstyle="round,pad=0.1,rounding_size=0.4",
                                facecolor="#dcfce7", edgecolor="#15803d", linewidth=0.9))
    ax.text(29.3, 1.5, "FAST PATH — Continuous Edge Screening (< 50 ms / window, 30 Hz PMU stream)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#166534")
    ax.add_patch(FancyBboxPatch((59.3, 0.5), 39.9, 2.0, boxstyle="round,pad=0.1,rounding_size=0.4",
                                facecolor="#f3e8ff", edgecolor="#6d28d9", linewidth=0.9))
    ax.text(79.25, 1.5, "SLOW PATH — Event-Triggered RCA (on alert)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#5b21b6")

    # Stage 1 boxes
    box(1.8, 21.0, 15.5, 7.8, "Physical Telemetry (X_phy)",
        "Pandapower AC PF (30 Hz)\nV, theta, P, Q, f, dP_bal\nShape: N_bus x 15 x 6", "#ffffff", "#0284c7", fs_t=7.1)
    box(1.8, 12.2, 15.5, 7.6, "Cyber Forensics (X_cyber)",
        "SimPy C37.118 UDP / DNP3 TCP\nIAT, jitter, drop, retx, len,\nentropy, seq_gap, RTT (8 ch)", "#ffffff", "#0d9488", fs_t=7.1)
    box(1.8, 4.8, 15.5, 6.2, "Admittance Priors (Y_bus)",
        "G_uv, B_uv, |Y_uv|, S_max\nZero-leakage wire framing", "#ffffff", "#475569", fs_t=7.1)

    # Stage 2 box
    box(20.9, 10.5, 12.3, 15.5, "Dynamic Graph G^(t)",
        "V_phy: IEEE 39 / 118\nV_cyber: BFS GWs,\nRegional PDCs, Router\n\nE_phy (lines/trafos)\nE_cyber (LAN/WAN)\nE_cross (GW <-> Bus)",
        "#ffffff", "#2563eb")

    # Stage 3 boxes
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

    # Stage 4 boxes
    box(60.5, 19.6, 13.6, 9.0, "SwiGLU Projector",
        "Z_sub + E_pos^topo\nSiLU(W_g h) * W_u h\nZ_tilde: 8 x d_llm", "#ffffff", "#d97706")
    box(60.5, 8.2, 13.6, 8.4, "SupCon / InfoNCE",
        "De-dup L_align + cos\nvs. frozen SLM\nsummary embeddings\n(Training only)", "#fef3c7", "#b45309")

    # Stage 5 boxes
    box(78.0, 21.8, 20.0, 6.8, "Multimodal Prompt H_in",
        "[Z_tilde_graph ; E_prompt]\n8 soft graph tokens + telemetry", "#ffffff", "#7c3aed")
    box(78.0, 13.2, 20.0, 7.2, "4-Bit NF4 QLoRA SLM",
        "Qwen2.5-7B / 3B (Frozen NF4)\nLoRA r=16 (q,k,v,o) | L_RCA (w_l=2)", "#ffffff", "#6d28d9")
    box(78.0, 4.8, 20.0, 7.0, "RCA + AC-OPF Verifier",
        "Buses, GWs, Bias, Mitigation\nPCS (pp.runopp) & EG-HR audit", "#ede9fe", "#5b21b6")

    # Arrows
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
    save_fig("fig1_architecture")

draw_architecture_fig1()

# ------------------------------------------------------------------------------
# FIGURE 2: Training Convergence & Validation Curves (EVAL_CASE)
# ------------------------------------------------------------------------------
hist = HISTORIES[EVAL_CASE]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
ep_x = np.arange(1, len(hist["train_det"]) + 1)

axes[0].plot(ep_x, hist["train_det"], marker="o", ms=3, lw=1.7, color="#1d3557", label=r"Detection Focal Loss ($\mathcal{L}_{\mathrm{det}}$)")
axes[0].plot(ep_x, hist["train_align"], marker="s", ms=3, lw=1.7, color="#d97706", label=r"InfoNCE Alignment ($\mathcal{L}_{\mathrm{align}}$)")
axes[0].set_title(f"(a) Stage-1 Joint Training Losses ({EVAL_CASE.upper()})")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True, ls="--", alpha=0.35)
axes[0].legend(frameon=True)

axes[1].plot(ep_x, hist["val_det_f1"], marker="^", ms=3.5, lw=1.8, color="#0f766e", label="Val Detection F1 (%)")
axes[1].plot(ep_x, hist["val_loc_f1"], marker="D", ms=3.0, lw=1.8, color="#6d28d9", label="Val Bus Localization F1 (%)")
axes[1].set_title(f"(b) Validation Detection & Localization ({EVAL_CASE.upper()})")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("F1-Score (%)")
axes[1].set_ylim(0, 106)
axes[1].grid(True, ls="--", alpha=0.35)
axes[1].legend(frameon=True, loc="lower right")
plt.tight_layout()
save_fig("fig2_training_convergence")

# ------------------------------------------------------------------------------
# FIGURE 3: Baselines & Ablations Comparison (Det-F1, Loc-F1, FAR)
# ------------------------------------------------------------------------------
df_d = ALL_DET_TABLES[EVAL_CASE]
short_map = {
    "WLS + Chi2 BDD": "WLS-BDD",
    "1D-CNN-BiLSTM": "CNN-BiLSTM",
    "ChebNet-FDIA": "ChebNet",
    "ST-GATv2 (Phy-Only)": "ST-GATv2\n(Phy-Only)",
    "Cross-Attn Transformer": "Cross-Attn\nTransf.",
    "HGT (Hetero, No-Phy)": "HGT\n(No-Phy)",
    "Abl: Cyber-Only": "Abl:\nCyber-Only",
    "Abl: Unweighted Edges": "Abl:\nUnweighted",
    "EdgePhyGraph-SLM (Ours)": "Ours\n(PH-STGNN)",
}
labels = [short_map.get(m, m) for m in df_d["Model"]]
x = np.arange(len(labels))
w = 0.38

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.0))
axes[0].bar(x - w / 2, df_d["Det_F1_mean"], yerr=df_d["Det_F1_std"], capsize=2, width=w,
            color="#1e3a8a", label="Detection F1 (%)")
axes[0].bar(x + w / 2, df_d["Loc_F1_mean"], yerr=df_d["Loc_F1_std"], capsize=2, width=w,
            color="#0ea5e9", label="Bus Localization F1 (%)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=22, ha="right")
axes[0].set_ylim(0, 114)
axes[0].set_ylabel("Score (%)")
axes[0].set_title(f"(a) Detection & Localization vs. SOTA ({EVAL_CASE.upper()})")
axes[0].grid(axis="y", ls="--", alpha=0.35)
axes[0].legend(frameon=True, loc="upper left", ncol=2, fontsize=7.6)

cols_far = ["#94a3b8"] * (len(labels) - 1) + ["#dc2626"]
bars = axes[1].bar(x, df_d["FAR_mean"], yerr=df_d["FAR_std"], capsize=2, width=0.56, color=cols_far)
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels, rotation=22, ha="right")
far_top = max(float((df_d["FAR_mean"] + df_d["FAR_std"]).max()) * 1.28, 2.0)
axes[1].set_ylim(0, far_top)
axes[1].set_ylabel("False Alarm Rate (%)")
axes[1].set_title("(b) False Alarm Rate Across All Benign Confounders (Lower = Better)")
axes[1].grid(axis="y", ls="--", alpha=0.35)
for b in bars:
    hv = b.get_height()
    axes[1].text(b.get_x() + b.get_width() / 2, hv + far_top * 0.03, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.0)
plt.tight_layout()
save_fig("fig3_baselines_ablation")

# ------------------------------------------------------------------------------
# FIGURE 4: RCA Quality (PCS, EG-HR, ROUGE-L, BERTScore) & L4 Edge Latency
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0))
v_labels = [
    v.replace("EdgePhyGraph-SLM (Ours, ", "Ours (")
     .replace("EdgePhyGraph-SLM (", "Ours (")
     .replace("Qwen2.5-", "Q2.5-")
    for v in df_rca["Variant"]
]
xv = np.arange(len(v_labels))
wb = 0.25
axes[0].bar(xv - wb, df_rca["ROUGE_L"], width=wb, color="#64748b", label="ROUGE-L (%)")
axes[0].bar(xv, df_rca["PCS"], width=wb, color="#059669", label="PCS (%) [AC-OPF]")
axes[0].bar(xv + wb, df_rca["EG_HR"], width=wb, color="#dc2626", label="EG-HR (%) [Lower=Better]")
axes[0].set_xticks(xv)
axes[0].set_xticklabels(v_labels, rotation=20, ha="right")
axes[0].set_ylim(0, 112)
axes[0].set_ylabel("Percentage (%)")
axes[0].set_title("(a) RCA Fidelity, Physics-Consistency & Hallucinations")
axes[0].grid(axis="y", ls="--", alpha=0.35)
axes[0].legend(frameon=True, fontsize=7.5)

# Latency vs PCS trade-off on NVIDIA L4
ours_row = df_rca[df_rca["Variant"] == "EdgePhyGraph-SLM (Ours, 7B)"].iloc[0]
gnn_lat = float(df_d[df_d["Model"] == "EdgePhyGraph-SLM (Ours)"]["Lat_ms_mean"].iloc[0])
stages = ["PH-STGNN\nDetection", "SwiGLU\nProjector", "SLM TTFT\n(Prefill)", "SLM Full RCA\n(7B NF4)"]
ttft_v = float(ours_row["TTFT_ms"]) if not math.isnan(float(ours_row["TTFT_ms"])) else 10.0
lats = [max(gnn_lat, 0.05), max(float(ours_row["Proj_ms"]), 0.05), max(ttft_v, 0.5), max(float(ours_row["RCA_ms"]), 1.0)]
y_pos = np.arange(len(stages))
axes[1].barh(y_pos, lats, color=["#0f766e", "#d97706", "#3b82f6", "#7c3aed"], height=0.5)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(stages)
axes[1].set_xscale("log")
axes[1].set_xlabel("Single-Sample Synced Latency (ms, log scale)")
axes[1].set_title(f"(b) NVIDIA L4 Latency Profile (Peak VRAM: {ours_row['VRAM_GB']:.2f} GB)")
axes[1].axvline(50.0, color="#15803d", ls="--", lw=1.0, label="50 ms Detection Target")
axes[1].grid(axis="x", ls="--", alpha=0.35)
axes[1].legend(frameon=True, loc="lower right")
for yi, lv in enumerate(lats):
    axes[1].text(lv * 1.15, yi, f"{lv:.1f} ms", va="center", fontsize=7.8)
plt.tight_layout()
save_fig("fig4_rca_physics_latency")

# ------------------------------------------------------------------------------
# FIGURE 5: Robustness Stress Tests (SNR Sweep + Partial PMU Observability)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))
axes[0].plot(df_snr["SNR_dB"], df_snr["Det_F1"], marker="o", lw=1.9, color="#1e3a8a", label="Detection F1 (%)")
axes[0].plot(df_snr["SNR_dB"], df_snr["Loc_F1"], marker="s", lw=1.9, color="#059669", label="Localization F1 (%)")
axes[0].invert_xaxis()
axes[0].set_ylim(0, 108)
axes[0].set_xlabel("Measurement Noise SNR (dB, Higher Noise ->)")
axes[0].set_ylabel("F1-Score (%)")
axes[0].set_title("(a) Zero-Retrain SNR Robustness")
axes[0].grid(True, ls="--", alpha=0.35)
axes[0].legend(frameon=True)

axes[1].plot(df_obs["Observability_pct"], df_obs["Det_F1"], marker="o", lw=1.9, color="#1e3a8a", label="Detection F1 (%)")
axes[1].plot(df_obs["Observability_pct"], df_obs["Loc_F1"], marker="s", lw=1.9, color="#059669", label="Localization F1 (%)")
axes[1].invert_xaxis()
axes[1].set_ylim(0, 108)
axes[1].set_xlabel("PMU Bus Observability (%)")
axes[1].set_ylabel("F1-Score (%)")
axes[1].set_title("(b) Partial PMU Observability Robustness")
axes[1].grid(True, ls="--", alpha=0.35)
axes[1].legend(frameon=True)
plt.tight_layout()
save_fig("fig5_robustness_stress")

# ------------------------------------------------------------------------------
# FIGURE 6: Spatial Bus Localization on Held-Out Stealthy AC-FDIA Case Study
# ------------------------------------------------------------------------------
if "attack_case" in case_study:
    ac = case_study["attack_case"]
    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    bx = np.arange(len(ac["pred_node_probs"]))
    ax.bar(bx, ac["pred_node_probs"], color="#3b82f6", alpha=0.85, label="PH-STGNN Predicted Probability")
    aff = ac["affected_buses"]
    tgt = ac["target_buses"]
    ax.scatter(aff, [1.03] * len(aff), color="#f59e0b", marker="v", s=50, zorder=5, label="Coupled Cut-Set (Ground Truth)")
    ax.scatter(tgt, [1.10] * len(tgt), color="#dc2626", marker="*", s=85, zorder=6, label="Target Buses")
    n_th_plot = BEST_NODE_THRESHOLDS.get(EVAL_CASE, 0.5)
    ax.axhline(n_th_plot, color="#64748b", ls="--", lw=1.0, label=f"Threshold ({n_th_plot:.2f})")
    ax.set_xlabel(f"{EVAL_CASE.upper()} Bus Index")
    ax.set_ylabel("Compromise Score")
    ax.set_ylim(0, 1.20)
    ax.set_title(f"Spatial Subgraph Localization — {ac['scenario']} (Targets: {tgt}, GWs: {ac['compromised_gws']})")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(frameon=True, ncol=4, loc="upper right", fontsize=7.5)
    plt.tight_layout()
    save_fig("fig6_subgraph_localization")

print(f"[Cell 8 Complete] All 300-DPI PDF/PNG figures saved to {FIG_DIR}/")
