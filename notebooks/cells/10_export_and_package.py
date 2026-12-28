# ==============================================================================
# CELL 9: Stage 8 — Export metrics_summary.json, IEEE LaTeX Tables & ZIP Bundle
# ==============================================================================

def fmt_pm(mean_v: float, std_v: float, decimals: int = 2) -> str:
    if len(CONFIG["seeds"]) > 1 and std_v > 0:
        return f"{mean_v:.{decimals}f}$\\pm${std_v:.{decimals}f}"
    return f"{mean_v:.{decimals}f}"


def build_ieee_table3_latex(case_name: str, df: pd.DataFrame) -> str:
    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        f"\\caption{{Stealthy AC-FDIA Detection and Localization on {case_name.upper()} (Chronological Test Split).}}",
        f"\\label{{tab:det_{case_name}}}",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Det-F1 (\\%)} & \\textbf{AUC-PR (\\%)} & \\textbf{FAR (\\%)} & \\textbf{Loc-F1 (\\%)} & \\textbf{Lat. (ms)} \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        m = str(r["Model"]).replace("&", "\\&").replace("_", "\\_")
        is_ours = "Ours" in str(r["Model"])
        f1_s = fmt_pm(r["Det_F1_mean"], r["Det_F1_std"], 2)
        ap_s = fmt_pm(r["AUC_PR_mean"], r["AUC_PR_std"], 2)
        far_s = fmt_pm(r["FAR_mean"], r["FAR_std"], 2)
        lf1_s = fmt_pm(r["Loc_F1_mean"], r["Loc_F1_std"], 2)
        lat_s = f"{r['Lat_ms_mean']:.2f}"
        if is_ours:
            lines.append("\\midrule")
            lines.append(f"\\textbf{{{m}}} & \\textbf{{{f1_s}}} & \\textbf{{{ap_s}}} & \\textbf{{{far_s}}} & \\textbf{{{lf1_s}}} & \\textbf{{{lat_s}}} \\\\")
        else:
            lines.append(f"{m} & {f1_s} & {ap_s} & {far_s} & {lf1_s} & {lat_s} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_ieee_table4_latex(case_name: str, df: pd.DataFrame) -> str:
    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        f"\\caption{{RCA Generation Quality, Closed-Loop AC-OPF Physics-Consistency (PCS), Hallucination Rate (EG-HR), and NVIDIA L4 Profiling on {case_name.upper()}.}}",
        f"\\label{{tab:rca_{case_name}}}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        "\\textbf{SLM Variant} & \\textbf{Det-F1} & \\textbf{ROUGE-L} & \\textbf{BERTSc.} & \\textbf{PCS $\\uparrow$} & \\textbf{EG-HR $\\downarrow$} & \\textbf{Topo-HR} & \\textbf{TTFT (ms)} & \\textbf{RCA (ms)} & \\textbf{VRAM (GB)} & \\textbf{Power (W)} \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        v = str(r["Variant"]).replace("_", "\\_")
        bs_s = "--" if pd.isna(r["BERTScore"]) else f"{r['BERTScore']:.2f}"
        pw_s = "--" if pd.isna(r["Power_W"]) else f"{r['Power_W']:.1f}"
        tt_s = "--" if pd.isna(r["TTFT_ms"]) else f"{r['TTFT_ms']:.0f}"
        row_s = (
            f"{v} & {r['RCA_Det_F1']:.2f} & {r['ROUGE_L']:.2f} & {bs_s} & "
            f"{r['PCS']:.2f} & {r['EG_HR']:.2f} & {r['Topo_HR']:.2f} & "
            f"{tt_s} & {r['RCA_ms']:.0f} & {r['VRAM_GB']:.2f} & {pw_s} \\\\"
        )
        lines.append(row_s)
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    return "\n".join(lines)


def build_ieee_table5_latex(case_name: str, df: pd.DataFrame) -> str:
    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        f"\\caption{{Per-Attack-Mode and Benign Confounder Performance on {case_name.upper()}.}}",
        f"\\label{{tab:scenarios_{case_name}}}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\renewcommand{\\arraystretch}{1.1}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\textbf{Scenario} & \\textbf{Type} & \\textbf{N} & \\textbf{Acc. (\\%)} & \\textbf{Loc-F1} & \\textbf{FAR (\\%)} \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        sc = str(r["Scenario"]).replace("_", "\\_")
        lf = "--" if pd.isna(r["Loc_F1_pct"]) else f"{r['Loc_F1_pct']:.1f}"
        lines.append(f"{sc} & {r['Category']} & {int(r['Samples'])} & {r['Accuracy_pct']:.1f} & {lf} & {r['FAR_pct']:.1f} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines)


tex_blocks = []
for cname in CONFIG["cases"]:
    t3 = build_ieee_table3_latex(cname, ALL_DET_TABLES[cname])
    tex_blocks.append(t3)
    with open(os.path.join(OUT_ROOT, "tables", f"table3_{cname}.tex"), "w", encoding="utf-8") as f:
        f.write(t3 + "\n")

t4 = build_ieee_table4_latex(EVAL_CASE, df_rca)
t5 = build_ieee_table5_latex(EVAL_CASE, df_scenarios)
tex_blocks.extend([t4, t5])
with open(os.path.join(OUT_ROOT, "tables", f"table4_{EVAL_CASE}.tex"), "w", encoding="utf-8") as f:
    f.write(t4 + "\n")
with open(os.path.join(OUT_ROOT, "tables", f"table5_{EVAL_CASE}.tex"), "w", encoding="utf-8") as f:
    f.write(t5 + "\n")

all_tex_path = os.path.join(OUT_ROOT, "tables", "ieee_iotj_tables.tex")
with open(all_tex_path, "w", encoding="utf-8") as f:
    f.write("\n\n".join(tex_blocks) + "\n")

# Build unified metrics_summary.json consumed by scripts/populate_latex_results.py
ours_det_39 = ALL_DET_TABLES[EVAL_CASE][ALL_DET_TABLES[EVAL_CASE]["Model"] == "EdgePhyGraph-SLM (Ours)"].iloc[0]
ours_zd_39 = ALL_ZERODAY_TABLES[EVAL_CASE][ALL_ZERODAY_TABLES[EVAL_CASE]["Model"] == "EdgePhyGraph-SLM (Ours)"].iloc[0]
ours_rca_7b = df_rca[df_rca["Variant"] == "EdgePhyGraph-SLM (Ours, 7B)"].iloc[0]
text_rca_7b = df_rca[df_rca["Variant"] == "Text-Only QLoRA (7B)"].iloc[0]
zs_rca_7b = df_rca[df_rca["Variant"] == "Zero-Shot Qwen2.5-7B"].iloc[0]

eghr_red_vs_text = (
    ((float(text_rca_7b["EG_HR"]) - float(ours_rca_7b["EG_HR"])) / max(float(text_rca_7b["EG_HR"]), 1e-6)) * 100.0
    if float(text_rca_7b["EG_HR"]) > 0 else 0.0
)

summary_json = {
    "mode": CONFIG["mode"],
    "gpu_name": gpu_name,
    "cases_run": CONFIG["cases"],
    "seeds": CONFIG["seeds"],
    "eval_case": EVAL_CASE,
    "bdd": {c: {k: float(v) for k, v in BDD_REPORTS[c].items()} for c in CONFIG["cases"]},
    "ours_eval_case": {
        "det_f1": float(ours_det_39["Det_F1_mean"]),
        "det_f1_std": float(ours_det_39["Det_F1_std"]),
        "auc_pr": float(ours_det_39["AUC_PR_mean"]),
        "far": float(ours_det_39["FAR_mean"]),
        "far_95tpr": float(ours_det_39["FAR_95TPR_mean"]),
        "loc_f1": float(ours_det_39["Loc_F1_mean"]),
        "loc_f1_std": float(ours_det_39["Loc_F1_std"]),
        "topk_rec": float(ours_det_39["TopK_Rec_mean"]),
        "sub_iou": float(ours_det_39["Sub_IoU_mean"]),
        "lat_ms": float(ours_det_39["Lat_ms_mean"]),
        "zeroday_det_f1": float(ours_zd_39["Det_F1_mean"]),
        "zeroday_loc_f1": float(ours_zd_39["Loc_F1_mean"]),
    },
    "rca_headline": {
        "ours_7b_pcs": float(ours_rca_7b["PCS"]),
        "ours_7b_eghr": float(ours_rca_7b["EG_HR"]),
        "ours_7b_rouge": float(ours_rca_7b["ROUGE_L"]),
        "ours_7b_bert": None if pd.isna(ours_rca_7b["BERTScore"]) else float(ours_rca_7b["BERTScore"]),
        "ours_7b_ttft_ms": float(ours_rca_7b["TTFT_ms"]),
        "ours_7b_rca_ms": float(ours_rca_7b["RCA_ms"]),
        "ours_7b_vram_gb": float(ours_rca_7b["VRAM_GB"]),
        "ours_7b_power_w": None if pd.isna(ours_rca_7b["Power_W"]) else float(ours_rca_7b["Power_W"]),
        "text_only_pcs": float(text_rca_7b["PCS"]),
        "text_only_eghr": float(text_rca_7b["EG_HR"]),
        "zero_shot_pcs": float(zs_rca_7b["PCS"]),
        "zero_shot_eghr": float(zs_rca_7b["EG_HR"]),
        "eghr_reduction_vs_text_pct": float(eghr_red_vs_text),
    },
    "dataset_splits": dataset_summary_rows,
}

if "ieee118" in ALL_DET_TABLES:
    o118 = ALL_DET_TABLES["ieee118"][ALL_DET_TABLES["ieee118"]["Model"] == "EdgePhyGraph-SLM (Ours)"].iloc[0]
    z118 = ALL_ZERODAY_TABLES["ieee118"][ALL_ZERODAY_TABLES["ieee118"]["Model"] == "EdgePhyGraph-SLM (Ours)"].iloc[0]
    summary_json["ours_ieee118"] = {
        "det_f1": float(o118["Det_F1_mean"]),
        "auc_pr": float(o118["AUC_PR_mean"]),
        "far": float(o118["FAR_mean"]),
        "loc_f1": float(o118["Loc_F1_mean"]),
        "lat_ms": float(o118["Lat_ms_mean"]),
        "zeroday_det_f1": float(z118["Det_F1_mean"]),
    }

summary_path = os.path.join(OUT_ROOT, "metrics_summary.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary_json, f, indent=2)

print("\n% ==================== READY-TO-PASTE IEEE IoT-J LATEX TABLES ====================")
print("\n\n".join(tex_blocks))

# Package everything (excluding bulky LoRA weights? Keep light adapter weights < 60 MB inside zip!)
zip_name = f"EdgePhyGraph_SLM_Results_{MODE}.zip"
zip_path = os.path.join(OUT_ROOT, zip_name)
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(OUT_ROOT):
        for fn in files:
            if fn.endswith(".zip"):
                continue
            fp = os.path.join(root, fn)
            zf.write(fp, arcname=os.path.relpath(fp, OUT_ROOT))

print(f"\n[DONE] Bundle created: {zip_path} ({os.path.getsize(zip_path) / (1024**2):.1f} MB)")

if USE_GOOGLE_DRIVE:
    dst = os.path.join(DRIVE_DIR, zip_name)
    shutil.copy2(zip_path, dst)
    print(f"[Drive] Copied archive to: {dst}")

try:
    from google.colab import files
    files.download(zip_path)
except Exception:
    print(f"Download '{zip_path}' manually from the Colab file browser on the left.")
