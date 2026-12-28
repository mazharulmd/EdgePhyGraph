"""
Automatically populates all \tbd{...} metric placeholders and table blocks in
paper/main.tex using the outputs produced by notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb.

Usage:
    python scripts/populate_latex_results.py \
        --metrics results/full_paper/metrics_summary.json \
        --tables-dir results/full_paper/tables \
        --tex-in paper/main.tex \
        --tex-out paper/main_filled.tex
"""

import argparse
import json
import os
import re


def fmt(val, decimals: int = 2, default: str = "--") -> str:
    if val is None:
        return default
    try:
        return f"{float(val):.{decimals}f}"
    except Exception:
        return default


def sum_split_total(rows: list, grid: str) -> tuple:
    g_rows = [r for r in rows if r["Grid"].lower() == grid.lower() and r["Split"] != "zeroday"]
    if not g_rows:
        return None, None
    tot = sum(int(r["Total_Windows"]) for r in g_rows)
    atk = sum(int(r["Attack_Windows"]) for r in g_rows)
    return tot, (100.0 * atk / max(tot, 1))


def read_table_if_exists(tables_dir: str, filename: str, fallback: str) -> str:
    path = os.path.join(tables_dir, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return fallback


def main():
    parser = argparse.ArgumentParser(description="Populate IEEE IoT-J LaTeX manuscript from Colab L4 results.")
    parser.add_argument("--metrics", required=True, help="Path to metrics_summary.json")
    parser.add_argument("--tables-dir", required=True, help="Directory containing table3_*.tex, table4_*.tex, table5_*.tex")
    parser.add_argument("--tex-in", default="paper/main.tex", help="Input template LaTeX file")
    parser.add_argument("--tex-out", default="paper/main_filled.tex", help="Output populated LaTeX file")
    args = parser.parse_args()

    with open(args.metrics, "r", encoding="utf-8") as f:
        m = json.load(f)

    with open(args.tex_in, "r", encoding="utf-8") as f:
        tex = f.read()

    ev = m.get("eval_case", "ieee39")
    o39 = m.get("ours_eval_case", {})
    o118 = m.get("ours_ieee118", {})
    rca = m.get("rca_headline", {})
    bdd39 = m.get("bdd", {}).get(ev, {})
    ds_rows = m.get("dataset_splits", [])

    ds39_tot, ds39_pct = sum_split_total(ds_rows, "ieee39")
    ds118_tot, ds118_pct = sum_split_total(ds_rows, "ieee118")

    replacements = {
        "ABS_DET_F1": fmt(o39.get("det_f1"), 2),
        "ABS_AUC_PR": fmt(o39.get("auc_pr"), 2),
        "ABS_FAR": fmt(o39.get("far"), 2),
        "ABS_LOC_F1": fmt(o39.get("loc_f1"), 2),
        "ABS_LAT_MS": fmt(o39.get("lat_ms"), 2),
        "ABS_PCS": fmt(rca.get("ours_7b_pcs"), 2),
        "ABS_EGHR": fmt(rca.get("ours_7b_eghr"), 2),
        "ABS_EGHR_RED": fmt(rca.get("eghr_reduction_vs_text_pct"), 1),
        "DS39_TOTAL": f"{ds39_tot:,}" if ds39_tot is not None else "--",
        "DS39_ATK_PCT": fmt(ds39_pct, 1),
        "DS118_TOTAL": f"{ds118_tot:,}" if ds118_tot is not None else "--",
        "DS118_ATK_PCT": fmt(ds118_pct, 1),
        "BDD39_FAR": fmt(bdd39.get("FAR"), 2),
        "BDD39_EVADE": fmt(bdd39.get("Stealth_Evasion_pct"), 2),
        "I118_DET_F1": fmt(o118.get("det_f1"), 2),
        "I118_LOC_F1": fmt(o118.get("loc_f1"), 2),
        "I118_LAT_MS": fmt(o118.get("lat_ms"), 2),
        "ZD39_DET_F1": fmt(o39.get("zeroday_det_f1"), 2),
        "ZD39_LOC_F1": fmt(o39.get("zeroday_loc_f1"), 2),
        "ZD118_DET_F1": fmt(o118.get("zeroday_det_f1"), 2),
        "ZS_PCS": fmt(rca.get("zero_shot_pcs"), 2),
        "ZS_EGHR": fmt(rca.get("zero_shot_eghr"), 2),
        "TXT_PCS": fmt(rca.get("text_only_pcs"), 2),
        "TXT_EGHR": fmt(rca.get("text_only_eghr"), 2),
        "OURS_VRAM_GB": fmt(rca.get("ours_7b_vram_gb"), 2),
        "OURS_TTFT_MS": fmt(rca.get("ours_7b_ttft_ms"), 0),
        "OURS_RCA_MS": fmt(rca.get("ours_7b_rca_ms"), 0),
        "OURS_POWER_W": fmt(rca.get("ours_7b_power_w"), 1),
        "TABLE3_IEEE39": read_table_if_exists(args.tables_dir, "table3_ieee39.tex", "% Missing table3_ieee39.tex"),
        "TABLE3_IEEE118": read_table_if_exists(
            args.tables_dir, "table3_ieee118.tex",
            "% Run Colab notebook with MODE='full_paper' to generate table3_ieee118.tex"
        ),
        "TABLE4_IEEE39": read_table_if_exists(args.tables_dir, f"table4_{ev}.tex", f"% Missing table4_{ev}.tex"),
        "TABLE5_IEEE39": read_table_if_exists(args.tables_dir, f"table5_{ev}.tex", f"% Missing table5_{ev}.tex"),
    }

    for key, val in replacements.items():
        escaped_key = key.replace("_", "\\_")
        tex = tex.replace(f"\\tbd{{{escaped_key}}}", val)
        tex = tex.replace(f"\\tbd{{{key}}}", val)

    with open(args.tex_out, "w", encoding="utf-8") as f:
        f.write(tex)

    remaining = re.findall(r"\\tbd\{[^}]+\}", tex)
    print(f"[OK] Wrote populated manuscript to: {args.tex_out}")
    print(f"[Check] Remaining \\tbd{{...}} tags ({len(remaining)}): {remaining}")


if __name__ == "__main__":
    main()
