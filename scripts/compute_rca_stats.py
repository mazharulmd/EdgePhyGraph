"""
Reproduces the paired statistical significance tests reported in Section VI-D
and Table VI of the EdgePhyGraph-SLM IEEE IoT-J manuscript directly from
results/full_paper/logs/rca_detailed_generations.json.

Tests computed on the N_eval = 44 1-to-1 aligned RCA evaluation windows:
  1. Two-sided paired Wilcoxon signed-rank test on PCS and EG-HR
     (plus rank-biserial correlation r and paired Cohen's d_z).
  2. Exact two-sided McNemar's binomial test on binary alert classification
     (pred_cls == true_cls).
  3. Holm-Bonferroni step-down family-wise error rate correction (alpha = 0.05).

Usage:
    python scripts/compute_rca_stats.py \
        --log results/full_paper/logs/rca_detailed_generations.json
"""

import argparse
import json
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon


PAIRWISE_COMPARISONS: List[Tuple[str, str]] = [
    ("EdgePhyGraph-SLM (Ours, 7B)", "Text-Only QLoRA (7B)"),
    ("EdgePhyGraph-SLM (Ours, 7B)", "Zero-Shot Qwen2.5-7B"),
    ("EdgePhyGraph-SLM (Qwen2.5-3B)", "Text-Only QLoRA (7B)"),
    ("EdgePhyGraph-SLM (Qwen2.5-3B)", "Zero-Shot Qwen2.5-7B"),
    ("EdgePhyGraph-SLM (Qwen2.5-3B)", "EdgePhyGraph-SLM (Ours, 7B)"),
    ("Ours w/o InfoNCE (7B)", "EdgePhyGraph-SLM (Ours, 7B)"),
    ("Ours Linear-Proj (7B)", "EdgePhyGraph-SLM (Ours, 7B)"),
]


def verify_alignment(data: Dict[str, List[dict]]) -> int:
    variants = list(data.keys())
    ref = data[variants[0]]
    n = len(ref)
    for v in variants[1:]:
        cur = data[v]
        if len(cur) != n:
            raise ValueError(f"Length mismatch for {v}: {len(cur)} vs {n}")
        for i, (r0, r1) in enumerate(zip(ref, cur)):
            if (r0["scenario"], r0["y_graph"], r0["gt"]) != (
                r1["scenario"],
                r1["y_graph"],
                r1["gt"],
            ):
                raise ValueError(f"Sample alignment mismatch at index {i} for {v}")
    return n


def paired_wilcoxon_stats(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    dz = mean_diff / std_diff if std_diff > 0 else 0.0

    nz = diff[diff != 0]
    wins = int(np.sum(diff > 0))
    losses = int(np.sum(diff < 0))
    ties = int(np.sum(diff == 0))

    if len(nz) == 0:
        return {
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "d_z": dz,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "r_rb": 0.0,
            "p_value": 1.0,
        }

    # Exact/approx two-sided Wilcoxon signed-rank test (zero_method="wilcox")
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    n_nz = len(nz)
    # Rank-biserial correlation from signed ranks
    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz)
    ranks = np.empty(n_nz, dtype=float)
    i = 0
    while i < n_nz:
        j = i
        while j + 1 < n_nz and abs_nz[order[j + 1]] == abs_nz[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    total_rank_sum = w_plus + w_minus
    r_rb = (w_plus - w_minus) / total_rank_sum if total_rank_sum > 0 else 0.0

    return {
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "d_z": dz,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "r_rb": r_rb,
        "p_value": float(res.pvalue),
    }


def exact_mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    n10 = int(np.sum((a_correct == 1) & (b_correct == 0)))
    n01 = int(np.sum((a_correct == 0) & (b_correct == 1)))
    total = n10 + n01
    if total == 0:
        p = 1.0
    else:
        p = float(binomtest(min(n10, n01), total, 0.5, alternative="two-sided").pvalue)
    return {"n10": n10, "n01": n01, "p_value": p}


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute paired Wilcoxon and exact McNemar RCA significance tests."
    )
    parser.add_argument(
        "--log",
        default="results/full_paper/logs/rca_detailed_generations.json",
        help="Path to rca_detailed_generations.json",
    )
    args = parser.parse_args()

    with open(args.log, "r", encoding="utf-8") as f:
        data = json.load(f)

    n = verify_alignment(data)
    print(f"[Verified] Exact 1-to-1 paired alignment across {len(data)} variants (N_eval = {n})\n")

    rows = []
    for va, vb in PAIRWISE_COMPARISONS:
        if va not in data or vb not in data:
            continue
        ra, rb = data[va], data[vb]
        pcs_a = np.array([x["PCS"] for x in ra], dtype=float)
        pcs_b = np.array([x["PCS"] for x in rb], dtype=float)
        eghr_a = np.array([x["EG_HR"] for x in ra], dtype=float)
        eghr_b = np.array([x["EG_HR"] for x in rb], dtype=float)
        cor_a = np.array([int(x["pred_cls"] == x["true_cls"]) for x in ra], dtype=int)
        cor_b = np.array([int(x["pred_cls"] == x["true_cls"]) for x in rb], dtype=int)

        w_pcs = paired_wilcoxon_stats(pcs_a, pcs_b)
        w_eghr = paired_wilcoxon_stats(eghr_a, eghr_b)
        mc = exact_mcnemar(cor_a, cor_b)
        rows.append((va, vb, w_pcs, w_eghr, mc))

    pcs_holm = holm_bonferroni([r[2]["p_value"] for r in rows])
    eghr_holm = holm_bonferroni([r[3]["p_value"] for r in rows])
    mc_holm = holm_bonferroni([r[4]["p_value"] for r in rows])

    for idx, (va, vb, wp, we, mc) in enumerate(rows):
        print(f"=== {va}  vs.  {vb} ===")
        print(
            f"  PCS   : diff={wp['mean_diff']:+6.2f} +/- {wp['std_diff']:5.2f} pp | "
            f"W/L/T={wp['wins']}/{wp['losses']}/{wp['ties']} | d_z={wp['d_z']:+.2f} | "
            f"r={wp['r_rb']:+.3f} | p={wp['p_value']:.3e} (Holm p={pcs_holm[idx]:.3e})"
        )
        print(
            f"  EG-HR : diff={we['mean_diff']:+6.2f} +/- {we['std_diff']:5.2f} pp | "
            f"W/L/T={we['wins']}/{we['losses']}/{we['ties']} | d_z={we['d_z']:+.2f} | "
            f"r={we['r_rb']:+.3f} | p={we['p_value']:.3e} (Holm p={eghr_holm[idx]:.3e})"
        )
        print(
            f"  Alert : exact McNemar n10={mc['n10']}, n01={mc['n01']} | "
            f"p={mc['p_value']:.3e} (Holm p={mc_holm[idx]:.3e})\n"
        )


if __name__ == "__main__":
    main()
