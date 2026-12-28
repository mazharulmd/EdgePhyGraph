"""
Aggregate train_eval.py records into mean ± sample std tables and episode-level tests.

    python scripts/summarize.py --runs experiments/v2 --out experiments/v2/summary --ref AMI

Windows of one episode overlap and are not independent, so uncertainty is computed over
episodes: a paired cluster bootstrap for Loc-F1 and a paired sign-flip test for detection
accuracy, both pooling the episodes of all dataset seeds. p-values are Holm-adjusted.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

METRICS = [("det_f1", "Det-F1 ↑"), ("det_auc_pr", "AUC-PR ↑"), ("far", "FAR ↓"), ("loc_f1", "Loc-F1 ↑"),
           ("theta_rmse_deg_recovered", "θ RMSE deg ↓"), ("pq_rmse_pu_recovered", "PQ RMSE p.u. ↓"),
           ("physics_residual_pu", "Phys. residual p.u. ↓")]


def holm(ps):
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - r)))
        out[i] = run
    return out


def sign_flip_p(d, n=20000, seed=0):
    """Two-sided paired sign-flip test on per-episode differences."""
    d = np.asarray(d, float)
    if not np.any(d):
        return 1.0
    s = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, len(d)))
    return float((1 + (np.abs(s @ d) >= abs(d.sum()) - 1e-12).sum()) / (n + 1))


def bootstrap_f1_diff(a, b, n=5000, seed=0):
    """95% CI of pooled Loc-F1(a) - Loc-F1(b), resampling episodes. a, b: [E, 2] = (TP, FP + FN)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    f1 = lambda x: 200 * x[..., 0] / np.maximum(2 * x[..., 0] + x[..., 1], 1)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    d = f1(a[idx].sum(1)) - f1(b[idx].sum(1))
    return float(f1(a.sum(0)) - f1(b.sum(0))), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="AMI")
    a = ap.parse_args()
    runs = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(a.runs, "*_s*_*.json"))):
        with open(p) as f:
            r = json.load(f)
        if "model" in r:
            runs[(r["case"], r["model"])][r["seed"]] = r
    out, md = {}, []
    for case in sorted({c for c, _ in runs}, reverse=True):
        models = [m for c, m in runs if c == case]
        for split in ("test", "zeroday"):
            rows = []
            for m in models:
                rs = runs[(case, m)]
                row = {"model": m, "seeds": sorted(rs), "params": next(iter(rs.values()))["params"]}
                for k, _ in METRICS:
                    v = [r[split][k] for r in rs.values() if r[split].get(k) is not None]
                    if v:
                        row[k] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None]
                ref = runs.get((case, a.ref), {})
                common = sorted(set(ref) & set(rs))
                if m != a.ref and common:
                    pair = lambda key: tuple(zip(*[(ref[s][split][key][e], rs[s][split][key][e])
                                                   for s in common for e in ref[s][split][key]]))
                    x, y = pair("episode_correct")
                    row["p_det"] = sign_flip_p(np.subtract(x, y))
                    x, y = pair("episode_loc_counts")
                    row["d_loc"] = bootstrap_f1_diff(x, y)
                    row["n_episodes"] = len(x)
                rows.append(row)
            tested = [r for r in rows if "p_det" in r]
            for r, p in zip(tested, holm([r["p_det"] for r in tested])):
                r["p_det_holm"] = p
            rows.sort(key=lambda r: -r["loc_f1"][0])
            out[f"{case}/{split}"] = rows
            shown = [(k, n) for k, n in METRICS if any(k in r for r in rows)]
            n_s = len({s for r in rows for s in r["seeds"]})
            md += [f"### {case}, {'unseen operating points' if split == 'test' else 'unseen target buses and N-1 lines'}"
                   f" ({n_s} dataset seeds, mean ± sample std)", "",
                   "| Model | " + " | ".join(n for _, n in shown) + f" | {a.ref} − model, Loc-F1 [95% CI] | p (det., Holm) |",
                   "|---|" + "---|" * (len(shown) + 2)]
            for r in rows:
                cell = lambda k: "–" if k not in r else (f"{r[k][0]:.1e}" if k == "physics_residual_pu" else (
                    f"{r[k][0]:.3f}" if "rmse" in k else f"{r[k][0]:.1f}") + ("" if r[k][1] is None else (
                        f" ± {r[k][1]:.3f}" if "rmse" in k else f" ± {r[k][1]:.1f}")))
                d = "–" if "d_loc" not in r else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*r["d_loc"])
                p = "–" if "p_det_holm" not in r else ("<0.001" if r["p_det_holm"] < 1e-3 else f"{r['p_det_holm']:.3f}")
                md.append(f"| {r['model']} | " + " | ".join(cell(k) for k, _ in shown) + f" | {d} | {p} |")
            md.append("")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(out, f, indent=1)
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
