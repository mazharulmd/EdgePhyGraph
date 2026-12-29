"""
Aggregate train_eval.py records into mean ± sample std tables and episode-level tests.

    python scripts/summarize.py --runs experiments/v2 experiments/v2/baselines --out experiments/v2/summary --ref AMI

If several directories hold the same case, model and seed, the last one counts.

Windows of one episode overlap and are not independent, so uncertainty is computed over
episodes. Loc-F1: difference of the seed means with a paired cluster bootstrap that resamples
episodes within each dataset seed. Detection accuracy: paired sign-flip test over the episodes
of all seeds, Holm-adjusted. --seeds restricts the runs, for example to seeds not used in development.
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


def bootstrap_f1_diff(a, b, n=5000, seed=0, groups=None):
    """
    Loc-F1(a) - Loc-F1(b) with a 95% CI from resampled episodes. a, b: [E, 2] = (TP, FP + FN).
    With groups (one dataset seed per episode) F1 is computed per group and averaged, so the
    estimate is the difference of the two seed means shown in the tables.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    groups = np.zeros(len(a)) if groups is None else np.asarray(groups)
    f1 = lambda x: 200 * x[..., 0] / np.maximum(2 * x[..., 0] + x[..., 1], 1)
    rng, point, boot = np.random.default_rng(seed), [], []
    for g in np.unique(groups):
        x, y = a[groups == g], b[groups == g]
        idx = rng.integers(0, len(x), size=(n, len(x)))
        point.append(f1(x.sum(0)) - f1(y.sum(0)))
        boot.append(f1(x[idx].sum(1)) - f1(y[idx].sum(1)))
    lo, hi = np.percentile(np.mean(boot, 0), [2.5, 97.5])
    return float(np.mean(point)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="AMI")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    a = ap.parse_args()
    runs = defaultdict(dict)
    for p in (p for d in a.runs for p in sorted(glob.glob(os.path.join(d, "*_s*_*.json")))):
        with open(p) as f:
            r = json.load(f)
        if "model" in r and (a.seeds is None or r["seed"] in a.seeds):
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
                    row["d_loc"] = bootstrap_f1_diff(x, y, groups=[s for s in common for _ in ref[s][split]["episode_loc_counts"]])
                    row["d_loc_seeds"] = {s: ref[s][split]["loc_f1"] - rs[s][split]["loc_f1"] for s in common}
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
