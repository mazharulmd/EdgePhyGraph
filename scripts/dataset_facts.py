"""
Facts about v2 datasets that the paper quotes: sizes, attack sizes, unseen target sets, and the
conditioning of the reduced Jacobian S = J_FF - J_FZ J_ZZ^-1 J_ZF.

    python scripts/dataset_facts.py --data data/ieee39_s42.pkl data/ieee118_s42.pkl --out experiments/v2/dataset_facts.json
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from train_eval import Workspace


def facts(path, n_clean=300):
    import torch
    torch.set_num_threads(1)
    ws = Workspace(path)
    r = {"case": ws.case, "seed": ws.seed, "gateways": ws.sim.n_gateways, "pdcs": ws.sim.n_pdcs,
         "protected": int(ws.bank["protected"].sum()), "attackable": int(ws.bank["free"].sum())}
    sets = {k: {tuple(sorted(w["target_buses"])) for w in v if w["y_graph"]} for k, v in ws.splits.items()}
    for k, v in ws.splits.items():
        y = np.array([w["y_graph"] for w in v]) > 0
        q = y.mean()
        r[k] = {"windows": len(v), "attacked": int(y.sum()), "episodes": len({w["episode_id"] for w in v}),
                "always_alarm_f1": 100 * float(2 * q / (1 + q))}
        eps = {w["episode_id"]: tuple(sorted(w["target_buses"])) for w in v if w["y_graph"]}
        r[k]["attacks_with_new_target_set"] = 100 * float(np.mean([t not in sets["train"] for t in eps.values()]))
        size = [np.hypot(*w["forged_pq"].T).max() for w in v if w["y_graph"]]
        r[k]["largest_forged_injection_pu"] = float(max(size))
        r[k]["median_forged_injection_pu"] = float(np.median(size))
    d = ws.tensors["test"]
    ac = ws.epg.ACManifoldLayer(ws.bank).double()
    x = d["clean_last"].double()
    s, _ = ac.reduce(ac.jacobian(x[:n_clean, :, 0], x[:n_clean, :, 1], d["topo_idx"][:n_clean]))
    sv = torch.linalg.svdvals(s)
    r["S_size"], r["S_min_singular_median"] = s.shape[1], float(sv[:, -1].median())
    r["S_min_singular_smallest"] = float(sv[:, -1].min())
    y = d["y_graph"] > 0.5
    c, a, x, topo = d["state_bias"][y].double(), d["forged_pq"][y].double(), x[y], d["topo_idx"][y]
    s, _ = ac.reduce(ac.jacobian(x[..., 0] + c[..., 0], x[..., 1] + c[..., 1], topo))
    lin = (s @ torch.cat([c[..., 1], c[..., 0]], 1)[:, ac.f2].unsqueeze(-1)).squeeze(-1)
    a = torch.cat([a[..., 0], a[..., 1]], 1)[:, ac.f2]
    e = (lin - a).norm(dim=1) / a.norm(dim=1)
    r["linearization_error_pct_median"], r["linearization_error_pct_p95"] = 100 * float(e.median()), 100 * float(e.quantile(0.95))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [facts(p) for p in a.data]

    def merge(xs):
        return {k: merge([x[k] for x in xs]) for k in xs[0]} if isinstance(xs[0], dict) else float(np.mean(xs))
    by = defaultdict(list)
    for r in rows:
        by[r["case"]].append({k: v for k, v in r.items() if k not in ("case", "seed")})
    with open(a.out, "w") as f:
        json.dump({"runs": rows, "mean": {c: merge(v) for c, v in by.items()}}, f, indent=1)


if __name__ == "__main__":
    main()
