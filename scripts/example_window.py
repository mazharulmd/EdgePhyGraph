"""
Fig. 2: one unseen-target window of the 39-bus grid, picked by a fixed rule.

    python scripts/example_window.py --data data/ieee39_s43.pkl --weights experiments/v2 --out experiments/v2/example_window.json

Rule: among all attacked windows of the unseen-target split, sort by the F1 of the bus labels of that window (then
by position) and take the middle one. Dataset 43 is the first one that was generated after the design was fixed.
"""
import argparse
import json

import numpy as np

from stress_v2 import Workspace, load_models


def bus_f1(y, yhat):
    tp, wrong = np.sum((y == 1) & (yhat == 1)), np.sum(y != yhat)
    return float(100 * 2 * tp / max(2 * tp + wrong, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", nargs="+", default=["experiments/v2"])
    ap.add_argument("--split", default="zeroday")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ws = Workspace(a.data)
    net, t_graph, t_node, _ = load_models(ws, a.weights, ["AMI"])["AMI"]
    p, windows = ws.epg.predict_windows(net, ws.tensors[a.split]), ws.splits[a.split]
    attacked = [i for i, w in enumerate(windows) if w["y_graph"]]
    f1 = {i: bus_f1(np.asarray(windows[i]["y_node"]).astype(int), (p["node_prob"][i] > t_node).astype(int)) for i in attacked}
    order = sorted(attacked, key=lambda i: (f1[i], i))
    i = order[(len(order) - 1) // 2]
    w, base = windows[i], 100.0                                                 # p.u. on 100 MVA
    grid = ws.sim.net
    xy = [json.loads(g)["coordinates"] for g in grid.bus["geo"]]
    out = {"case": ws.case, "seed": ws.seed, "split": a.split, "window": i, "rank": order.index(i) + 1, "attacked_windows": len(order),
           "scenario": w["scenario"], "tripped_line": w["tripped_line"] if w["tripped_line"] is None else int(w["tripped_line"]),
           "f1": f1[i], "alarm_probability": float(p["graph_prob"][i]), "t_graph": float(t_graph), "t_node": float(t_node),
           "node_probability": p["node_prob"][i].tolist(), "y_node": np.asarray(w["y_node"]).astype(int).tolist(),
           "target_buses": [int(b) for b in w["target_buses"]], "forged_state_buses": np.where(np.asarray(w["y_support"]) > 0)[0].tolist(),
           "true_dP": np.asarray(w["forged_pq"])[:, 0].tolist(), "estimated_dP": p["forged_pq"][i][:, 0].tolist(),
           "true_dtheta": np.asarray(w["state_bias"])[:, 1].tolist(), "estimated_dtheta": p["state_bias"][i][:, 1].tolist(),
           "xy": xy, "branches": [[int(f), int(t)] for f, t in zip(grid.line.from_bus, grid.line.to_bus)]
           + [[int(f), int(t)] for f, t in zip(grid.trafo.hv_bus, grid.trafo.lv_bus)], "base_mva": base}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print({k: out[k] for k in ("window", "rank", "attacked_windows", "scenario", "f1", "alarm_probability", "t_graph", "target_buses")})
    q = np.percentile(list(f1.values()), [10, 25, 50, 75, 90])
    print("window F1 percentiles 10/25/50/75/90:", q.round(1))


if __name__ == "__main__":
    main()
