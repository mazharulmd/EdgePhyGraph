"""
Train and evaluate detectors on a hardened (v2) dataset, one JSON record per run.

    python scripts/make_dataset.py --case ieee39 --seed 42 --out data/ieee39_s42.pkl
    python scripts/train_eval.py --data data/ieee39_s42.pkl --models AMI PH-STGNN --out experiments/v2

Thresholds and the checkpoint are chosen on the validation split only. "test" has unseen
operating points; "zeroday" additionally has target buses and N-1 lines never used in training.
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

from cell_loader import load_cells

EVAL_SPLITS = ("test", "zeroday")
LEARNED = {
    "AMI": {},
    "AMI w/o physics layer": {"physics_layer": False},
    "AMI w/o inversion": {"physics_layer": False, "readout": "fused"},
    "AMI static topology": {"live_topology": False},
    "AMI w/o zero-injection reduction": {"project": False},
    "AMI w/o sparse prior": {"sparse_prior": False},
    "AMI energy readout": {"readout": "energy"},
    "AMI footprint readout": {"readout": "footprint"},
    "AMI phy-only": {"modality": "phy_only"},
    "PH-STGNN": None,
    "ChebNet": None,
    "ARMA-GNN": None,
    "TCN-GCN": None,
    "Transformer": None,
    "CNN-BiLSTM": None,
}
# Width and learning rate per model. Baselines: best of (64, 1.5e-3), (64, 5e-4), (64, 3e-3), (128, 1.5e-3) by
# AUC-PR + Loc-F1 on the validation split of ieee39 seed 42 (experiments/v2/tuning.json). AMI was not tuned.
DEFAULT_HP = (64, 1.5e-3)
TUNED = {"CNN-BiLSTM": (64, 0.003), "Transformer": (64, 0.003), "ChebNet": (128, 0.0015),
         "ARMA-GNN": (128, 0.0015), "TCN-GCN": (64, 0.003), "PH-STGNN": (128, 0.0015)}
ANALYTIC = ("WLS-LNR", "1-NN", "Change rule", "Delay rule")


class Workspace:
    """Dataset, simulator and topology bank shared by all models of one run."""

    def __init__(self, path, cells_dir=None):
        self.epg = load_cells(cells_dir)
        with open(path, "rb") as f:
            blob = pickle.load(f)
        self.case, self.seed, self.cfg = blob["case"], blob["seed"], blob["cfg"]
        self.sim = self.epg.CyberPhysicalGridSimulator(self.case, self.cfg["snr_db"], self.seed, benchmark="v2")
        self.splits = {k: [w for w in blob["windows"] if w["split"] == k] for k in ("train", "val", "test", "zeroday")}
        self.stats = self.epg.fit_and_apply_scaler(self.splits)
        lines = {w["topo_line"] for ws in self.splits.values() for w in ws}
        self.bank = self.epg.build_topology_bank(self.sim, lines)
        self.tensors = {k: self.epg.stack_windows(v, self.bank["index"]) for k, v in self.splits.items()}

    def build(self, name, hidden=64, heads=4, layers=2, dropout=0.10):
        e, sim = self.epg, self.sim
        if name.startswith("AMI"):
            kw = {k: v for k, v in LEARNED[name].items() if k != "loss_kw"}
            return e.AttackManifoldInversionNet(sim, self.bank, self.stats, hidden, heads, layers, dropout, **kw)
        if name == "PH-STGNN":
            return e.PH_STGNN(sim.n_buses, sim.n_cyber_nodes, sim.phy_adj, sim.phy_edge_mat, sim.cyber_adj,
                              sim.bus_to_gw, hidden, heads, layers, dropout, 8)
        if name == "ChebNet":
            return e.BaselineChebNetFDIA(sim.n_buses, sim.phy_adj, hidden)
        if name == "ARMA-GNN":
            return e.BaselineARMAGNN(sim.n_buses, sim.phy_adj, hidden)
        if name == "TCN-GCN":
            return e.BaselineTCNGCN(sim.n_buses, sim.phy_adj, sim.phy_edge_mat, hidden)
        if name == "Transformer":
            return e.BaselineCrossAttnTransformer(sim.n_buses, sim.n_cyber_nodes, hidden, heads)
        if name == "CNN-BiLSTM":
            return e.BaselineCNNBiLSTM(sim.n_buses, sim.n_cyber_nodes, hidden)
        raise ValueError(f"unknown model {name!r}")


def best_threshold(y, p):
    """F1-optimal cut on validation scores (exact, over all distinct scores)."""
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    f1 = 2 * tp / (np.arange(1, len(y) + 1) + max(y.sum(), 1))
    i = int(np.argmax(f1))
    hi = p[order[i]]
    lo = p[order[i + 1]] if i + 1 < len(p) else hi - 1e-6
    return float(0.5 * (hi + lo))


def _prf(y, yhat):
    tp, fp, fn = int((y & yhat).sum()), int((~y & yhat).sum()), int((y & ~yhat).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def score_split(ws, split, graph_p, node_p, t_graph, t_node, extra=None):
    """Detection, cut-set localization and (if a bias is predicted) state-recovery metrics."""
    from sklearn.metrics import average_precision_score
    d = ws.tensors[split]
    y, yn = d["y_graph"].numpy() > 0.5, d["y_node"].numpy() > 0.5
    det, node = graph_p > t_graph, node_p > t_node
    f1, prec, rec = _prf(y, det)
    r = {
        "det_f1": 100 * f1, "det_precision": 100 * prec, "det_recall": 100 * rec,
        "det_auc_pr": 100 * average_precision_score(y, graph_p),
        "far": 100 * float((det & ~y).sum() / max((~y).sum(), 1)),
        "loc_f1": 100 * _prf(yn, node)[0],
        "n_windows": int(len(y)), "n_episodes": len({w["episode_id"] for w in ws.splits[split]}),
    }
    if extra is not None and "state_bias" in extra:
        clean, c_true = d["clean_last"].numpy(), d["state_bias"].numpy()
        rx, c_hat = extra["rx_state"], extra["state_bias"]
        sup = d["y_support"].numpy() > 0.5
        rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
        d_th = np.rad2deg(1.0)
        r["theta_rmse_deg_received"] = d_th * rms((rx[..., 1] - clean[..., 1])[sup])
        r["theta_rmse_deg_recovered"] = d_th * rms((rx[..., 1] - c_hat[..., 1] - clean[..., 1])[sup])
        r["pq_rmse_pu_received"] = rms((rx[..., 2:4] - clean[..., 2:4])[yn])
        r["pq_rmse_pu_recovered"] = rms((rx[..., 2:4] - extra["forged_pq"] - clean[..., 2:4])[yn])
        r["bias_theta_rmse_deg_benign"] = d_th * rms(c_hat[~y][..., 1])
        # Physics residual: how far the claimed correction moves injections the operator knows.
        z = ws.bank["protected"]
        r["physics_residual_pu"] = rms(extra["forged_pq"][y][:, z])
        r["bias_theta_rmse_deg_attacked"] = d_th * rms((c_hat[..., 1] - c_true[..., 1])[sup])
    # Per-episode hits, for episode-clustered significance tests.
    ep = np.array([w["episode_id"] for w in ws.splits[split]])
    r["episode_correct"] = {e: float((det == y)[ep == e].mean()) for e in sorted(set(ep))}
    r["episode_loc_counts"] = {e: [int((yn & node)[ep == e].sum()), int((yn ^ node)[ep == e].sum())] for e in sorted(set(ep))}
    return r


def run_learned(ws, name, epochs, seed, hidden=64, lr=1.5e-3):
    import torch
    ws.epg.seed_everything(seed)
    model = ws.build(name, hidden=hidden)
    t0 = time.time()
    hist = ws.epg.train_ami(model, ws.tensors["train"], ws.tensors["val"], epochs=epochs, seed=seed, lr=lr,
                            loss_kw=(LEARNED[name] or {}).get("loss_kw"))
    v = ws.epg.predict_windows(model, ws.tensors["val"])
    tg = best_threshold(ws.tensors["val"]["y_graph"].numpy(), v["graph_prob"])
    tn = best_threshold(ws.tensors["val"]["y_node"].numpy().ravel(), v["node_prob"].ravel())
    rec = {"train_s": time.time() - t0, "epochs": epochs, "lr": lr, "t_graph": tg, "t_node": tn,
           "params": sum(p.numel() for p in model.parameters()), "torch": torch.__version__,
           "loss_history": [h["loss"] for h in hist["history"]]}
    for s in ("val",) + EVAL_SPLITS:
        p = ws.epg.predict_windows(model, ws.tensors[s])
        rec[s] = score_split(ws, s, p["graph_prob"], p["node_prob"], tg, tn, p)
    return rec, model


def _wls_scores(ws, split):
    g, n = [], []
    for w in ws.splits[split]:
        l = w["x_phy"][:, -1].astype(np.float64)
        o = ws.sim.wls_lnr(l[:, 0], l[:, 1], l[:, 2], l[:, 3], Ybus=ws.bank["Y"][ws.bank["index"][w["topo_line"]]])
        g.append(o["J"] / o["tau"])
        n.append(o["bus_score"])
    return np.array(g), np.array(n)


def _nn_scores(ws, split):
    """No learning: copy the labels of the nearest training window."""
    f = lambda t: np.concatenate([t["x_phy"].mean(2).flatten(1).numpy(), t["x_cyber"].mean(2).flatten(1).numpy()], 1)
    tr, q = f(ws.tensors["train"]), f(ws.tensors[split])
    d2 = (q ** 2).sum(1)[:, None] + (tr ** 2).sum(1)[None] - 2 * q @ tr.T
    i = d2.argmin(1)
    return ws.tensors["train"]["y_graph"].numpy()[i], ws.tensors["train"]["y_node"].numpy()[i]


def _change_scores(ws, split):
    """No learning: largest shift of the mean of V, theta, P or Q inside the window, in units of its benign spread."""
    def shift(x):
        best = np.zeros((len(x), x.shape[1]))
        for k in range(3, x.shape[2] - 2):
            d = (x[:, :, k:, :4].mean(2) - x[:, :, :k, :4].mean(2)) * np.sqrt(k * (x.shape[2] - k) / x.shape[2])
            best = np.maximum(best, np.abs(d / scale).max(-1))
        return best
    tr = ws.tensors["train"]
    x = tr["x_phy"].numpy()[tr["y_graph"].numpy() < 0.5].astype(np.float64)
    scale = np.median(np.abs(x[:, :, -3:, :4].mean(2) - x[:, :, :3, :4].mean(2)), 0) / 0.6745 + 1e-9
    n = shift(ws.tensors[split]["x_phy"].numpy().astype(np.float64))
    return n.max(1), n


def _delay_scores(ws, split):
    """No learning: round-trip excess of the slowest gateway over the last frames; a gateway flags all its buses."""
    r = ws.tensors[split]["x_cyber"][:, :ws.sim.n_gateways, -5:, 7].mean(2).numpy()
    return r.max(1), r[:, np.asarray(ws.sim.bus_to_gw, int)]


def run_analytic(ws, name):
    if name == "WLS-LNR":
        # chi-square at alpha = 0.05 and the textbook |r_N| > 3 rule: nothing is tuned.
        fn, tg, tn = _wls_scores, 1.0, 3.0
    elif name == "1-NN":
        fn, tg, tn = _nn_scores, 0.5, 0.5
    else:                                                    # rules get the same validation tuning as the networks
        fn = _change_scores if name == "Change rule" else _delay_scores
        g, n = fn(ws, "val")
        tg = best_threshold(ws.tensors["val"]["y_graph"].numpy(), g)
        tn = best_threshold(ws.tensors["val"]["y_node"].numpy().ravel(), n.ravel())
    rec = {"params": 0, "t_graph": tg, "t_node": tn}
    for s in EVAL_SPLITS:
        rec[s] = score_split(ws, s, *fn(ws, s), tg, tn)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", default=list(ANALYTIC) + list(LEARNED))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--hidden", type=int, default=None, help="default: tuned value of the model")
    ap.add_argument("--lr", type=float, default=None, help="default: tuned value of the model")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True, help="output directory (never results/full_paper)")
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--dev", action="store_true", help="print validation metrics only (for design decisions)")
    a = ap.parse_args()
    if "full_paper" in os.path.abspath(a.out) or "quick_verify" in os.path.abspath(a.out):
        ap.error("refusing to write into the preserved legacy results")
    import torch
    torch.set_num_threads(a.threads)
    ws = Workspace(a.data)
    os.makedirs(a.out, exist_ok=True)
    for name in a.models:
        hidden, lr = TUNED.get(name, DEFAULT_HP)
        hidden, lr = a.hidden or hidden, a.lr or lr
        if name in ANALYTIC:
            rec, model = run_analytic(ws, name), None
        else:
            rec, model = run_learned(ws, name, a.epochs, ws.seed, hidden, lr)
        rec.update(model=name, case=ws.case, seed=ws.seed, hidden=hidden)
        slug = f"{ws.case}_s{ws.seed}_{name.replace(' ', '_').replace('/', '')}"
        with open(os.path.join(a.out, slug + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
        if a.save_weights and model is not None:
            torch.save(model.state_dict(), os.path.join(a.out, slug + ".pt"))
        print(f"{slug:44s} {rec.get('train_s', 0):5.0f}s " + " | ".join(
            f"{s}: Det {rec[s]['det_f1']:.1f} AP {rec[s]['det_auc_pr']:.1f} FAR {rec[s]['far']:.1f} Loc {rec[s]['loc_f1']:.1f}"
            + (f" th {rec[s]['theta_rmse_deg_received']:.2f}->{rec[s]['theta_rmse_deg_recovered']:.2f}"
               f" pq {rec[s]['pq_rmse_pu_received']:.2f}->{rec[s]['pq_rmse_pu_recovered']:.2f}" if "theta_rmse_deg_received" in rec[s] else "")
            for s in (("val",) if a.dev else EVAL_SPLITS)), flush=True)


if __name__ == "__main__":
    main()
