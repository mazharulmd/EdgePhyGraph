"""
Stress tests and operating metrics of trained detectors on benchmark v2, without retraining.

    python scripts/stress_v2.py --data data/ieee39_s42.pkl --weights experiments/v2 experiments/v2/baselines --out experiments/v2/stress
    python scripts/stress_v2.py --summarize experiments/v2/stress

Part 1 (stored test and held-out episodes): recovery against two "hold" controls, windows with the attack
onset inside against windows that are attacked from the first frame, results per attack type, episode-level
false alarms and detection delay.
Part 2 (new or altered test episodes): measurement noise, load diversity, attack size, no interception delay,
line-parameter error, stale topology, lost gateways. Thresholds stay as chosen on the nominal validation split.
"""
import argparse
import copy
import glob
import json
import os
from collections import defaultdict

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from train_eval import Workspace, _prf, _wls_scores  # noqa: E402

MODELS = ("AMI", "AMI w/o inversion", "PH-STGNN", "ARMA-GNN")
ATTACKS = ("sparse_ac", "line_overload", "load_redistribution", "slow_ramp", "partial_knowledge", "timing_mimicry")


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else None


def load_models(ws, weights, names):
    import torch
    out = {}
    for m in names:
        slugs = [os.path.join(d, f"{ws.case}_s{ws.seed}_{m.replace(' ', '_').replace('/', '')}") for d in weights]
        slugs = [s for s in slugs if os.path.exists(s + ".pt")]
        if not slugs:
            continue
        slug = slugs[-1]                                              # tuned baselines come last
        with open(slug + ".json") as f:
            rec = json.load(f)
        net = ws.build(m, hidden=rec.get("hidden", 64))
        net.load_state_dict(torch.load(slug + ".pt", map_location="cpu", weights_only=True))
        out[m] = (net, rec["t_graph"], rec["t_node"], rec)
    return out


def onset_inside(w):
    """True if the attacked window starts before the attack does (its first frames are still genuine)."""
    b = np.where(w["y_support"] > 0)[0]
    k = b[np.argmax(np.abs(w["state_bias"][b, 1]))]
    return bool(abs(w["x_phy"][k, :3, 1].mean() - w["clean_last"][k, 1]) < 0.5 * abs(w["state_bias"][k, 1]))


def scores(ws, t, p, tg, tn):
    y, yn = t["y_graph"].numpy() > 0.5, t["y_node"].numpy() > 0.5
    det, node = p["graph_prob"] > tg, p["node_prob"] > tn
    r = {"det_f1": 100 * _prf(y, det)[0], "loc_f1": 100 * _prf(yn, node)[0], "n": int(len(y))}
    r["recall"] = 100 * float(det[y].mean()) if y.any() else None
    r["far"] = 100 * float(det[~y].mean()) if (~y).any() else None
    if "forged_pq" in p and yn.any():
        clean, rx = t["clean_last"].numpy(), p["rx_state"]
        r["pq_received"] = rms((rx[..., 2:4] - clean[..., 2:4])[yn])
        r["pq_recovered"] = rms((rx[..., 2:4] - p["forged_pq"] - clean[..., 2:4])[yn])
    return r


def recovery(ws, split, p):
    """State and injection error of four estimates, on windows with and without the onset inside."""
    W = ws.splits[split]
    eps = defaultdict(list)
    for i, w in enumerate(W):
        eps[w["episode_id"]].append(i)
    prev = {}                                                         # last unattacked window of the same episode
    for ids in eps.values():
        last = None
        for i in ids:
            if W[i]["y_graph"]:
                prev[i] = last
            else:
                last = i
    tail = lambda i, s: W[i]["x_phy"][:, s, :4].mean(1)
    out = {}
    inside = {i: onset_inside(W[i]) for i in prev}
    for name, keep in (("all", (True, False)), ("onset", (True,)), ("ongoing", (False,))):
        every = [i for i in prev if inside[i] in keep]
        idx = [i for i in every if prev[i] is not None]              # all four estimates on the same windows
        acc = defaultdict(list)
        for i in idx:
            c, sup, aff = W[i]["clean_last"], W[i]["y_support"] > 0, W[i]["y_node"] > 0
            est = {"received": tail(i, slice(-3, None)), "window start": tail(i, slice(0, 3)),
                   "last clean window": tail(prev[i], slice(-3, None))}
            if p is not None:
                e = p["rx_state"][i].copy()
                e[:, 0:2] -= p["state_bias"][i]
                e[:, 2:4] -= p["forged_pq"][i]
                est["AMI"] = e
            for k, e in est.items():
                acc[k, "theta_deg"].append(np.rad2deg(e[sup, 1] - c[sup, 1]))
                acc[k, "pq_pu"].append((e[aff, 2:4] - c[aff, 2:4]).ravel())
        true = np.concatenate([W[i]["clean_last"][W[i]["y_node"] > 0, 2:4].ravel() for i in idx])
        out[name] = {"n_attacked": len(every), "n": len(idx), "pq_true_rms": rms(true)}
        for (k, m), v in acc.items():
            out[name].setdefault(k, {})[m] = rms(np.concatenate(v))
    return out


def operating(ws, split, det):
    """Episode-level alarms, with and without 'k windows in a row'."""
    W, eps = ws.splits[split], defaultdict(list)
    for i, w in enumerate(W):
        eps[w["episode_id"]].append(i)
    r = {}
    for k in (1, 2, 3):
        run = lambda ids: next((j for j in range(len(ids)) if j + 1 >= k and det[ids[j + 1 - k: j + 1]].all()), None)
        ben, first, hit = [], [], []
        for ids in eps.values():
            clean = [i for i in ids if not W[i]["y_graph"]]
            atk = [i for i in ids if W[i]["y_graph"]]
            if not atk:
                ben.append(run(clean) is not None)
            else:
                j = run(atk)
                hit.append(j is not None)
                first.append(j if j is not None else 99)
        first = np.array(first)
        r[f"k{k}"] = {"benign_episodes": len(ben), "benign_with_alarm": 100 * float(np.mean(ben)),
                      "attack_episodes": len(hit), "attacks_caught": 100 * float(np.mean(hit)),
                      "caught_by_window": [100 * float((first <= j).mean()) for j in range(5)]}
    return r


def altered(ws, split, kind, level, rng):
    """Copies of stored windows as seen with wrong line parameters, a stale topology or lost gateways."""
    import torch
    t = {k: v.clone() for k, v in ws.tensors[split].items()}
    W, st = ws.splits[split], ws.stats
    bank = ws.bank
    if kind in ("line_error", "stale_topology"):
        Y = ws.bank["Y"].copy()
        if kind == "line_error":
            iu = np.triu_indices(Y.shape[1], 1)
            f = np.ones(Y.shape[1:])
            f[iu] = 1.0 + level * rng.standard_normal(len(iu[0]))
            f = np.triu(f, 1) + np.triu(f, 1).T
            for m in range(len(Y)):
                off = Y[m] - np.diag(np.diag(Y[m]))
                shunt = np.diag(Y[m]) + off.sum(1)
                off = off * f
                Y[m] = off + np.diag(shunt - off.sum(1))
        else:
            t["topo_idx"][:] = 0
        bank = {**ws.bank, "Y": Y}
        x = np.stack([w["x_phy"] for w in W]).astype(np.float64)
        inj = lambda y: ((x[..., 0] * np.exp(1j * x[..., 1])) *
                         np.conj(np.einsum("bij,bjt->bit", y, x[..., 0] * np.exp(1j * x[..., 1])))).real
        topo = ws.tensors[split]["topo_idx"].numpy()
        base, live = np.repeat(ws.bank["Y"][:1], len(W), 0), ws.bank["Y"][topo]
        # Which topology the balance residual of each frame was computed with (the base case before a trip).
        d = [np.abs(x[..., 2] - inj(y) - x[..., 5]).max(1) for y in (base, live)]
        use_live = (d[1] <= d[0])[:, None, :]
        new = np.where(use_live, inj(bank["Y"][np.zeros_like(topo) if kind == "stale_topology" else topo]),
                       inj(np.repeat(Y[:1], len(W), 0)))
        z = (x[..., 2] - new - st["phy_mean"][None, ..., 5]) / st["phy_std"][None, ..., 5]
        t["x_phy"][..., 5] = torch.tensor(z, dtype=torch.float32)
    elif kind == "lost_gateways":                                     # no data: training mean of every channel
        for i in range(len(W)):
            for g in rng.choice(ws.sim.n_gateways, int(level), replace=False):
                t["x_phy"][i, np.asarray(ws.sim.gw_to_buses[g])] = 0.0
                t["x_cyber"][i, int(g)] = 0.0
    return t, bank


def with_bank(ws, net, bank):
    """The same trained network with another admittance matrix in its physics layer."""
    if bank is ws.bank or not hasattr(net, "ac"):
        return net
    net = copy.deepcopy(net)
    ac = type(net.ac)(bank)
    for b in ("g", "b", "g_full", "b_full"):
        getattr(net.ac, b).copy_(getattr(ac, b))
    return net


def simulate_set(ws, attacks_only, reps=5, **kw):
    cfg, e = ws.cfg, ws.epg
    keep = ATTACKS if attacks_only else None
    jobs = [j for j in e.episode_plan_v2(cfg, ws.seed) if j["split"] == "test"]
    first = min(j["rep"] for j in jobs)
    jobs = [j for j in jobs if j["rep"] < first + reps and (keep is None or j["scenario"] in keep)]
    W = [w for j in jobs for w in e.run_episode_job_v2(ws.sim, j, cfg, **kw)]
    lines = {w["topo_line"] for w in W} - set(ws.bank["index"])
    assert not lines, f"outage without a topology entry: {lines}"
    e.apply_scaler(W, ws.stats)
    return e.stack_windows(W, ws.bank["index"])


CONDITIONS = [("noise_db", v, False, {"snr_override": v}) for v in (30.0, 25.0)] + \
             [("load_diversity", v, False, {"load_diversity": v}) for v in (0.12, 0.16)] + \
             [("attack_size", v, True, {"attack_size": v}) for v in (0.05, 0.10, 0.25, 0.50)] + \
             [("no_delay", 0.0, True, {"mitm_delay_scale": 0.0}), ("nominal", 0.0, False, {})]
ALTERATIONS = [("line_error", 0.02), ("line_error", 0.05), ("line_error", 0.10), ("stale_topology", 0.0),
               ("lost_gateways", 1), ("lost_gateways", 2)]


def run(a):
    import torch
    torch.set_num_threads(1)
    ws = Workspace(a.data)
    models = load_models(ws, a.weights, a.models)
    rec = {"case": ws.case, "seed": ws.seed, "models": list(models), "stored": {}, "simulated": {}, "altered": {}}
    for split in ("test", "zeroday"):
        s = rec["stored"][split] = {}
        for m, (net, tg, tn, old) in models.items():
            p = ws.epg.predict_windows(net, ws.tensors[split])
            r = scores(ws, ws.tensors[split], p, tg, tn)
            assert abs(r["loc_f1"] - old[split]["loc_f1"]) < 0.05, "weights do not reproduce the recorded run"
            r["operating"] = operating(ws, split, p["graph_prob"] > tg)
            kinds = np.array([onset_inside(w) if w["y_graph"] else False for w in ws.splits[split]])
            sc = np.array([w["scenario"] for w in ws.splits[split]])
            y = ws.tensors[split]["y_graph"].numpy() > 0.5
            sub = {"onset": y & kinds, "ongoing": y & ~kinds, **{k: sc == k for k in ATTACKS}}
            r["by"] = {}
            for k, sel in sub.items():
                q = {n: v[sel] for n, v in p.items()}
                r["by"][k] = scores(ws, {n: v[torch.tensor(sel)] for n, v in ws.tensors[split].items()}, q, tg, tn)
            if m == "AMI":
                r["recovery"] = recovery(ws, split, p)
            s[m] = r
        # Residual test: on an attack whose author knows the grid it should alarm about as often as without one.
        alarm = _wls_scores(ws, split)[0] > 1.0
        s["WLS-LNR"] = {"far": 100 * float(alarm[~y].mean()),
                        "recall": {k: 100 * float(alarm[sc == k].mean()) for k in ATTACKS},
                        "recall_full_knowledge": 100 * float(alarm[np.isin(sc, [k for k in ATTACKS if k != "partial_knowledge"])].mean())}
    rng_seed = [ws.seed, ws.sim.n_buses]
    for kind, level in ALTERATIONS:
        t, bank = altered(ws, "test", kind, level, np.random.default_rng(rng_seed))
        rec["altered"][f"{kind}={level:g}"] = {
            m: scores(ws, t, ws.epg.predict_windows(with_bank(ws, net, bank), t), tg, tn) for m, (net, tg, tn, _) in models.items()}
    if ws.bank["index"]:                                              # stale topology matters only where a line is out
        sel = ws.tensors["test"]["topo_idx"] > 0
        t, _ = altered(ws, "test", "stale_topology", 0.0, np.random.default_rng(rng_seed))
        for tag, src in (("outage windows, live", ws.tensors["test"]), ("outage windows, stale", t)):
            tt = {k: v[sel] for k, v in src.items()}
            rec["altered"][tag] = {m: scores(ws, tt, ws.epg.predict_windows(net, tt), tg, tn)
                                   for m, (net, tg, tn, _) in models.items()}
    for kind, level, atk, kw in ([] if a.no_simulation else CONDITIONS):
        t = simulate_set(ws, atk, a.reps, **kw)
        rec["simulated"][f"{kind}={level:g}"] = {
            m: scores(ws, t, ws.epg.predict_windows(net, t), tg, tn) for m, (net, tg, tn, _) in models.items()}
        print(ws.case, ws.seed, kind, level, {m: (round(v["det_f1"], 1), round(v["loc_f1"], 1))
                                              for m, v in rec["simulated"][f"{kind}={level:g}"].items()}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{ws.case}_s{ws.seed}.json"), "w") as f:
        json.dump(rec, f, indent=1)


def summarize(folder):
    """Mean and sample std over dataset seeds of every leaf."""
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(folder, "ieee*_s*.json"))):
        with open(p) as f:
            r = json.load(f)
        runs[r["case"]].append(r)

    def merge(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None
        if isinstance(xs[0], dict):
            return {k: merge([x.get(k) for x in xs]) for k in xs[0]}
        if isinstance(xs[0], list):
            return [merge(list(v)) for v in zip(*xs)]
        return [float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else None]
    out = {}
    for case, rs in runs.items():
        out[case] = {"seeds": [r["seed"] for r in rs], **{k: merge([r[k] for r in rs]) for k in ("stored", "simulated", "altered")}}
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    md = []
    for case, o in out.items():
        for part in ("altered", "simulated"):
            conds = o[part]
            if not conds:
                continue
            ms = list(next(iter(conds.values())))
            md += [f"### {case}, {part} test episodes ({len(o['seeds'])} dataset seeds, mean ± sample std)", "",
                   "| Condition | " + " | ".join(f"{m}: Det-F1 / FAR / Loc-F1" for m in ms) + " |", "|---|" + "---|" * len(ms)]
            fmt = lambda v: "–" if v is None else f"{v[0]:.1f}" + ("" if v[1] is None else f" ± {v[1]:.1f}")
            for c, v in conds.items():
                md.append(f"| {c} | " + " | ".join(" / ".join(fmt(v[m][k]) for k in ("det_f1", "far", "loc_f1")) for m in ms) + " |")
            md.append("")
    with open(os.path.join(folder, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--weights", nargs="+", default=["experiments/v2", "experiments/v2/baselines"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="experiments/v2/stress")
    ap.add_argument("--no-simulation", action="store_true")
    ap.add_argument("--summarize", metavar="DIR")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
    elif a.data:
        run(a)
    else:
        ap.error("give --data or --summarize")


if __name__ == "__main__":
    main()
