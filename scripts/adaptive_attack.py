"""
Attacks during benign events, and an attacker who can query the detector.

    python scripts/adaptive_attack.py --data data/ieee39_s42.pkl --weights experiments/v2 experiments/v2/baselines --out experiments/v2/adaptive
    python scripts/adaptive_attack.py --summarize experiments/v2/adaptive

The attacker knows the grid, the true state and the detector, and leaves no trace in the traffic. For one
benign window per test episode it draws K random attacks of the same size, computes the alarm scores that each
would cause while it slides into the window, and carries out the one with the lowest peak score. An attack is
caught if the alarm goes off in any of its windows. K = 1 is an attacker who does not look at the detector.
The benign windows come from quiet episodes and from episodes with a load ramp, a line or generator outage or
network congestion. The training data hold such events and attacks, but never both at once.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from stress_v2 import MODELS, Workspace, load_models  # noqa: E402

ONSETS = (10, 5, 0)                       # first forged frame in three consecutive windows of 15 frames
DT = 1.0 / 30.0


def balance(ws, x, Y):
    """Channel 5 of the telemetry: received P minus P computed from the received state."""
    return np.stack([x[:, k, 2] - ws.sim.ac_injections(x[:, k, 0].astype(float), x[:, k, 1].astype(float), Ybus=Y)[0]
                     for k in range(x.shape[1])], 1)


def forge_window(ws, w, atk, onset, Y):
    """Received window if the forgery `atk` (bias of V, theta, P, Q per bus) is added from frame `onset` on."""
    x = w["x_phy"].astype(np.float64).copy()
    x[:, onset:, :4] += atk[:, None, :]
    if onset:                             # the frequency proxy sees the jump of the angle once
        x[:, onset, 4] = np.clip(x[:, onset, 4] + atk[:, 1] / (2 * np.pi * DT), 55.0, 65.0)
    x[:, :, 5] = balance(ws, x, Y)
    return {**w, "x_phy": x.astype(np.float32)}


def draw_attack(ws, w, Y, size, rng):
    """One random attack on the true state of the window: target buses, direction, consistent injections."""
    sim, (vm, va) = ws.sim, w["clean_last"][:, :2].astype(np.float64).T
    held = len(sim.heldout_target_pool) / (len(sim.heldout_target_pool) + len(sim.train_target_pool))
    spec = sim.sample_attack_spec(rng, "sparse_ac", heldout=bool(rng.random() < held))
    spec["rho"] = size
    a = sim.compute_ac_stealth_fdia_v2(vm, va, spec, "sparse_ac", 1.0, Ybus=Y)
    return np.stack([a["a_vm"], a["a_va"], a["a_p"], a["a_q"]], -1)


def base_windows(ws):
    """Last window of every benign test episode whose topology is constant over the window."""
    last = {}
    for w in ws.splits["test"]:
        if w["scenario"] == w["base_scenario"]:
            last[w["episode_id"]] = w
    out = []
    for w in last.values():
        Y = ws.bank["Y"][ws.bank["index"][w["topo_line"]]]
        if not w["y_graph"] and np.abs(balance(ws, w["x_phy"], Y) - w["x_phy"][:, :, 5]).max() < 1e-3:
            out.append((w, Y))
    return out


def run(a):
    import torch
    torch.set_num_threads(1)
    ws = Workspace(a.data)
    models = load_models(ws, a.weights, MODELS)
    base, rng = base_windows(ws), np.random.default_rng([ws.seed, ws.sim.n_buses, 7])
    events = np.array([w["scenario"] for w, _ in base])
    groups = {"all": np.ones(len(base), bool), **{str(e): events == e for e in sorted(set(events))}}
    rec = {"case": ws.case, "seed": ws.seed, "draws": a.draws, "windows": {g: int(v.sum()) for g, v in groups.items()},
           "false_alarms": {}, "caught": {}}
    clean = ws.epg.stack_windows([w for w, _ in base], ws.bank["index"])
    for m, (net, t_graph, *_) in models.items():
        alarm = ws.epg.predict_windows(net, clean)["graph_prob"] > t_graph
        rec["false_alarms"][m] = {g: 100 * float(alarm[v].mean()) for g, v in groups.items()}
    for size in a.sizes:
        peak = {m: np.zeros((len(base), a.draws)) for m in models}
        for i, (w, Y) in enumerate(base):
            W = [forge_window(ws, w, atk, k, Y) for atk in (draw_attack(ws, w, Y, size, rng) for _ in range(a.draws)) for k in ONSETS]
            ws.epg.apply_scaler(W, ws.stats)
            t = ws.epg.stack_windows(W, ws.bank["index"])
            for m, (net, *_) in models.items():
                peak[m][i] = ws.epg.predict_windows(net, t)["graph_prob"].reshape(a.draws, len(ONSETS)).max(1)
        for m, (_, t_graph, *_) in models.items():
            r = rec["caught"].setdefault(m, {}).setdefault(f"{size:g}", {})
            for k in (1, 10, 100):
                if k <= a.draws:          # every draw is used once, so K = 10 averages over ten attackers per window
                    hit = peak[m][:, : a.draws // k * k].reshape(len(base), -1, k).min(2) > t_graph
                    r[f"K{k}"] = {g: 100 * float(hit[v].mean()) for g, v in groups.items()}
        print(ws.case, ws.seed, size, {m: {k: {g: round(x) for g, x in v.items()} for k, v in rec["caught"][m][f"{size:g}"].items()}
                                       for m in ("AMI", "PH-STGNN") if m in models}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{ws.case}_s{ws.seed}.json"), "w") as f:
        json.dump(rec, f, indent=1)


def summarize(folder):
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(folder, "ieee*_s*.json"))):
        with open(p) as f:
            r = json.load(f)
        runs[r["case"]].append(r)

    def merge(xs):
        if isinstance(xs[0], dict):
            return {k: merge([x[k] for x in xs]) for k in xs[0]}
        return [float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0]
    out = {c: {"seeds": [r["seed"] for r in rs], **{k: merge([r[k] for r in rs]) for k in ("windows", "false_alarms", "caught")}}
           for c, rs in runs.items()}
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    lines = ["Attacks caught (%, mean ± sample std over dataset seeds) if they slide into windows of benign episodes.",
             "K: the attacker picks the least visible of K random attacks of the same size. K = 1 does not use the detector.", ""]
    for c, d in sorted(out.items(), reverse=True):
        groups = list(d["windows"])
        lines += [f"### {c} ({len(d['seeds'])} dataset seeds)", "",
                  "| Model | Attack | " + " | ".join(g.replace("_", " ") for g in groups) + " |", "|---|---|" + "---:|" * len(groups)]
        for m, by_size in d["caught"].items():
            row = lambda label, v: f"| {m} | {label} | " + " | ".join("{:.1f} ± {:.1f}".format(*v[g]) for g in groups) + " |"
            lines.append(row("none (false alarms)", d["false_alarms"][m]))
            lines += [row(f"size {100 * float(s):g}%, K = {k[1:]}", v) for s, b in by_size.items() for k, v in b.items()]
        lines.append("")
    with open(os.path.join(folder, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--weights", nargs="+", default=["experiments/v2", "experiments/v2/baselines"])
    ap.add_argument("--sizes", nargs="+", type=float, default=[0.25, 0.5])
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--out", default="experiments/v2/adaptive")
    ap.add_argument("--summarize", metavar="DIR")
    a = ap.parse_args()
    summarize(a.summarize) if a.summarize else run(a)


if __name__ == "__main__":
    main()
