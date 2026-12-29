"""
Build the input packs of the RCA rerun on benchmark v2 (CPU, needs the simulator).

    python scripts/make_dataset.py --case ieee39 --seed 42 --out data/ieee39_s42.pkl
    python scripts/train_eval.py --data data/ieee39_s42.pkl --models PH-STGNN --save-weights --out runs/det
    python scripts/rca_v2_pack.py --data data/ieee39_s42.pkl --weights runs/det --out experiments/rca_v2/packs

A pack holds everything the GPU stage reads: telemetry text, reference reports, and the frozen
detector's outputs (alarm, suspect buses, top-K embeddings). So the GPU stage needs no simulator,
and every language-model condition sees exactly the same windows and the same detector.

The language model is trained on *new* episodes ("slm" split) that the detector never saw. On its
own training windows the detector is almost perfect, so hints taken from them would teach the
language model to trust the detector more than it deserves.
"""
import argparse
import hashlib
import io
import json
import os
import random
import time
from collections import defaultdict

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from make_dataset import simulate  # noqa: E402
from train_eval import Workspace, score_split  # noqa: E402

META = ("episode_id", "scenario", "y_graph", "target_buses", "affected_buses", "compromised_gws",
        "load_scale", "tripped_line", "dv_sign", "ddeg_sign", "rca_text", "summary_text")
SLM_REP0 = 1000                 # repeat ids far away from the detector's episodes


def slm_jobs(epg, seed, reps):
    """Extra training-pool episodes for the language model; seeds never collide with episode_plan_v2."""
    return [{"split": "slm", "rep": SLM_REP0 + r, "scenario": sc,
             "ep_seed": int(np.random.SeedSequence([seed, SLM_REP0 + r, i, 77]).generate_state(1)[0])}
            for r in range(reps) for i, sc in enumerate(epg.SCENARIO_LIST)]


def pick_windows(windows, per_episode, seed, n_windows_full):
    """
    Random windows, `per_episode` from each episode: attacked ones for an attack episode; for a benign
    episode only the last third, because a window recorded before a line trip or outage carries the
    name of an event that has not happened yet.
    """
    rng, by_ep = random.Random(seed), defaultdict(list)
    for w in windows:
        by_ep[w["episode_id"]].append(w)
    out = []
    for ep in sorted(by_ep):
        ws = by_ep[ep]
        if ep.split("-", 2)[2] in ATTACKS:
            pool = [w for w in ws if w["y_graph"] == 1]
        else:
            assert len(ws) == n_windows_full, f"{ep}: windows missing"
            pool = ws[-(-2 * n_windows_full // 3):]
        rng.shuffle(pool)
        out += pool[:per_episode]
    return out


def build_pack(ws, det, rec, picked):
    """Text, labels and frozen detector outputs for the picked windows."""
    import torch
    epg, sim = ws.epg, ws.sim
    t = epg.stack_windows(picked, ws.bank["index"])
    det.eval()
    probs, topk, z, node = [], [], [], []
    with torch.no_grad():
        for ids in torch.arange(len(picked)).split(128):
            o = det(t["x_phy"][ids], t["x_cyber"][ids])
            probs.append(torch.sigmoid(o["graph_logit"]).numpy())
            node.append(torch.sigmoid(o["node_logits"]).numpy())
            topk.append(o["topk_idx"].numpy())
            z.append(o["z_sub"].numpy())
    probs, node, topk, z = map(np.concatenate, (probs, node, topk, z))
    feat = np.concatenate([t["x_phy"].mean(2).flatten(1).numpy(), t["x_cyber"].mean(2).flatten(1).numpy()], 1)
    rows = []
    for i, w in enumerate(picked):
        if w["y_graph"] and f"Cut-Set: {w['affected_buses']} |" not in w["rca_text"]:
            raise SystemExit("a reference report does not list its full cut-set; rebuild the dataset with make_dataset.py")
        r = {k: w[k] for k in META}
        r.update(split=w["split"], telemetry=epg.serialize_raw_telemetry_text(w, sim), prob=round(float(probs[i]), 6),
                 suspects=np.where(node[i] > rec["t_node"])[0].tolist(), topk=topk[i].tolist())
        rows.append(json.loads(json.dumps(r, default=lambda o: o.item())))
    return rows, {"z_sub": z.astype(np.float32), "topk_idx": topk.astype(np.int16), "feat": feat.astype(np.float32)}


def save_pack(path, head, rows, arrays):
    blob = np.frombuffer(json.dumps({"head": head, "rows": rows}, sort_keys=True).encode(), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, meta=blob, **arrays)
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def load_pack(path):
    """-> (head, rows, arrays); no pickle involved."""
    with np.load(path, allow_pickle=False) as d:
        m = json.loads(d["meta"].tobytes().decode())
        return m["head"], m["rows"], {k: d[k] for k in d.files if k != "meta"}


def main():
    global ATTACKS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True, help="directory with the PH-STGNN .pt and .json of train_eval.py")
    ap.add_argument("--slm-reps", type=int, default=30, help="extra episodes per scenario for the language model")
    ap.add_argument("--slm-per-episode", type=int, default=2)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    t0 = time.time()
    ws = Workspace(a.data)
    ATTACKS = ws.epg.ATTACK_SCENARIOS
    slug = os.path.join(a.weights, f"{ws.case}_s{ws.seed}_PH-STGNN")
    with open(slug + ".json") as f:
        rec = json.load(f)
    det = ws.build("PH-STGNN", hidden=rec["hidden"])
    det.load_state_dict(torch.load(slug + ".pt", weights_only=True))
    # The weights must be the ones behind the recorded scores.
    for s in ("test", "zeroday"):
        p = ws.epg.predict_windows(det, ws.tensors[s])
        q = score_split(ws, s, p["graph_prob"], p["node_prob"], rec["t_graph"], rec["t_node"])
        for k in ("det_f1", "loc_f1"):
            if abs(q[k] - rec[s][k]) > 0.05:
                raise SystemExit(f"detector or dataset differs from {slug}.json: {s} {k} {q[k]:.2f} != {rec[s][k]:.2f}")

    slm = simulate(ws.case, slm_jobs(ws.epg, ws.seed, a.slm_reps), ws.cfg, ws.seed, a.workers)
    ws.epg.apply_scaler(slm, ws.stats)
    ws.splits["slm"], ws.tensors["slm"] = slm, ws.epg.stack_windows(slm, ws.bank["index"])
    p = ws.epg.predict_windows(det, ws.tensors["slm"])
    fresh = score_split(ws, "slm", p["graph_prob"], p["node_prob"], rec["t_graph"], rec["t_node"])
    n_full = len(range(ws.cfg["window_len"], ws.cfg["steps_per_ep"], ws.cfg["window_stride"]))
    picked = (pick_windows(slm, a.slm_per_episode, ws.seed * 10 + 1, n_full)
              + pick_windows(ws.splits["test"], 1, ws.seed * 10 + 2, n_full)
              + pick_windows(ws.splits["zeroday"], 1, ws.seed * 10 + 3, n_full))
    rows, arrays = build_pack(ws, det, rec, picked)
    with open(slug + ".pt", "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    head = {"case": ws.case, "seed": ws.seed, "n_buses": ws.sim.n_buses, "n_gateways": ws.sim.n_gateways,
            "bus_to_gw": [int(g) for g in ws.sim.bus_to_gw], "neighbors": {str(b): sorted(int(v) for v in n) for b, n in ws.sim.neighbors.items()},
            "t_graph": rec["t_graph"], "t_node": rec["t_node"], "detector": "PH-STGNN", "detector_sha256": sha,
            "detector_on_slm_episodes": {k: fresh[k] for k in ("det_f1", "far", "loc_f1")},
            "dataset_cfg": ws.cfg, "slm_reps": a.slm_reps, "slm_per_episode": a.slm_per_episode}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{ws.case}_s{ws.seed}.npz")
    save_pack(path, head, rows, arrays)
    n = {s: sum(r["split"] == s for r in rows) for s in ("slm", "test", "zeroday")}
    print(f"{path}: {n} windows, {os.path.getsize(path) / 1e6:.1f} MB, {time.time() - t0:.0f}s | detector on slm episodes: "
          + ", ".join(f"{k} {fresh[k]:.1f}" for k in ("det_f1", "far", "loc_f1")))


if __name__ == "__main__":
    main()
