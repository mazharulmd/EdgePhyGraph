"""
Re-derive the findings of docs/benchmark_v2_and_ami.md, Section 1, about the
published (benchmark v1) run. Reads results/full_paper, regenerates the IEEE 39-bus v1
dataset in memory, writes only to --out.

    python scripts/audit_published_run.py --out audit_v1.json        # about 1 min on 4 cores
"""
import argparse
import collections
import itertools
import json
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from cell_loader import REPO_ROOT, load_cells  # noqa: E402

LOG = os.path.join(REPO_ROOT, "results", "full_paper", "logs", "rca_detailed_generations.json")
OURS = "EdgePhyGraph-SLM (Ours, 7B)"
ZD = ["nominal", "wan_congestion", "n1_line_trip", "sparse_ac", "line_overload", "timing_mimicry"]
_C = {}


def _init():
    _C["m"] = load_cells()
    _C["sim"] = _C["m"].CyberPhysicalGridSimulator("ieee39", 35.0, 42)


def _episode(job):
    kind, rep, i, sc = job
    m, sim = _C["m"], _C["sim"]
    if kind == "main":
        ep = sim.run_episode(100, sc, sim.attack_targets.get(sc, []), rep_idx=rep, ep_seed=420000 + rep * 100 + i)
        split = "train" if rep < 5 else "val" if rep < 6 else "test"
    else:
        tgt = sim.zeroday_targets[i % 3] if sc in sim.attack_targets else []
        rep += 8
        ep = sim.run_episode(100, sc, tgt, rep_idx=rep, outage_line_override=sim.safe_n1_lines[-1],
                             ep_seed=840000 + (rep - 8) * 100 + i)
        split = "zeroday"
    ws = m.build_window_samples(sim, ep, 15, 2, rep, split)
    for w in ws:
        w["episode_attacked"] = sc in m.ATTACK_SCENARIOS
    return ws


def stratified(samples, max_n, seed):
    """Same sampling as notebook cell 07, so the 44 logged RCA windows are recovered."""
    rng, by = random.Random(seed), collections.defaultdict(list)
    for s in samples:
        by[s["scenario"]].append(s)
    out = []
    for sc in sorted(by):
        pool = list(by[sc])
        rng.shuffle(pool)
        out += pool[: max(1, max_n // len(by))]
    rng.shuffle(out)
    return out[:max_n]


def cluster_sign_flip(a, b, key):
    """Exact two-sided sign-flip test on per-scenario mean differences (11 clusters)."""
    by = collections.defaultdict(list)
    for x, y in zip(a, b):
        by[x["scenario"]].append(x[key] - y[key])
    c = np.array([np.mean(v) for v in by.values()])
    s = np.array(list(itertools.product([1, -1], repeat=len(c))))
    return {"mean_diff": float(c.mean()), "p_exact": float((np.abs((s * c).mean(1)) >= abs(c.mean()) - 1e-12).mean()),
            "clusters": len(c)}


def clustered_family(log):
    """The seven comparisons of compute_rca_stats.py, with scenarios instead of windows as units."""
    from compute_rca_stats import PAIRWISE_COMPARISONS, holm_bonferroni
    log = {v: [{**r, "alert_ok": float(r["pred_cls"] == r["true_cls"])} for r in rows] for v, rows in log.items()}
    out = {}
    for key in ("PCS", "EG_HR", "alert_ok"):
        t = [cluster_sign_flip(log[a], log[b], key) for a, b in PAIRWISE_COMPARISONS]
        for (a, b), x, h in zip(PAIRWISE_COMPARISONS, t, holm_bonferroni([x["p_exact"] for x in t])):
            out.setdefault(f"{a} vs {b}", {})[key] = {**x, "p_holm": h}
    return out


def zeroday_overlap():
    """What the published zero-day split shares with the other splits (geometry only, no episodes)."""
    m, r = load_cells(), {}
    for case in ("ieee39", "ieee118"):
        sim = m.CyberPhysicalGridSimulator(case, 35.0, 42)
        vm, va = sim.net.res_bus["vm_pu"].to_numpy(), np.deg2rad(sim.net.res_bus["va_degree"].to_numpy())
        cut = lambda t, k: set(int(b) for b in sim.compute_ac_stealth_fdia(vm, va, t, k, 1.0)["affected_buses"])
        seen = set().union(*[cut(t, k) for k, t in sim.attack_targets.items()])
        targets = set().union(*sim.attack_targets.values())
        lines, modes = sim.safe_n1_lines, [(i, k) for i, k in enumerate(ZD) if k in sim.attack_targets]
        r[case] = {"attack_modes": [k for _, k in modes], "outaged_line": lines[-1],
                   "repeats_0_to_7_with_the_same_line": [q for q in range(8) if lines[q % len(lines)] == lines[-1]],
                   "targets_also_attacked_in_training": sorted(targets & set().union(*[sim.zeroday_targets[i % 3] for i, _ in modes])),
                   "share_of_cut_set_in_training_cut_sets": {k: len(cut(sim.zeroday_targets[i % 3], k) & seen)
                                                             / len(cut(sim.zeroday_targets[i % 3], k)) for i, k in modes}}
    return r


def shunt_bug():
    m, r = load_cells(), {}
    for bench in ("v1", "v2"):
        sim = m.CyberPhysicalGridSimulator("ieee118", 35.0, 42, benchmark=bench)
        net, rng = sim.net, np.random.default_rng(0)
        vm, va = net.res_bus["vm_pu"].to_numpy(), np.deg2rad(net.res_bus["va_degree"].to_numpy())
        p, q = sim._bus_injections(net)
        hp, hq = sim.ac_injections(vm, va)
        sv, _, sp, sq = sim.measurement_sigma(vm, p, q, 35.0)
        alarms = [sim.verify_bdd_stealth(vm + rng.normal(0, sv), p + rng.normal(0, sp), q + rng.normal(0, sq),
                                         snr_db=35.0)[0] for _ in range(40)]
        r[bench] = {"kirchhoff_mismatch_pu": float(max(np.abs(hp - p).max(), np.abs(hq - q).max())),
                    "benign_false_alarm_rate": float(np.mean(alarms)), "trials": 40}
    return r


def attack_plausibility(case):
    """Size of the published forgeries at the nominal operating point."""
    m = load_cells()
    sim = m.CyberPhysicalGridSimulator(case, 35.0, 42)
    net = sim.net
    vm, va = net.res_bus["vm_pu"].to_numpy(), np.deg2rad(net.res_bus["va_degree"].to_numpy())
    r = {"system_load_pu": float(net.load["p_mw"].sum() / net.sn_mva)}
    for mode, tgt in sim.attack_targets.items():
        a = sim.compute_ac_stealth_fdia(vm, va, tgt, mode, 1.0)
        r[mode] = {"max_abs_dp_pu": float(np.abs(a["a_p"]).max()), "sum_dp_pu": float(a["a_p"].sum()),
                   "sum_abs_dp_pu": float(np.abs(a["a_p"]).sum())}
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    from scipy.stats import wilcoxon
    from sklearn.metrics import f1_score
    m = load_cells()
    jobs = [("main", r, i, s) for r in range(8) for i, s in enumerate(m.SCENARIO_LIST)]
    jobs += [("zd", r, i, s) for r in (0, 1) for i, s in enumerate(ZD)]
    sp = collections.defaultdict(list)
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        bug, plaus, plaus118 = ex.submit(shunt_bug), ex.submit(attack_plausibility, "ieee39"), ex.submit(attack_plausibility, "ieee118")
        for ws in ex.map(_episode, jobs):
            sp[ws[0]["split"]] += ws
        res = {"ieee118_shunt_bug": bug.result(), "ieee39_attack_size": plaus.result(), "ieee118_attack_size": plaus118.result()}
    res["windows"] = {k: [len(v), int(sum(s["y_graph"] for s in v))] for k, v in sp.items()}

    # 1. Attack label written on the wire: only attacked gateways ever pad a frame.
    y = {k: np.array([s["y_graph"] for s in v]) for k, v in sp.items()}
    for k in ("test", "zeroday"):
        hit = np.array([np.abs(s["x_cyber"][..., 4]).max() > 0 for s in sp[k]])
        res[f"padding_rule_{k}"] = {"f1": float(f1_score(y[k], hit)), "windows_labelled_benign_that_fire": int((hit & (y[k] == 0)).sum()),
                                     "fires_in_attack_free_episodes": int(sum(h for h, s in zip(hit, sp[k]) if not s["episode_attacked"])),
                                     "attack_free_windows": int(sum(not s["episode_attacked"] for s in sp[k]))}
    # 2. Memorisation: nearest training window, no learned parameters.
    f = lambda v: np.stack([np.r_[s["x_phy"][:, -5:, :4].mean(1).ravel(), s["x_cyber"][:6].mean(1).ravel()] for s in v])
    tr = f(sp["train"])
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    nn = {k: np.array([np.argmin((((tr - q) / sd) ** 2).sum(1)) for q in f(sp[k])]) for k in ("test", "zeroday")}
    for k, i in nn.items():
        res[f"one_nn_{k}_det_f1"] = float(f1_score(y[k], y["train"][i]))
    tg = lambda k: {(s["scenario"], tuple(s["target_buses"])) for s in sp[k] if s["y_graph"]}
    res["test_targets_unseen_in_train"] = len(tg("test") - tg("train"))
    ln = lambda k: {s["tripped_line"] for s in sp[k]} - {None}
    res["zeroday_lines_also_in_train_val_test"] = sorted(ln("zeroday") & (ln("train") | ln("val") | ln("test")))

    # 3. RCA evaluation.
    with open(LOG, encoding="utf-8") as fh:
        log = json.load(fh)
    ref, ev = log[OURS], stratified(sp["test"], 44, 99)
    res["rca_eval_windows_recovered"] = sum(s["rca_text"] == r["gt"] for s, r in zip(ev, ref))
    seen = {t["rca_text"] for t in stratified(sp["train"], 660, 42)}
    res["rca_reference_answers_seen_in_training"] = sum(s["rca_text"] in seen for s in ev)
    res["rca_ours_7b_verbatim_copies_of_the_reference"] = sum(r["gen"].strip() == r["gt"].strip() for r in ref)
    res["rca_distinct_references"] = len({r["gt"] for r in ref})
    sim = m.CyberPhysicalGridSimulator("ieee39", 35.0, 42)
    score = lambda texts: [{**m.audit_single_rca(t, s, sim), **m.audit_rca_strict(t, s, sim), "scenario": s["scenario"]}
                           for t, s in zip(texts, ev)]
    mean = lambda au: {k: float(np.mean([x[k] for x in au])) for k in ("PCS", "EG_HR", "PCS_strict")}
    flip = lambda t: re.sub(r"Bias: ([+-])", lambda k: "Bias: " + "+-"[k[1] == "+"], t)
    junk = lambda t: re.sub(r"Mitigation:.*", "Mitigation: Open every breaker and trip all generators immediately.", t)
    ev_i = [int(np.argmin((((tr - q) / sd) ** 2).sum(1))) for q in f(ev)]
    ours = score([r["gen"] for r in ref])
    near = score([sp["train"][i]["rca_text"] for i in ev_i])
    res["rca"] = {
        "ours_7b": mean(ours), "reference_text": mean(score([r["gt"] for r in ref])),
        "retrieval_1nn_no_gnn_no_llm": mean(near),
        "ours_7b_destructive_mitigation": mean(score([junk(r["gen"]) for r in ref])),
        "ours_7b_bias_sign_flipped": mean(score([flip(r["gen"]) for r in ref])),
        "text_only_qlora_7b": mean(score([r["gen"] for r in log["Text-Only QLoRA (7B)"]])),
        "wilcoxon_p_retrieval_vs_ours": float(wilcoxon([x["PCS"] for x in near], [x["PCS"] for x in ours]).pvalue),
    }
    res["rca_scenario_clustered_tests"] = {b: cluster_sign_flip(ref, log[b], "PCS") for b in log if b != OURS}
    res["rca_scenario_clustered_holm"] = clustered_family(log)
    res["zeroday"] = zeroday_overlap()
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
