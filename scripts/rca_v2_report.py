"""
Score the RCA rerun and test the comparisons fixed in experiments/rca_v2/PLAN.md (CPU).

    python scripts/rca_v2_report.py                    # Qwen2.5-7B runs in experiments/rca_v2/runs
    python scripts/rca_v2_report.py --model 3B

Works on whatever jobs are finished and says which are missing. Adds three rows that use no
language model: the reference text (upper bound), the detector plus a fixed template, and the
report of the most similar training window. Writes summary_<model>.json and .md next to --runs.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from cell_loader import REPO_ROOT, load_cells  # noqa: E402
from compute_rca_stats import holm_bonferroni  # noqa: E402
from rca_v2_pack import load_pack  # noqa: E402

ROOT = os.path.join(REPO_ROOT, "experiments", "rca_v2")
SPLITS = ("test", "zeroday")
LLM = ("full", "hints", "text", "tokens", "zero_shot", "full_shuffled")
CONTROLS = ("template", "nearest_report", "reference")
# Fixed before the run (PLAN.md). Primary: metric "accuracy", split "test", Holm over these six.
FAMILY = (("full", "hints"), ("full", "text"), ("tokens", "text"), ("full", "full_shuffled"),
          ("full", "template"), ("full", "nearest_report"))
METRICS = ("accuracy", "alarm", "event", "target_f1", "cutset_f1", "gateway_f1", "sign", "PCS", "PCS_strict", "EG_HR")
BENIGN = {"nominal": "NOMINAL OPERATION", "wan_congestion": "WAN CONGESTION", "n1_line_trip": "N-1 LINE",
          "gen_outage": "GENERATOR OUTAGE", "steep_load_ramp": "LOAD RAMP"}
SAYS_NORMAL = re.compile(r"\bNORMAL\b|NO FDIA|NO FALSE DATA INJECTION|NO CYBER INTRUSION")
_C = {}


# ---- scoring ------------------------------------------------------------------------------------
def _ints(pattern, text):
    m = re.search(pattern, text, re.IGNORECASE)
    return set(map(int, re.findall(r"\d+", m.group(1)))) if m else set()


def set_f1(pred, true):
    return 2 * len(pred & true) / (len(pred) + len(true)) if pred or true else 1.0


def field_scores(epg, text, row):
    """
    One value in [0, 1] per statement of the report. `accuracy` is their mean:
      attack: alarm, attack type, target buses (F1), cut-set buses (F1), gateways (F1);
      benign: no alarm, event type, no isolation ordered.
    A missed attack or a false alarm scores 0 on every statement, and so does text that reports neither
    an attack nor normal operation.
    """
    up = text.upper().replace("_", " ")
    alarm = epg.predict_event_class_from_text(text)
    mit = text[text.upper().rfind("MITIGATION"):] if "MITIGATION" in text.upper() else ""
    if row["y_graph"] == 1:
        ok = float(alarm == 1)
        s = {"alarm": ok, "event": ok * (row["scenario"].upper().replace("_", " ") in up),
             "target_f1": ok * set_f1(_ints(r"Target Bus(?:es)?\s*:?\s*\[([\d,\s]*)\]", text), set(row["target_buses"])),
             "cutset_f1": ok * set_f1(_ints(r"Cut-?\s?Set\s*:?\s*\[([\d,\s]*)\]", text), set(row["affected_buses"])),
             "gateway_f1": ok * set_f1(set(map(int, epg.GW_RE.findall(text))), set(row["compromised_gws"]))}
        s["accuracy"] = float(np.mean(list(s.values())))
        m = epg.BIAS_RE.search(text)
        s["sign"] = ok * float(bool(m) and (m.group(1), m.group(2)) == (row["dv_sign"], row["ddeg_sign"]))
        return s
    ok = float(alarm == 0 and bool(SAYS_NORMAL.search(up)))       # saying nothing is not reporting normal operation
    s = {"alarm": ok, "event": ok * (BENIGN[row["scenario"]] in up),
         "action": ok * float(bool(mit) and not re.search(r"isolate\s+GW|quarantin|block", mit, re.IGNORECASE)
                              and not epg.UNSAFE_ACTION_RE.search(mit))}
    s["accuracy"] = float(np.mean(list(s.values())))
    return s


def _init(case, seeds):
    _C["epg"] = load_cells()
    _C["sim"] = {s: _C["epg"].CyberPhysicalGridSimulator(case, 35.0, s, benchmark="v2") for s in seeds}


def _score(job):
    seed, rows, texts = job
    epg, sim = _C["epg"], _C["sim"][seed]
    out = []
    for r, t in zip(rows, texts):
        a = epg.audit_single_rca(t, r, sim)
        out.append({**field_scores(epg, t, r), "PCS": a["PCS"], "EG_HR": a["EG_HR"],
                    "PCS_strict": epg.audit_rca_strict(t, r, sim)["PCS_strict"]})
    return out


# ---- controls without a language model -----------------------------------------------------------
def nearest_reports(rows, arr, ids, train):
    x = arr["feat"].astype(np.float64)
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-6
    z = (x - mu) / sd
    return [rows[train[int(np.argmin(((z[train] - z[i]) ** 2).sum(1)))]]["rca_text"] for i in ids]


def template_reports(epg, sim, head, rows, arr, ids, train):
    """
    Detector output written into the report template of the simulator. The statements the detector
    does not make itself (event type, which suspects are targets, bias signs) come from logistic
    regressions on the same frozen embeddings that the graph tokens carry.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fit = lambda x, y: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)).fit(x, y)
    z, gw = arr["z_sub"].astype(np.float64), head["bus_to_gw"]
    ev_x = np.concatenate([z.mean(1), z.max(1), arr["feat"], np.array([[r["prob"]] for r in rows])], 1)
    event = fit(ev_x[train], [rows[i]["scenario"] for i in train])
    names = list(event.classes_)

    def cand(i):
        sus = set(rows[i]["suspects"])
        nb = [np.mean([v in sus for v in head["neighbors"][str(b)]]) for b in rows[i]["topk"]]
        return np.concatenate([z[i], np.array([[b in sus, f] for b, f in zip(rows[i]["topk"], nb)], float)], 1)
    atk = [i for i in train if rows[i]["y_graph"]]
    target = fit(np.concatenate([cand(i) for i in atk]),
                 np.concatenate([[b in rows[i]["target_buses"] for b in rows[i]["topk"]] for i in atk]))
    sv, sa = (fit(z[atk, 0], [rows[i][k] for i in atk]) for k in ("dv_sign", "ddeg_sign"))
    out = []
    for i in ids:
        r, alarm = rows[i], rows[i]["prob"] > head["t_graph"]
        p = event.predict_proba(ev_x[i: i + 1])[0]
        ok = [k for k, n in enumerate(names) if (n in epg.ATTACK_SCENARIOS) == alarm]
        ref = {"scenario": names[max(ok, key=lambda k: p[k])], "tripped_line": None}
        if alarm:
            pt = target.predict_proba(cand(i))[:, 1]
            t = sorted(b for b, q in zip(r["topk"], pt) if q > 0.5) or [r["topk"][int(np.argmax(pt))]]
            cut = sorted(set(r["suspects"]) | set(t))
            ref.update(target_buses=t, affected_buses=cut, compromised_gws=sorted({gw[b] for b in cut}),
                       dv_sign=sv.predict(z[i: i + 1, 0])[0], ddeg_sign=sa.predict(z[i: i + 1, 0])[0], dv_pct=0.0, ddeg=0.0)
        out.append(epg.format_rca_report(sim, int(alarm), ref)[0])
    return out


# ---- statistics ---------------------------------------------------------------------------------
def paired_test(d, seed, n_perm=100_000):
    """Two-sided Monte Carlo sign-flip test and bootstrap interval; one difference per independent episode."""
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    nz, hits = d[d != 0], 0
    for _ in range(n_perm // 10_000):
        s = rng.integers(0, 2, (10_000, len(nz)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(s @ nz) >= abs(nz.sum()) - 1e-9).sum())
    boot = d[rng.integers(0, len(d), (10_000, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(q) for q in np.percentile(boot, [2.5, 97.5])],
            "p": (hits + 1) / (n_perm + 1), "episodes": len(d), "non_ties": len(nz)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="7B")
    ap.add_argument("--case", default="ieee39")
    ap.add_argument("--packs", default=os.path.join(ROOT, "packs"))
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--out", default=None, help="default: the directory above --runs")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    a.out = a.out or os.path.dirname(os.path.abspath(a.runs))
    os.makedirs(a.out, exist_ok=True)
    packs, shas, shortened = {}, {}, []
    for p in sorted(glob.glob(os.path.join(a.packs, f"{a.case}_s*.npz"))):
        head, rows, arr = load_pack(p)
        packs[head["seed"]] = (head, rows, arr)
        with open(p, "rb") as f:
            shas[head["seed"]] = hashlib.sha256(f.read()).hexdigest()
    epg = load_cells()
    texts, cost, missing, commits = {}, defaultdict(list), [], set()      # texts[(system, seed, split)] = {row: report}
    for seed, (head, rows, arr) in packs.items():
        sim = epg.CyberPhysicalGridSimulator(a.case, 35.0, seed, benchmark="v2")
        idx = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("slm",) + SPLITS}
        for s in SPLITS:
            texts["reference", seed, s] = {i: rows[i]["rca_text"] for i in idx[s]}
            texts["nearest_report", seed, s] = dict(zip(idx[s], nearest_reports(rows, arr, idx[s], idx["slm"])))
            texts["template", seed, s] = dict(zip(idx[s], template_reports(epg, sim, head, rows, arr, idx[s], idx["slm"])))
        for c in LLM[:5]:
            path = os.path.join(a.runs, f"{a.case}_s{seed}_{a.model}_{c}.json")
            if not os.path.exists(path):
                missing.append(f"seed {seed} {c}")
                continue
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            job = rec["job"]
            if job["pack_sha256"] != shas[seed] or job["condition"] != c:
                raise SystemExit(f"{path} was not made from the pack in {a.packs}")
            if job["max_train"] or job["max_eval"]:
                shortened.append(f"seed {seed} {c}")
            commits.add(rec.get("model_commit"))
            for key, name in (("reports", c), ("reports_shuffled_tokens", "full_shuffled")):
                for s, v in rec.get(key, {}).items():
                    texts[name, seed, s] = {x["row"]: x["gen"] for x in v}
            cost[c].append({**rec["latency"], "vram_gb": rec.get("infer_peak_vram_gb_batch1"),
                            "train_min": rec["training"]["train_s"] / 60 if "training" in rec else None,
                            "truncated": sum(x["truncated"] for v in rec["reports"].values() for x in v)})

    keys = [(k, sorted(v)) for k, v in texts.items()]
    jobs = [(k[1], [packs[k[1]][1][i] for i in ids], [texts[k][i] for i in ids]) for k, ids in keys]
    scored, n_done, n_all = {}, 0, sum(len(ids) for _, ids in keys)
    print(f"checking {n_all} reports, each with a power-flow test of its mitigation, on {a.workers} processes", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.case, sorted(packs))) as ex:
        for (k, ids), r in zip(keys, ex.map(_score, jobs)):
            scored[k], n_done = dict(zip(ids, r)), n_done + len(ids)
            print(f"  {n_done}/{n_all}", flush=True)

    systems = [n for n in LLM + CONTROLS if any(k[0] == n for k in scored)]
    table, per_seed = {}, {}
    for s in SPLITS:
        for n in systems:
            sc = {seed: list(scored[n, seed, s].values()) for seed in packs if (n, seed, s) in scored}
            avg = lambda v, m: float(np.mean([x[m] for x in v if m in x]) * (1 if m in ("PCS", "PCS_strict", "EG_HR") else 100))
            table.setdefault(s, {})[n] = {m: [float(np.mean(q)), float(np.std(q, ddof=1)) if len(q) > 1 else None]
                                          for m in METRICS for q in [[avg(v, m) for v in sc.values()]]}
            table[s][n]["seeds"] = sorted(sc)
    tests = {}
    for s in SPLITS:
        for x, y in FAMILY:
            seeds = [q for q in packs if (x, q, s) in scored and (y, q, s) in scored]
            if not seeds:
                continue
            d = {q: [100 * (scored[x, q, s][i]["accuracy"] - scored[y, q, s][i]["accuracy"]) for i in sorted(scored[x, q, s])
                     if i in scored[y, q, s]] for q in seeds}
            tests.setdefault(s, {})[f"{x} - {y}"] = {
                **paired_test(np.concatenate(list(d.values())), zlib.crc32(f"{s}{x}{y}".encode())),
                "per_seed": {str(q): float(np.mean(v)) for q, v in d.items()}}
        t = tests.get(s, {})
        for r, h in zip(t.values(), holm_bonferroni([r["p"] for r in t.values()])):
            r["p_holm"] = h
    complete = not missing and not shortened
    res = {"model": a.model, "model_commits": sorted(c for c in commits if c), "complete": complete, "missing_jobs": missing,
           "shortened_jobs": shortened,
           "table": table, "tests_accuracy": tests, "cost": dict(cost),
           "detector_on_slm_episodes": {str(s): p[0]["detector_on_slm_episodes"] for s, p in packs.items()}}
    base = os.path.join(a.out, f"summary_{a.model}")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    md = [f"# RCA on benchmark v2, Qwen2.5-{a.model}, {a.case}", ""]
    if missing:
        md += [f"**INCOMPLETE: {len(missing)} of {5 * len(packs)} jobs are missing** ({', '.join(missing)}). "
               "Tests below are provisional and must not be reported.", ""]
    if shortened:
        md += [f"**NOT A RESULT: made with --max-train or --max-eval** ({', '.join(shortened)}).", ""]
    pv = lambda p: f"{p:.4f}" if p >= 1e-4 else "<0.0001"
    show = ("accuracy", "alarm", "event", "target_f1", "cutset_f1", "gateway_f1", "sign", "PCS", "PCS_strict", "EG_HR")
    for s in SPLITS:
        md += [f"## {s}: mean over dataset seeds, % (sd)", "", "| System | " + " | ".join(show) + " |", "|" + "---|" * (len(show) + 1)]
        for n in systems:
            c = [f"{m[0]:.1f}" + (f" ({m[1]:.1f})" if m[1] is not None else "") for m in (table[s][n][k] for k in show)]
            md.append(f"| {n} | " + " | ".join(c) + " |")
        md.append("")
        if tests.get(s):
            md += [f"Paired tests on `accuracy`, {s}" + (" (primary)" if s == "test" else " (secondary)") + ", unit = episode:", "",
                   "| Comparison | Difference (pp) | 95% CI | p | p (Holm) | per seed |", "|---|---|---|---|---|---|"]
            for k, r in tests[s].items():
                md.append(f"| {k} | {r['diff']:+.1f} | {r['ci95'][0]:+.1f} to {r['ci95'][1]:+.1f} | {pv(r['p'])} | {pv(r['p_holm'])} | "
                          + ", ".join(f"{v:+.1f}" for v in r["per_seed"].values()) + f" (n={r['episodes']}) |")
            md.append("")
    if cost:
        f = lambda v: "--" if (q := [x for x in v if x is not None]) == [] else f"{np.mean(q):.1f}"
        md += ["## Cost (single window, measured during generation)", "",
               "| Condition | TTFT ms | report ms | tokens | power W | VRAM GB | training min | cut-off reports |", "|" + "---|" * 8]
        for c, v in cost.items():
            md.append(f"| {c} | " + " | ".join(f([x[k] for x in v]) for k in ("ttft_ms", "report_ms", "tokens_per_report", "power_w",
                                                                             "vram_gb", "train_min")) + f" | {sum(x['truncated'] for x in v)} |")
    with open(base + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
