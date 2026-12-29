"""
Binds every result quoted in paper/main.tex to the file it comes from.

    python scripts/paper_numbers.py                                  # check paper/main.tex
    python scripts/paper_numbers.py --fill draft.tex                 # fill @@expression@@ and write main.tex

paper/number_sources.json lists each number with the expression that computes it and the text around it.
The check recomputes the expression from the result files and looks for the number in that context, so
a stale number, a changed result and an edited sentence all fail.
"""
import argparse
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES, SPLITS = ("ieee39", "ieee118"), ("test", "zeroday")
METHODS = [("WLS-LNR", "Residual test (WLS)"), ("1-NN", "Nearest window"), ("Change rule", "Largest change"),
           ("Delay rule", "Slowest gateway"), ("CNN-BiLSTM", "CNN-BiLSTM"), ("Transformer", "Transformer"),
           ("ChebNet", "ChebNet~\\cite{defferrard2016chebnet}"), ("ARMA-GNN", "ARMA-GNN~\\cite{boyaci2022joint}"),
           ("TCN-GCN", "TCN-GCN~\\cite{yu2024localization}"), ("PH-STGNN", "PH-STGNN (our encoder)"),
           ("AMI", "\\textbf{EdgePhyGraph}")]
PARTS = [("AMI w/o inversion", "Inversion (MLP predicts bias)"), ("AMI w/o physics layer", "\\quad and physics readout"),
         ("AMI w/o sparse prior", "Sparse prior (ridge instead)"), ("AMI w/o zero-injection reduction", "Zero-injection reduction"),
         ("AMI static topology", "Current topology"), ("AMI phy-only", "Traffic features")]
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


class Results:
    """Every method returns the string that is printed in the paper."""

    def __init__(self, root=ROOT):
        self.root = os.path.join(root, "experiments")
        load = lambda p: json.load(open(os.path.join(root, "experiments", p), encoding="utf-8"))
        self.det, self.dev_free = load("v2/summary.json"), load("v2/summary_later_seeds.json")
        self.stress, facts = load("v2/stress/summary.json"), load("v2/dataset_facts.json")
        self.adaptive = load("v2/adaptive/summary.json")
        self.data, self.sets, self.calib = facts["mean"], facts["runs"], load("v2/calibration.json")["mean"]
        self.audit, self.rca = load("audit_v1/audit.json"), load("rca_v2/summary_7B.json")
        prof = {c: load(f"v2/profile_{c}.json") for c in CASES}
        self.prof = {c: {r["model"]: r for r in p["rows"]} for c, p in prof.items()}
        self.cpus = {p["hardware"]["cpu"] for p in prof.values()}

    def row(self, case, split, model, det=None):
        return next(r for r in (det or self.det)[f"{case}/{split}"] if r["model"] == model)

    # ---- detection --------------------------------------------------------------------------------
    def m(self, case, split, model, metric, d=1):
        return f"{self.row(case, split, model)[metric][0]:.{d}f}"

    def ms(self, case, split, model, metric, d=1):
        mean, std = self.row(case, split, model)[metric]
        return f"{mean:.{d}f} ({std:.{d}f})"

    def baselines(self, case, split):
        return [r for r in self.det[f"{case}/{split}"] if not r["model"].startswith("AMI")]

    def best(self, case, split, metric="loc_f1"):
        return max(self.baselines(case, split), key=lambda r: r[metric][0])

    def gain(self, case, split, model, later=False, signed=False):
        """Loc-F1 of AMI minus that of `model` in points. A gain quoted without its sign must be positive."""
        d = self.row(case, split, model, self.dev_free if later else None)["d_loc"][0]
        if signed:
            return f"${d:+.1f}$"
        assert d > 0, f"{model} is better than AMI on {case}/{split}"
        return f"{d:.1f}"

    def loss(self, case, split, model):
        """Points by which `model` is better than AMI."""
        d = self.row(case, split, model)["d_loc"][0]
        assert d < 0, f"{model} is not better than AMI on {case}/{split}"
        return f"{-d:.1f}"

    def per_dataset(self, case, split, model=None):
        return list(self.row(case, split, model or self.best(case, split)["model"])["d_loc_seeds"].values())

    def wins(self, case, split, model=None):
        """On how many datasets AMI has the higher Loc-F1 (default: against the best baseline)."""
        return WORDS[sum(d > 0 for d in self.per_dataset(case, split, model))]

    def span(self, case, split, model=None):
        d = self.per_dataset(case, split, model)
        return f"{min(d):.1f} to {max(d):.1f}"

    def best_gain(self, case, split):
        return self.gain(case, split, self.best(case, split)["model"])

    def best_ci(self, case, split):
        return self.ci(case, split, self.best(case, split)["model"])

    def ci(self, case, split, model, later=False):
        _, lo, hi = self.row(case, split, model, self.dev_free if later else None)["d_loc"]
        return f"${lo:.1f}$ to ${hi:.1f}$"

    def p(self, case, split, model):
        p = self.row(case, split, model)["p_det_holm"]
        return "<0.001" if p < 0.001 else f"={p:.3f}" if p < 0.1 else f"={p:.2f}"

    def p_max(self, case):
        """Largest corrected p of detection against a baseline on both splits, rounded up."""
        p = max(r["p_det_holm"] for s in SPLITS for r in self.baselines(case, s))
        return f"{math.ceil(p * 1000 - 1e-9) / 1000:.3f}"

    def nseeds(self):
        n = {len(r["seeds"]) for t in self.det.values() for r in t}
        assert len(n) == 1, f"methods have different numbers of seeds: {n}"
        return WORDS[n.pop()]

    def nseedsW(self):
        return self.nseeds().capitalize()

    def nbase(self):
        n = {len(self.baselines(c, s)) for c in CASES for s in SPLITS}
        assert n == {len(METHODS) - 1}, n
        return WORDS[n.pop()]

    def nbaseW(self):
        return self.nbase()

    # ---- data, audit, cost ------------------------------------------------------------------------
    def fact(self, case, *keys, d=1):
        v = self.data[case]
        for k in keys:
            v = v[k]
        return f"{v:.{d}f}"

    def maxforge(self, case):
        """Largest forged injection at any bus over all splits and dataset seeds (p.u.)."""
        return f"{max(r[s]['largest_forged_injection_pu'] for r in self.sets if r['case'] == case for s in ('train', 'val', *SPLITS)):.1f}"

    def au(self, key):
        return f"{100 * {'nn_test': self.audit['one_nn_test_det_f1'], 'nn_zd': self.audit['one_nn_zeroday_det_f1'], 'pad_test': self.audit['padding_rule_test']['f1']}[key]:.1f}"

    def ghz(self):
        """Clock rate of the CPU on which both cost profiles were measured."""
        assert len(self.cpus) == 1, f"profiles from different CPUs: {self.cpus}"
        return f"{float(re.search(r'@ ([0-9.]+)GHz', *self.cpus)[1]):.1f}"

    def lat(self, case, model, q, d=1):
        return f"{self.prof[case][model][f'lat_ms_{q}']:.{d}f}"

    def cal(self, case, split, kind):
        """RMS of the forecast error divided by the predicted standard deviation (1 = calibrated)."""
        return f"{self.calib[case][split][kind]:.2f}"

    def params(self, model):
        return f"{self.prof['ieee39'][model]['params'] / 1e3:.0f}"

    # ---- stress -----------------------------------------------------------------------------------
    def st(self, case, part, *keys, d=1):
        v = self.stress[case][part]
        for k in keys:
            v = v[k]
        return f"{v[0]:.{d}f}"

    def altered_seeds(self, case, cond):
        """Results on altered test windows, one entry per dataset and condition starting with `cond`."""
        v = []
        for s in self.stress[case]["seeds"]:
            with open(os.path.join(self.root, "v2", "stress", f"{case}_s{s}.json"), encoding="utf-8") as f:
                v += [r for k, r in json.load(f)["altered"].items() if k.startswith(cond)]
        assert len(v) >= len(self.stress[case]["seeds"]), f"no results for {cond}"
        return v

    def worst(self, cond, model, metric="far"):
        """Largest value of `metric` on any single dataset of both grids."""
        return f"{max(r[model][metric] for c in CASES for r in self.altered_seeds(c, cond)):.1f}"

    def ahead(self, case, cond, model="PH-STGNN"):
        """Number of datasets on which the Loc-F1 of AMI is higher than that of `model`, as a word."""
        n = sum(r["AMI"]["loc_f1"] > r[model]["loc_f1"] for r in self.altered_seeds(case, cond))
        return ("none", "one", "two", "three", "four", "five")[n]

    def delta(self, case, cond, model, base=None):
        """Loss of Loc-F1 (points) of altered test windows against the stored ones."""
        o = self.stress[case]
        base = o["altered"][base] if base else o["stored"]["test"]
        return f"{base[model]['loc_f1'][0] - o['altered'][cond][model]['loc_f1'][0]:.1f}"

    def ad(self, case, model, k=1, event="all", size="0.25"):
        """Attacks caught (%) if they slide into benign windows; best of k random attacks. k = 0: false alarms."""
        o = self.adaptive[case]
        return f"{(o['caught'][model][size][f'K{k}'] if k else o['false_alarms'][model])[event][0]:.1f}"

    def ad_rest(self, case, k, size="0.25", but=("AMI",)):
        """Highest share of caught attacks among the other detectors."""
        return max((self.ad(case, m, k, "all", size) for m in self.adaptive[case]["caught"] if m not in but), key=float)

    def ex(self, key):
        """Facts of the example window (scripts/example_window.py)."""
        with open(os.path.join(self.root, "v2/example_window.json"), encoding="utf-8") as f:
            e = json.load(f)
        hit = [p > e["t_node"] for p in e["node_probability"]]
        sizes = [(abs(t), abs(h)) for t, h in zip(e["true_dP"], e["estimated_dP"]) if abs(t) > 0.02]
        return {"attacked_windows": str(e["attacked_windows"]), "changed": str(sum(e["y_node"])),
                "found": str(sum(h and bool(y) for h, y in zip(hit, e["y_node"]))), "false": str(sum(h and not y for h, y in zip(hit, e["y_node"]))),
                "targets": str(len(e["target_buses"])), "targets_found": str(sum(hit[b] for b in e["target_buses"])),
                "shrunk": all(h < t for t, h in sizes)}[key]

    def outage(self, case, model):
        """Loss of Loc-F1 (points) in outage windows when the topology is stale."""
        o = self.stress[case]["altered"]
        return f"{o['outage windows, live'][model]['loc_f1'][0] - o['outage windows, stale'][model]['loc_f1'][0]:.1f}"

    def recall_rest(self, case, split, model, without):
        """Lowest recall over all attack types except `without`."""
        by = self.stress[case]["stored"][split][model]["by"]
        return f"{min(v['recall'][0] for k, v in by.items() if k not in (without, 'onset', 'ongoing')):.1f}"

    def drift(self, case):
        """Load change (in % of the true injections) at which holding the last clean reading has the error of AMI."""
        r = self.stress[case]["stored"]["test"]["AMI"]["recovery"]["all"]
        a, h = r["AMI"]["pq_pu"][0], r["last clean window"]["pq_pu"][0]
        return f"{100 * (a * a - h * h) ** 0.5 / r['pq_true_rms'][0]:.0f}"

    # ---- reports ----------------------------------------------------------------------------------
    def rc(self, split, a, b, d=1):
        return f"{abs(self.rca['tests_accuracy'][split][f'{a} - {b}']['diff']):.{d}f}"

    def rm(self, split, name, d=1):
        return f"{self.rca['table'][split][name]['accuracy'][0]:.{d}f}"

    def rci(self, split, a, b):
        lo, hi = self.rca["tests_accuracy"][split][f"{a} - {b}"]["ci95"]
        return f"${lo:.1f}$ to ${hi:.1f}$"

    def rp(self, split, a, b):
        p = self.rca["tests_accuracy"][split][f"{a} - {b}"]["p_holm"]
        return "<0.001" if p < 0.001 else f"={p:.3f}" if p < 0.1 else f"={p:.2f}"

    # ---- tables -----------------------------------------------------------------------------------
    def table_main(self):
        cols = [(c, s, k) for c in CASES for s, k in (("test", "det_f1"), ("test", "far"), ("test", "loc_f1"),
                                                      ("zeroday", "det_f1"), ("zeroday", "loc_f1"))]
        rows = []
        for m, label in METHODS:
            cells = []
            for c, s, k in cols:
                v = {x: round(self.row(c, s, x)[k][0], 1) for x, _ in METHODS}
                top = (min if k == "far" else max)(v.values())
                mean, std = self.row(c, s, m)[k]
                cells.append((f"\\textbf{{{mean:.1f}}}" if v[m] == top else f"{mean:.1f}") + f" ({std:.1f})")
            rows.append(label + " & " + " & ".join(cells) + " \\\\")
        rows.insert(4, "\\midrule"), rows.insert(-1, "\\midrule")
        return "\n".join(rows)

    # The five tables below are not in the 8-page version, which shows these results in figures and text.
    def table_abl(self):
        rows, err = [], lambda m: [self.m(c, "test", m, "pq_rmse_pu_recovered", 3) for c in CASES
                                   if any(r["model"] == m for r in self.det[f"{c}/test"])]
        for m, label in PARTS:
            cells = []
            for c in CASES:
                for s in SPLITS:
                    r = next((r for r in self.det[f"{c}/{s}"] if r["model"] == m), None)
                    if r is None:
                        cells.append("--")
                        continue
                    d, lo, hi = -r["d_loc"][0], -r["d_loc"][2], -r["d_loc"][1]
                    d, lo, hi = (round(v, 1) + 0.0 for v in (d, lo, hi))                    # no "-0.0"
                    mean = f"$\\mathbf{{{d:+.1f}}}$" if lo > 0 or hi < 0 else f"${d:+.1f}$"
                    cells.append(f"{mean} [${lo:.1f}$, ${hi:.1f}$]")
            rows.append(label + " & " + " & ".join(cells + (err(m) + ["--"])[:2]) + " \\\\")
        rows.append("\\midrule")
        rows.append("Nothing removed & " + " & ".join(["0"] * 4 + err("AMI")) + " \\\\")
        return "\n".join(rows)

    def table_ops(self):
        rows = []
        for k, label in ((1, "1 window"), (2, "2 windows")):
            for m, name in (("AMI", "EdgePhyGraph"), ("PH-STGNN", "PH-STGNN")):
                o = [self.stress[c]["stored"]["test"][m]["operating"][f"k{k}"] for c in CASES]
                rows.append(f"{label if m == 'AMI' else ''} & {name} & " + " & ".join(
                    f"{x['benign_with_alarm'][0]:.1f} & {x['attacks_caught'][0]:.1f}" for x in o) + " \\\\")
        return "\n".join(rows)

    def table_stress(self):
        rows, conditions = [], [
            ("simulated", "nominal=0", "None"), ("simulated", "no_delay=0", "No interception delay"),
            ("simulated", "noise_db=25", "Noise 25~dB"),
            ("simulated", "load_diversity=0.12", "Load spread 12\\%"), ("simulated", "load_diversity=0.16", "Load spread 16\\%"),
            None, ("stored", "test", "None"), ("altered", "line_error=0.1", "Line parameters $\\pm$10\\%"),
            ("altered", "lost_gateways=1", "One gateway lost"), ("altered", "lost_gateways=2", "Two gateways lost"),
            None, ("altered", "outage windows, live", "Line out, topology known"),
            ("altered", "outage windows, stale", "Line out, topology stale")]
        for x in conditions:
            if x is None:
                rows.append("\\midrule")
                continue
            part, cond, label = x
            cells = [f"{self.stress[c][part][cond][m][k][0]:.1f}" for c in CASES for m in ("AMI", "PH-STGNN") for k in ("far", "loc_f1")]
            rows.append(label + " & " + " & ".join(cells) + " \\\\")
        return "\n".join(rows)

    def table_adaptive(self):
        rows, cols = [], [(0, "all"), (1, "nominal"), (1, "steep_load_ramp"), (1, "gen_outage"), (10, "all"), (100, "all"),
                          (10, "all", "0.5"), (100, "all", "0.5")]
        for c, title in zip(CASES, ("39-bus", "118-bus")):
            for i, (m, label) in enumerate((("AMI", "EdgePhyGraph"), ("AMI w/o inversion", "\\quad w/o inversion"),
                                            ("PH-STGNN", "PH-STGNN"), ("ARMA-GNN", "ARMA-GNN"))):
                rows.append(f"{title if i == 0 else ''} & {label} & " + " & ".join(self.ad(c, m, *k) for k in cols) + " \\\\")
            rows.append("\\midrule")
        return "\n".join(rows[:-1])

    def table_rec(self):
        rows = []
        for k, label in (("received", "Received (forged)"), ("window start", "Hold first frames of the window"),
                         ("AMI", "EdgePhyGraph"), ("last clean window", "Hold last clean window$^\\ast$")):
            cells = [f"{self.stress[c]['stored']['test']['AMI']['recovery'][w][k]['pq_pu'][0]:.3f}"
                     for c in CASES for w in ("all", "onset", "ongoing")]
            rows.append(label + " & " + " & ".join(cells) + " \\\\")
        return "\n".join(rows)

    def table_rca(self):
        T, rows = self.rca["table"], []
        cols = [(s, k) for s in SPLITS for k in ("accuracy", "target_f1")]
        names = [("text", "Telemetry text only"), ("tokens", "\\quad + graph tokens"), ("hints", "\\quad + detector text"),
                 ("full", "\\quad + both"), ("full_shuffled", "\\quad + both, wrong tokens$^\\ast$"),
                 ("nearest_report", "Nearest training report"), ("template", "Detector + template")]
        for n, label in names:
            cells = []
            for s, k in cols:
                mean, std = T[s][n][k]
                top = max(round(T[s][x][k][0], 1) for x, _ in names)
                cells.append((f"\\textbf{{{mean:.1f}}}" if round(mean, 1) == top else f"{mean:.1f}") + f" ({std:.1f})")
            rows.append(label + " & " + " & ".join(cells) + " \\\\")
        rows.insert(5, "\\midrule")
        return "\n".join(rows)


def flat(s):
    return re.sub(r"\s+", " ", s)


def evaluate(expr, res):
    env = {k: getattr(res, k) for k in dir(res) if not k.startswith("_")}
    return eval(expr, {"__builtins__": {"abs": abs, "min": min, "max": max, "all": all, "any": any, "round": round, "float": float,
                                        "len": len}, "CASES": CASES, "SPLITS": SPLITS, **env})


def fill(draft, res):
    """Replaces @@expression@@ by its value and @@!condition@@ (a claim made in words) by nothing."""
    out, sources, pos = [], [], 0
    for m in re.finditer(r"[ \t]*@@!(.+?)@@|@@(.+?)@@", draft, re.S):
        out.append(draft[pos:m.start()])
        pos = m.end()
        if m.group(1):
            if not evaluate(m.group(1), res):
                raise SystemExit(f"claim is false: {m.group(1)}")
            sources.append({"claim": m.group(1)})
        else:
            v = str(evaluate(m.group(2), res))
            sources.append({"expr": m.group(2), "value": v, "at": sum(map(len, out))})
            out.append(v)
    out.append(draft[pos:])
    tex = "".join(out)
    for s in sources:
        if "at" in s:
            i = s.pop("at")
            s["before"], s["after"] = flat(tex[max(0, i - 40):i]), flat(tex[i + len(s["value"]):i + len(s["value"]) + 25])
    return tex, sources


def check(tex, sources, res):
    text, bad = flat(tex), []
    for s in sources:
        if "claim" in s:
            if not evaluate(s["claim"], res):
                bad.append(f"claim is false: {s['claim']}")
            continue
        now = str(evaluate(s["expr"], res))
        if now != s["value"]:
            bad.append(f"{s['expr']}: result files give {now!r}, the paper was built with {s['value']!r}")
        elif flat(s["before"] + now + s["after"]) not in text:
            bad.append(f"{s['expr']} = {now!r} not found after {s['before']!r}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fill", metavar="DRAFT")
    ap.add_argument("--tex", default=os.path.join(ROOT, "paper", "main.tex"))
    ap.add_argument("--sources", default=os.path.join(ROOT, "paper", "number_sources.json"))
    a = ap.parse_args()
    res = Results()
    if a.fill:
        tex, sources = fill(open(a.fill, encoding="utf-8").read(), res)
        with open(a.tex, "w", encoding="utf-8", newline="\n") as f:
            f.write(tex)
        with open(a.sources, "w", encoding="utf-8", newline="\n") as f:
            json.dump(sources, f, indent=1)
        print(f"wrote {a.tex} with {len(sources)} bound numbers, tables and claims")
        return
    sources = json.load(open(a.sources, encoding="utf-8"))
    bad = check(open(a.tex, encoding="utf-8").read(), sources, res)
    print("\n".join(bad) if bad else f"all {len(sources)} numbers, tables and claims agree with the result files")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
