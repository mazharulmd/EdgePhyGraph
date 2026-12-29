"""RCA rerun on benchmark v2: packs, prompts, training/generation (tiny offline model), scoring, statistics."""
import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import ROOT
from rca_v2_pack import load_pack
from rca_v2_report import FAMILY, field_scores, nearest_reports, paired_test, template_reports
import rca_v2_run as R

PACKS = [os.path.join(ROOT, "experiments", "rca_v2", "packs", f"ieee39_s{s}.npz") for s in (42, 43, 44)]


@pytest.fixture(scope="module")
def packs():
    return [load_pack(p) for p in PACKS]


def test_packs_keep_training_and_evaluation_apart(packs, sims):
    for head, rows, arr in packs:
        by = {s: [r for r in rows if r["split"] == s] for s in ("slm", "test", "zeroday")}
        assert [len(by[s]) for s in by] == [660, 110, 110]
        assert not {r["episode_id"] for r in by["slm"]} & {r["episode_id"] for s in ("test", "zeroday") for r in by[s]}
        for s in ("test", "zeroday"):                        # one window per episode: independent units
            assert len({r["episode_id"] for r in by[s]}) == 110
        t = {s: {b for r in by[s] for b in r["target_buses"]} for s in by}
        assert t["zeroday"] and not t["zeroday"] & (t["slm"] | t["test"])
        for r in rows:
            if r["y_graph"]:
                assert f"Cut-Set: {r['affected_buses']} |" in r["rca_text"]
        # On its own training windows this detector scores 100; new episodes must look like test data.
        assert head["detector_on_slm_episodes"]["det_f1"] < 97.0
        assert arr["z_sub"].shape == (880, 8, 64) and arr["topk_idx"].shape == (880, 8)


def test_conditions_differ_only_in_the_marked_parts(packs):
    head, rows, _ = packs[0]
    row = next(r for r in rows if r["y_graph"])
    p = {c: R.build_prompt(row, head, "SYS", tk, hi) for c, (tk, hi, _) in R.CONDITIONS.items()}
    strip = lambda pre, suf: re.sub(r"PH-STGNN Screening:.*?\n", "", pre + "\0" + suf).replace("Localized Subgraph Anomaly Tokens: \0\n", "\0")
    assert len({strip(*v) for v in p.values()}) == 1
    assert p["zero_shot"] == p["text"]
    for c, (tk, hi, _) in R.CONDITIONS.items():
        full = "".join(p[c])
        assert ("PH-STGNN" in full, "Anomaly Tokens" in full) == (hi, tk)
        for leak in (row["rca_text"], row["scenario"], str(row["target_buses"])):
            assert leak not in full


def test_shuffled_tokens_always_come_from_another_window():
    for n in (2, 3, 110):
        q = R.shuffled_partner(n, 42)
        assert sorted(q) == list(range(n)) and not np.any(q == np.arange(n))


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory, packs):
    """A randomly initialized two-layer Qwen2 with a tokenizer trained on the packs; no download."""
    tf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.train_from_iterator([r["rca_text"] + r["telemetry"] for r in packs[0][1][:80]], trainers.BpeTrainer(
        vocab_size=700, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    d = str(tmp_path_factory.mktemp("m") / "tiny")
    tf.PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>").save_pretrained(d)
    torch.manual_seed(0)
    tf.Qwen2ForCausalLM(tf.Qwen2Config(vocab_size=t.get_vocab_size(), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                                       tie_word_embeddings=False)).save_pretrained(d)
    return d


def _args(model, **kw):
    a = SimpleNamespace(model=model, model_id=model, revision=None, tag="tiny", no_quant=True, hp=dict(R.HP, max_new_tokens=24),
                        gen_batch=4, max_train=0, max_eval=0, latency_windows=1, save_adapters=False, out=None)
    a.__dict__.update(kw)
    return a


def test_batched_generation_equals_single_and_tokens_matter(tiny_model):
    import torch
    r = R.Runner(_args(tiny_model), PACKS[0])
    model = r.load_base().eval()
    r.emb = model.get_input_embeddings()
    torch.manual_seed(1)
    r.projector = r.d.CrossModalProjector(39, 64, 64, target_emb_std=1.0)
    ids = r.idx["test"][:5]                                  # prompts of different length, so left padding is exercised
    batch = r.reports(model, True, True, ids, False)
    r.a.gen_batch = 1
    single = r.reports(model, True, True, ids, False)
    assert [x["gen"] for x in batch] == [x["gen"] for x in single]
    assert len({x["gen"] for x in batch}) > 1
    e = lambda z: r.prompt_embeds(ids[0], True, True, z)
    z = r.graph_tokens(ids[:2]).detach()
    a, b = e(z[0]).detach(), e(z[1]).detach()
    changed = torch.where((a != b).any(1))[0]
    pre = len(r.tok(R.build_prompt(r.rows[ids[0]], r.head, r.d.SLM_SYSTEM_PROMPT, True, True)[0], add_special_tokens=False)["input_ids"])
    assert changed.min() >= pre and changed.max() < pre + 8   # the eight graph slots and nothing else


def test_training_loss_and_decoding_use_the_same_positions(tiny_model):
    """The loss equals the library's own causal loss, and greedy decoding emits what that loss scores as most likely."""
    import torch
    r = R.Runner(_args(tiny_model), PACKS[0])
    model = r.load_base().eval().requires_grad_(False)
    r.emb = model.get_input_embeddings()
    i = r.idx["test"][0]
    p = r.prompt_embeds(i, False, True)
    e, ids = r.embed(r.rows[i]["rca_text"] + "<|im_end|>")
    x, mask = torch.cat([p, e])[None].detach(), torch.ones(1, len(p) + len(e), dtype=torch.long)
    lab = torch.full_like(mask, -100)
    lab[0, len(p):] = ids
    ours = r.d.compute_masked_lm_weighted_loss(model, x, mask, lab, torch.ones(1, x.size(1)))
    assert abs(float(ours) - float(model(inputs_embeds=x, attention_mask=mask, labels=lab).loss)) < 1e-5
    late = torch.roll(lab, 1, 1)                             # control: labels off by one position
    assert abs(float(r.d.compute_masked_lm_weighted_loss(model, x, mask, late, torch.ones(1, x.size(1)))) - float(ours)) > 1e-4
    toks = r.generate(model, [p], 20)[0][0]
    full = torch.cat([p, model.get_input_embeddings()(torch.tensor(toks))])[None]
    top = model(inputs_embeds=full).logits[0, len(p) - 1: -1].argmax(-1).tolist()
    assert len(toks) == 20 and top == toks


def test_run_resumes_and_refuses_mixed_settings(tiny_model, tmp_path):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "rca_v2_run.py"), "--model", tiny_model, "--no-quant", "--seeds", "42",
           "--conditions", "full", "--max-train", "12", "--max-eval", "3", "--latency-windows", "1", "--gen-batch", "3", "--out", str(tmp_path)]
    env = dict(os.environ, OMP_NUM_THREADS="2")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    path = tmp_path / "ieee39_s42_tiny_full.json"
    rec, stamp = json.loads(path.read_text()), path.stat().st_mtime_ns
    assert rec["training"]["microbatches"] == 12 and rec["training"]["optimizer_steps"] == 4 and len(rec["training"]["align_loss"]) == 15
    for key in ("reports", "reports_shuffled_tokens"):
        assert [len(rec[key][s]) for s in ("test", "zeroday")] == [3, 3]
    again = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert again.returncode == 0 and "1 already finished" in again.stdout and path.stat().st_mtime_ns == stamp
    other = subprocess.run([x if x != "12" else "14" for x in cmd], capture_output=True, text=True, env=env)
    assert other.returncode != 0 and "other settings" in other.stderr and path.stat().st_mtime_ns == stamp


def test_smoke_forecasts_the_full_queue(tiny_model, tmp_path):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "rca_v2_run.py"), "--model", tiny_model, "--no-quant", "--smoke",
           "--gen-batch", "4", "--out", str(tmp_path / "runs")]
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2"))
    assert p.returncode == 0, p.stderr[-2000:]
    assert re.search(r"smoke test passed; forecast for the full 15-job queue: \d+\.\d h", p.stdout)
    assert not (tmp_path / "runs").exists() and len(list((tmp_path / "smoke").glob("*.json"))) == 2    # never mixed with results


def test_forecast_counts_training_and_generation():
    job = {"load_s": 60.0, "training": {"train_s": 100.0, "microbatches": 100}, "generation_s": 40.0,
           "reports": {"test": [0] * 16, "zeroday": [0] * 16}}                                # 1 s/batch, 20 s per pass of 16
    a = SimpleNamespace(gen_batch=16)
    assert abs(R.forecast(a, [job], [(42, "hints")]) * 3600 - (60 + 660 + 14 * 20)) < 1e-6
    assert abs(R.forecast(a, [job], [(42, "full")]) * 3600 - (60 + 660 + 28 * 20)) < 1e-6     # plus the shuffled control
    assert abs(R.forecast(a, [job], [(42, "zero_shot")]) * 3600 - (60 + 14 * 20)) < 1e-6
    assert R.forecast(a, [], [(42, "full")]) is None


@pytest.mark.parametrize("item, edit", [
    ("event", lambda t, r: t.replace(r["scenario"], "slow_ramp" if r["scenario"] != "slow_ramp" else "sparse_ac")),
    ("target_f1", lambda t, r: re.sub(r"Target Buses: \[[\d, ]+\]", "Target Buses: [38]", t)),
    ("cutset_f1", lambda t, r: re.sub(r"Cut-Set: \[[\d, ]+\]", "Cut-Set: [38]", t)),
    ("gateway_f1", lambda t, r: re.sub(r"GW-\d+", "GW-99", t)),
    ("sign", lambda t, r: re.sub(r"Bias: ([+-])", lambda k: "Bias: " + "+-"[k[1] == "+"], t)),
])
def test_each_statement_is_scored(epg, packs, item, edit):
    row = next(r for r in packs[0][1] if r["y_graph"] and 38 not in r["affected_buses"])
    good, bad = (field_scores(epg, t, row) for t in (row["rca_text"], edit(row["rca_text"], row)))
    assert all(v == 1.0 for v in good.values())
    assert bad[item] < 1.0 and all(bad[k] == 1.0 for k in good if k not in (item, "accuracy"))
    assert bad["accuracy"] < 1.0 or item == "sign"


def test_missed_attack_and_false_alarm_score_zero(epg, packs):
    atk = next(r for r in packs[0][1] if r["y_graph"])
    ben = next(r for r in packs[0][1] if r["scenario"] == "gen_outage")
    assert field_scores(epg, ben["rca_text"], ben)["accuracy"] == 1.0
    assert field_scores(epg, ben["rca_text"], atk)["accuracy"] == 0.0
    assert field_scores(epg, atk["rca_text"], ben)["accuracy"] == 0.0
    for text in ("", "GW-1 bus 7 voltage", "Abnormal voltage after a generator outage. Mitigation: none."):       # no verdict, no credit
        assert field_scores(epg, text, atk)["accuracy"] == field_scores(epg, text, ben)["accuracy"] == 0.0


def test_controls_use_only_what_the_language_model_gets(epg, packs, sims):
    head, rows, arr = packs[0]
    train, ids = ([i for i, r in enumerate(rows) if r["split"] == s] for s in ("slm", "test"))
    hide = [dict(r) if r["split"] == "slm" else {k: r[k] for k in ("suspects", "topk", "prob")} for r in rows]
    sim = sims[("ieee39", "v2")]
    for texts in (template_reports(epg, sim, head, hide, arr, ids[:20], train), nearest_reports(hide, arr, ids[:20], train)):
        assert len(texts) == 20 and all(t.startswith(("[ALERT", "[NORMAL")) for t in texts)


def test_paired_test_has_the_right_size_and_power():
    rng = np.random.default_rng(0)
    null = [paired_test(rng.choice([-20, 0, 20], 100), i, 10_000)["p"] for i in range(200)]
    assert 0.01 <= np.mean(np.array(null) < 0.05) <= 0.10
    r = paired_test(rng.normal(8, 20, 330), 1)
    assert r["p"] < 1e-3 and r["ci95"][0] > 0
    assert paired_test(np.zeros(10), 1, 10_000)["p"] == 1.0


def test_report_on_known_answers_and_refusals(tmp_path, packs):
    """Eleven episodes per split; the fake "full" run is perfect, "hints" always reports normal operation."""
    import hashlib
    from rca_v2_pack import save_pack
    head, rows, arr = packs[0]
    first = {}
    for i, r in enumerate(rows):
        first.setdefault((r["split"], r["scenario"]), []).append(i)
    keep = [i for (split, _), v in first.items() for i in v[: 6 if split == "slm" else 1]]
    (tmp_path / "packs").mkdir(), (tmp_path / "runs").mkdir()
    pack = tmp_path / "packs" / "ieee39_s42.npz"
    save_pack(pack, head, [rows[i] for i in keep], {k: v[keep] for k, v in arr.items()})
    small = load_pack(pack)[1]
    normal = next(r["rca_text"] for r in small if r["scenario"] == "nominal")

    def fake(cond, text, **job):
        rec = {"job": {"pack_sha256": hashlib.sha256(pack.read_bytes()).hexdigest(), "condition": cond, "max_train": 0, "max_eval": 0, **job},
               "latency": {k: None for k in ("ttft_ms", "report_ms", "tokens_per_report", "power_w")}, "model_commit": "x",
               "reports": {s: [{"row": i, "gen": text(r), "truncated": False} for i, r in enumerate(small) if r["split"] == s]
                           for s in ("test", "zeroday")}}
        (tmp_path / "runs" / f"ieee39_s42_7B_{cond}.json").write_text(json.dumps(rec))
    fake("full", lambda r: r["rca_text"])
    fake("hints", lambda r: normal)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "rca_v2_report.py"), "--packs", str(tmp_path / "packs"),
           "--runs", str(tmp_path / "runs"), "--workers", "2"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    res = json.loads((tmp_path / "summary_7B.json").read_text())
    t = res["table"]["test"]
    assert t["full"]["accuracy"][0] == t["reference"]["accuracy"][0] == 100.0
    # 5 of 11 scenarios are benign: nominal scores 1, the other four 2/3; the six attacks score 0.
    assert abs(t["hints"]["accuracy"][0] - 100 * (1 + 4 * 2 / 3) / 11) < 1e-6
    r = res["tests_accuracy"]["test"]["full - hints"]
    assert abs(r["diff"] - (100 - t["hints"]["accuracy"][0])) < 1e-6 and r["episodes"] == 11 and r["p"] < 0.05
    assert not res["complete"] and "INCOMPLETE: 3 of 5" in (tmp_path / "summary_7B.md").read_text()
    fake("hints", lambda r: normal, pack_sha256="0")
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode != 0 and "was not made from the pack" in p.stderr


def test_committed_summary_follows_from_the_committed_reports(epg, packs):
    """Accuracy and paired differences in summary_7B.json, recomputed from the 15 run files (no power flow needed)."""
    root = os.path.join(ROOT, "experiments", "rca_v2")
    with open(os.path.join(root, "summary_7B.json"), encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["complete"] and not summary["missing_jobs"] and not summary["shortened_jobs"]
    acc = {}
    for head, rows, _ in packs:
        for c in R.CONDITIONS:
            with open(os.path.join(root, "runs", f"ieee39_s{head['seed']}_7B_{c}.json"), encoding="utf-8") as f:
                rec = json.load(f)
            for key, name in (("reports", c), ("reports_shuffled_tokens", "full_shuffled")):
                for split, reports in rec.get(key, {}).items():
                    assert [x["row"] for x in reports] == [i for i, r in enumerate(rows) if r["split"] == split]
                    acc[name, split, head["seed"]] = np.array([100 * field_scores(epg, x["gen"], rows[x["row"]])["accuracy"] for x in reports])
    mean = lambda n, s: np.mean([acc[n, s, k].mean() for k in (42, 43, 44)])
    for split in ("test", "zeroday"):
        for name in [*R.CONDITIONS, "full_shuffled"]:
            assert summary["table"][split][name]["accuracy"][0] == pytest.approx(mean(name, split), abs=1e-9)
        for x, y in (("full", "hints"), ("full", "text"), ("tokens", "text"), ("full", "full_shuffled")):
            t = summary["tests_accuracy"][split][f"{x} - {y}"]
            d = [(acc[x, split, k] - acc[y, split, k]).mean() for k in (42, 43, 44)]
            assert [t["per_seed"][k] for k in ("42", "43", "44")] == pytest.approx(d, abs=1e-9)
    acc["full", "test", 42][0] = 100 - acc["full", "test", 42][0]        # control: one changed report must show
    assert summary["table"]["test"]["full"]["accuracy"][0] != pytest.approx(mean("full", "test"), abs=1e-9)


def test_family_matches_the_registered_plan():
    with open(os.path.join(ROOT, "experiments", "rca_v2", "PLAN.md"), encoding="utf-8") as f:
        plan = f.read()
    listed = re.findall(r"^\d\. `(\w+) - (\w+)`", plan, re.MULTILINE)
    assert tuple(listed) == FAMILY
