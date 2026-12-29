import json
import os
import shutil
import sys

import numpy as np
import pytest

import build_notebook
import paper_numbers
import stress_v2
import summarize
import train_eval


@pytest.mark.parametrize("cells, name", build_notebook.NOTEBOOKS.items())
def test_notebooks_are_up_to_date(tmp_path, cells, name):
    src = os.path.join(build_notebook.ROOT, "notebooks", cells)
    with open(os.path.join(build_notebook.ROOT, "notebooks", name), encoding="utf-8") as f:
        nb = json.load(f)
    assert nb == json.loads(build_notebook.build(src))
    edited = tmp_path / "cells"                               # control: an edited cell must be noticed
    shutil.copytree(src, edited)
    (edited / "01_intro.md").write_text("changed")
    assert nb != json.loads(build_notebook.build(str(edited)))


def test_threshold_is_f1_optimal():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(float)
    p = np.clip(0.3 * y + rng.random(400) * 0.8, 0, 1)
    f1 = lambda t: train_eval._prf(y > 0.5, p > t)[0]
    assert abs(f1(train_eval.best_threshold(y, p)) - max(f1(t) for t in np.unique(p) - 1e-9)) < 1e-9


def test_cluster_tests_have_power_and_level():
    rng = np.random.default_rng(0)
    assert summarize.sign_flip_p(rng.normal(0.5, 1, 100)) < 0.01
    assert np.mean([summarize.sign_flip_p(rng.normal(0, 1, 40), n=500, seed=i) < 0.05 for i in range(200)]) < 0.12
    d, lo, hi = summarize.bootstrap_f1_diff([[9, 2]] * 50, [[5, 8]] * 50)
    assert lo > 0 and d > 0
    # With groups, the estimate is the difference of the per-seed means printed in the tables.
    a, b, g = rng.integers(1, 9, (60, 2)), rng.integers(1, 9, (60, 2)), np.repeat([42, 43, 44], 20)
    f1 = lambda x: 200 * x[:, 0].sum() / (2 * x[:, 0].sum() + x[:, 1].sum())
    want = np.mean([f1(a[g == s]) - f1(b[g == s]) for s in (42, 43, 44)])
    got, lo, hi = summarize.bootstrap_f1_diff(a, b, groups=g)
    assert abs(got - want) < 1e-9 and lo < got < hi and abs(summarize.bootstrap_f1_diff(a, b)[0] - want) > 1e-6


def test_refuses_to_write_into_published_results(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--data", "none", "--out", os.path.join("results", "full_paper", "new")])
    try:
        train_eval.main()
    except SystemExit as e:
        assert e.code == 2 and "preserved" in capsys.readouterr().err
    else:
        raise AssertionError("not refused")


def test_peak_memory_sees_a_known_allocation():
    import profile_edge
    big = np.ones(200 * 2 ** 17)                              # 200 MB peak before the measurement must not hide it
    del big
    got = profile_edge.peak_working_memory(lambda: np.ones(40 * 2 ** 17).sum())
    if got is not None:
        assert 35 < got < 60
        assert profile_edge.peak_working_memory(lambda: None) < 5   # control


def test_profiler_skips_only_untrained_defaults(tmp_path):
    import profile_edge as pe
    (tmp_path / "ieee39_s1_AMI_wo_inversion.pt").write_bytes(b"")
    run, missing = pe.select_models(None, [str(tmp_path)], "ieee39", 1)
    assert run == ["WLS-LNR", "AMI w/o inversion"] and missing == ["ARMA-GNN", "PH-STGNN", "AMI"]
    assert pe.select_models(None, None, "ieee39", 1) == (pe.DEFAULT_MODELS, [])     # no weights: cost only
    with pytest.raises(FileNotFoundError, match="AMI"):                             # control: asked for by name
        pe.select_models(["AMI"], [str(tmp_path)], "ieee39", 1)
    tuned = tmp_path / "baselines"                                                  # a tuned run replaces the default one
    tuned.mkdir()
    for d in (tmp_path, tuned):
        (d / "ieee39_s1_PH-STGNN.pt").write_bytes(b"")
    path = lambda name: os.path.dirname(pe.record_path([str(tmp_path), str(tuned)], "ieee39", 1, name, ".pt"))
    assert path("PH-STGNN") == str(tuned) and path("AMI w/o inversion") == str(tmp_path)


def test_alarm_after_k_windows():
    from types import SimpleNamespace
    ws = SimpleNamespace(splits={"test": [{"episode_id": e, "y_graph": y} for e, ys in
                                          (("a", [0, 0, 0, 0]), ("b", [0, 0, 0, 0]), ("c", [0, 1, 1, 1])) for y in ys]})
    det = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1], bool)
    r = stress_v2.operating(ws, "test", det)
    assert r["k1"]["benign_with_alarm"] == 100 and r["k2"]["benign_with_alarm"] == 50 and r["k3"]["benign_with_alarm"] == 0
    assert r["k1"]["caught_by_window"][:2] == [0, 100] and r["k2"]["caught_by_window"][:3] == [0, 0, 100]
    assert r["k3"]["attacks_caught"] == 0


@pytest.mark.parametrize("edit, reason", [
    (lambda t: t, None),
    (lambda t: t.replace("gain of 3.1 points", "gain of 3.2 points"), "not found"),
    (lambda t: t.replace("reaches 77.0", "drops to 77.0"), "not found")])
def test_paper_number_check_can_fail(edit, reason):
    from types import SimpleNamespace
    res = SimpleNamespace(loc=lambda: "77.0", gain=lambda: "3.1", positive=lambda: True)
    tex, src = paper_numbers.fill("The detector reaches @@loc()@@\\%, a gain of @@gain()@@ points. @@!positive()@@", res)
    assert tex == "The detector reaches 77.0\\%, a gain of 3.1 points."
    bad = paper_numbers.check(edit(tex), src, res)
    assert (not bad) if reason is None else (bad and all(reason in b for b in bad))
    if reason is None:                                        # changed results fail without any edit
        assert len(paper_numbers.check(tex, src, SimpleNamespace(loc=lambda: "76.9", gain=res.gain, positive=lambda: False))) == 2


def test_baseline_settings_are_the_best_ones_tried():
    with open(os.path.join(build_notebook.ROOT, "experiments", "v2", "tuning.json")) as f:
        tuned = json.load(f)["models"]
    score = lambda r: r["det_auc_pr"] + r["loc_f1"]
    assert {m: max((score(r), (r["hidden"], r["lr"])) for r in v["tried"])[1] for m, v in tuned.items()} == train_eval.TUNED
    assert all(len(v["tried"]) == 4 for v in tuned.values()) and "AMI" not in tuned


def test_overleaf_zip_holds_the_current_paper():
    import re
    import zipfile
    paper = os.path.join(build_notebook.ROOT, "paper")
    read = lambda p: open(os.path.join(paper, p), "rb").read()
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", read("main.tex").decode())
    with zipfile.ZipFile(os.path.join(paper, "EdgePhyGraph_SLM_Overleaf.zip")) as z:
        assert set(z.namelist()) == {"main.tex", "references.bib", *figures} and figures
        assert all(z.read(n) == read(n) for n in z.namelist())


def test_paper_agrees_with_the_result_files(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["paper_numbers.py"])
    with pytest.raises(SystemExit) as e:
        paper_numbers.main()
    assert e.value.code == 0, capsys.readouterr().out


