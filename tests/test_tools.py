import json
import os
import shutil
import sys

import numpy as np
import pytest

import build_notebook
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
    run, missing = pe.select_models(None, str(tmp_path), "ieee39", 1)
    assert run == ["WLS-LNR", "AMI w/o inversion"] and missing == ["ARMA-GNN", "PH-STGNN", "AMI"]
    assert pe.select_models(None, None, "ieee39", 1) == (pe.DEFAULT_MODELS, [])     # no weights: cost only
    with pytest.raises(FileNotFoundError, match="AMI"):                             # control: asked for by name
        pe.select_models(["AMI"], str(tmp_path), "ieee39", 1)
