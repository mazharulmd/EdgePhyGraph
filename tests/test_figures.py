import json
import os
import sys

import pytest

import paper_numbers
import plot_results
import plot_stress

ROOT = paper_numbers.ROOT


def f1_and_targets(e):
    y, hit = [bool(v) for v in e["y_node"]], [p > e["t_node"] for p in e["node_probability"]]
    tp, wrong = sum(a and b for a, b in zip(y, hit)), sum(a != b for a, b in zip(y, hit))
    return 200 * tp / (2 * tp + wrong), all(y[b] for b in e["target_buses"])


def test_example_window_is_consistent_with_the_text():
    with open(os.path.join(ROOT, "experiments", "v2", "example_window.json"), encoding="utf-8") as f:
        e = json.load(f)
    f1, targets_changed = f1_and_targets(e)
    assert abs(f1 - e["f1"]) < 1e-9 and targets_changed and e["rank"] == (e["attacked_windows"] + 1) // 2
    ex = paper_numbers.Results().ex
    assert abs(200 * int(ex("found")) / (int(ex("changed")) + int(ex("found")) + int(ex("false"))) - f1) < 1e-9
    e["y_node"][e["target_buses"][0]] = 0                       # control: a wrong label must be noticed
    assert abs(f1_and_targets(e)[0] - e["f1"]) > 1 and not f1_and_targets(e)[1]


def test_figures_are_drawn_from_the_result_files(tmp_path, monkeypatch):
    v2 = os.path.join(ROOT, "experiments", "v2")
    monkeypatch.setattr(sys, "argv", ["x", "--root", v2, "--out", str(tmp_path)])
    plot_results.main()
    monkeypatch.setattr(sys, "argv", ["x", "--stress", os.path.join(v2, "stress"), "--out", str(tmp_path / "fig_stress.pdf")])
    plot_stress.main()
    names = {"fig_example.pdf", "fig_ablation.pdf", "fig_attacks.pdf", "fig_queries.pdf", "fig_stress.pdf"}
    assert set(os.listdir(tmp_path)) == names and all((tmp_path / n).stat().st_size > 5000 for n in names)
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path / "missing"), "--out", str(tmp_path)])
    with pytest.raises(FileNotFoundError):                       # control: no result files, no figures
        plot_results.main()
