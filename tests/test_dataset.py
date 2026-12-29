"""Leakage and determinism of benchmark v2, with the published v1 generator as failing control."""
import numpy as np


def test_heldout_pools_are_disjoint(epg, sims):
    for case in ("ieee39", "ieee118"):
        s = sims[(case, "v2")]
        assert not set(s.train_target_pool) & set(s.heldout_target_pool)
        assert not set(s.train_n1_lines) & set(s.heldout_n1_lines)
    assert epg.CyberPhysicalGridSimulator("ieee39", 35.0, 43, benchmark="v2").heldout_target_pool != \
        sims[("ieee39", "v2")].heldout_target_pool


def test_zero_day_split_uses_only_heldout_targets_and_lines(windows39, sim39):
    for w in windows39[2]:
        pool = sim39.heldout_target_pool if w["split"] == "zeroday" else sim39.train_target_pool
        lines = sim39.heldout_n1_lines if w["split"] == "zeroday" else sim39.train_n1_lines
        assert set(w["target_buses"]) <= set(pool)
        assert w["topo_line"] is None or w["topo_line"] in lines


def test_no_attack_marker_on_the_wire(epg, windows39, sims):
    assert max(np.abs(w["x_cyber"][..., 4]).max() for w in windows39[2]) == 0.0
    v1 = sims[("ieee39", "v1")]                               # control: v1 pads attacked frames
    ep = v1.run_episode(45, "sparse_ac", v1.attack_targets["sparse_ac"], rep_idx=0, ep_seed=1)
    assert max(np.abs(w["x_cyber"][..., 4]).max() for w in epg.build_window_samples(v1, ep, 15, 6, 0, "train")) > 0


def test_labels_match_the_forgery(windows39):
    n = 0
    for w in windows39[2]:
        forged = np.abs(w["state_bias"]).max() > 0
        assert forged == bool(w["y_graph"])
        assert set(np.where(w["y_support"])[0]) <= set(np.where(w["y_node"])[0])
        n += forged
    assert n > 0


def test_episode_is_deterministic(epg, windows39, sim39):
    cfg, jobs, ws = windows39
    again = epg.run_episode_job_v2(sim39, jobs[3], cfg)
    first = [w for w in ws if w["episode_id"] == again[0]["episode_id"]]
    assert len(first) == len(again)
    assert all(np.array_equal(a["x_phy"], b["x_phy"]) and np.array_equal(a["x_cyber"], b["x_cyber"]) for a, b in zip(first, again))


def test_scaler_ignores_evaluation_and_attacked_windows(epg, windows39):
    def stats(edit):
        sp = {k: [dict(w) for w in windows39[2] if w["split"] == k] for k in ("train", "val", "test", "zeroday")}
        edit(sp)
        return epg.fit_and_apply_scaler(sp)["phy_mean"]
    base = stats(lambda sp: None)

    def corrupt(split, label):
        def f(sp):
            for w in sp[split]:
                if w["y_graph"] == label:
                    w["x_phy"] = w["x_phy"] + 100.0
        return f
    assert np.array_equal(base, stats(corrupt("test", 0)))
    assert np.array_equal(base, stats(corrupt("train", 1)))
    assert not np.array_equal(base, stats(corrupt("train", 0)))   # control


def test_stress_options_change_only_what_they_name(epg, windows39, sim39):
    cfg, jobs, _ = windows39
    job = next(j for j in jobs if j["scenario"] == "sparse_ac")
    run = lambda **kw: epg.run_episode_job_v2(sim39, job, cfg, **kw)
    size = lambda ws: max(float(np.hypot(*w["forged_pq"].T).max()) for w in ws if w["y_graph"])
    base, small, large = run(), run(attack_size=0.05), run(attack_size=0.50)
    assert size(small) < size(base) < size(large) * 1.001
    assert 5 < size(large) / size(small) < 20                  # about proportional
    assert [w["target_buses"] for w in small] == [w["target_buses"] for w in base]
    assert np.array_equal(base[0]["x_phy"], run(load_diversity=0.08)[0]["x_phy"])      # the default, written out
    assert not np.array_equal(base[0]["x_phy"], run(load_diversity=0.16)[0]["x_phy"])
