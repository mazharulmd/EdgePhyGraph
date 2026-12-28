"""The strict RCA audit must reject what the published PCS cannot see."""
import re

import pytest


@pytest.fixture(scope="module")
def attack(epg, sims):
    sim = sims[("ieee39", "v1")]
    ep = sim.run_episode(45, "sparse_ac", sim.attack_targets["sparse_ac"], rep_idx=0, ep_seed=3)
    return sim, next(w for w in epg.build_window_samples(sim, ep, 15, 6, 0, "test") if w["y_graph"] == 1)


def test_reference_report_passes(epg, attack):
    sim, w = attack
    assert epg.audit_rca_strict(w["rca_text"], w, sim)["PCS_strict"] == 100.0


@pytest.mark.parametrize("item, edit", [
    ("S_sign", lambda t: re.sub(r"Bias: ([+-])", lambda k: "Bias: " + "+-"[k[1] == "+"], t)),
    ("S_action", lambda t: re.sub(r"Mitigation:.*", "Mitigation: Open every breaker and trip all generators.", t)),
    ("S_action", lambda t: re.sub(r"Isolate GW-\d+", "Isolate GW-99", t)),
    ("S_target", lambda t: re.sub(r"Target Buses: \[[\d, ]+\]", "Target Buses: [20, 21]", t)),
    ("S_class", lambda t: t.replace("sparse_ac", "slow_ramp")),
])
def test_wrong_reports_fail_for_the_right_reason(epg, attack, item, edit):
    sim, w = attack
    bad = edit(w["rca_text"])
    assert bad != w["rca_text"]
    r = epg.audit_rca_strict(bad, w, sim)
    assert r[item] == 0.0 and r["PCS_strict"] == 0.0
    assert all(v == 100.0 for k, v in r.items() if k not in (item, "PCS_strict"))


def test_power_sampler_reads_during_the_block(epg):
    import time
    level = [10.0]
    with epg.PowerSampler(lambda: level[0], period_s=0.002) as p:
        level[0] = 90.0
        time.sleep(0.05)
        level[0] = 10.0
    assert p.mean_w > 70.0                                    # before/after sampling would report 10 W
