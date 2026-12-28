"""Physics of the simulator and of the differentiable AC layer. Each check has a control that must fail."""
import numpy as np
import pytest
import torch

from conftest import base_state


def kirchhoff_gap(sim):
    vm, va = base_state(sim)
    p, q = sim._bus_injections(sim.net)
    hp, hq = sim.ac_injections(vm, va)
    return max(np.abs(hp - p).max(), np.abs(hq - q).max())


def test_injections_satisfy_kirchhoff(sims):
    assert kirchhoff_gap(sims[("ieee39", "v2")]) < 1e-6
    assert kirchhoff_gap(sims[("ieee118", "v2")]) < 1e-6
    assert kirchhoff_gap(sims[("ieee118", "v1")]) > 0.1      # control: the published shunt bug


@pytest.mark.parametrize("case", ["ieee39", "ieee118"])
def test_v2_attacks_are_stealthy_and_keep_known_injections(epg, sims, case):
    sim, rng = sims[(case, "v2")], np.random.default_rng(0)
    vm, va = base_state(sim)
    p, q = sim._bus_injections(sim.net)
    for mode in sorted(epg.ATTACK_SCENARIOS):
        spec = sim.sample_attack_spec(rng, mode)
        a = sim.compute_ac_stealth_fdia_v2(vm, va, spec, mode, 1.0)
        z = [vm + a["a_vm"], va + a["a_va"], p + a["a_p"], q + a["a_q"]]
        assert sim.wls_lnr(*z)["J"] < 1e-6
        prot = sim.protected_mask
        assert np.abs(np.r_[a["a_p"][prot], a["a_q"][prot]]).max() < 1e-8
        assert np.hypot(a["a_p"], a["a_q"]).max() > 1e-2     # it is an attack at all
        bad = [z[0], z[1], p, q]                             # control: biased state, unmodified injections
        assert sim.wls_lnr(*bad)["J"] > 1.0                  # noise-free, against < 1e-6 above


def test_wls_false_alarm_rate_is_nominal(sims):
    sim, rng = sims[("ieee118", "v2")], np.random.default_rng(1)
    vm, va = base_state(sim)
    p, q = sim._bus_injections(sim.net)
    sg = sim.measurement_sigma(vm, p, q, 35.0)
    far = np.mean([sim.wls_lnr(*(x + rng.normal(0, s) for x, s in zip((vm, va, p, q), sg)))["alarm"] for _ in range(60)])
    assert far < 0.20                                        # alpha = 0.05; the v1 injections give 1.0


def test_lnr_points_at_a_corrupted_measurement(sim39):
    rng = np.random.default_rng(2)
    vm, va = base_state(sim39)
    p, q = sim39._bus_injections(sim39.net)
    sg = sim39.measurement_sigma(vm, p, q, 35.0)
    z = [x + rng.normal(0, s) for x, s in zip((vm, va, p, q), sg)]
    z[2][15] += 40 * sg[2][15]
    out = sim39.wls_lnr(*z)
    assert out["alarm"] and int(np.argmax(out["bus_score"])) == 15


def _layer_error(epg, sim, bank, true_topo, used_topo, seed):
    """Free-bus bias -> protected-bus bias and forged P, Q, against the simulator's own solution."""
    vm, va = base_state(sim)
    rng, layer = np.random.default_rng(seed), epg.ACManifoldLayer(bank).double()
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64)[None]
    topo, f = torch.tensor([used_topo]), np.where(bank["free"])[0]
    err = 0.0
    for mode in sorted(epg.ATTACK_SCENARIOS):
        spec = sim.sample_attack_spec(rng, mode)
        a = sim.compute_ac_stealth_fdia_v2(vm, va, spec, mode, 1.0, Ybus=bank["Y"][true_topo])
        v, th = t(vm + a["a_vm"]), t(va + a["a_va"])
        jac = layer.jacobian(v, th, topo)
        _, m = layer.reduce(jac)
        cv, ca = layer.expand(t(np.r_[a["a_va"][f], a["a_vm"][f]]), m)
        cv, ca = layer.refine(v, th, cv, ca, jac, topo)
        ap, aq = layer.forged(v, th, cv, ca, topo)
        num = max(np.abs(ap[0].numpy() - a["a_p"]).max(), np.abs(aq[0].numpy() - a["a_q"]).max())
        err = max(err, num / np.abs(np.r_[a["a_p"], a["a_q"]]).max(),
                  np.abs(ca[0].numpy() - a["a_va"]).max() / np.abs(a["a_va"]).max())
    return err


def test_layer_reconstructs_simulated_forgery(epg, sim39, bank39):
    for topo in range(len(bank39["lines"])):
        assert _layer_error(epg, sim39, bank39, topo, topo, seed=topo) < 1e-2
    # control: the wrong breaker status must be visible for at least one outage
    assert max(_layer_error(epg, sim39, bank39, t, 0, seed=s) for t in range(1, 5) for s in range(3)) > 5e-2


def test_jacobian_matches_autograd(epg, sim39, bank39):
    layer, topo = epg.ACManifoldLayer(bank39).double(), torch.tensor([1])
    vm, va = (torch.tensor(x)[None] for x in base_state(sim39))
    n = vm.shape[1]
    f = lambda x: torch.cat(layer.injections(x[None, n:], x[None, :n], topo), 1)[0]
    ref = torch.autograd.functional.jacobian(f, torch.cat([va[0], vm[0]]), vectorize=True)
    assert torch.allclose(layer.jacobian(vm, va, topo)[0], ref, atol=1e-5, rtol=1e-6)
    assert not torch.allclose(layer.jacobian(vm, va, torch.tensor([0]))[0], ref, atol=1e-5, rtol=1e-6)   # control


def test_bayes_step_matches_textbook_posterior(epg):
    """Gain form used in the layer against the information form, and against numerical dL/dg."""
    gen = torch.Generator().manual_seed(0)
    n = 6
    s, d = (torch.randn(1, 2 * n, *k, dtype=torch.float64, generator=gen) for k in ((2 * n,), ()))
    g = torch.randn(1, n, dtype=torch.float64, generator=gen) + 12.0            # variances of order one
    c, grad, llr = epg.sparse_bayes_step(s, d, g)
    gam = epg.AMI_STATE_SCALE ** 2 * torch.exp(torch.cat([g, g], 1))[0]
    post = torch.linalg.inv(torch.diag(1 / gam) + s[0].T @ s[0])
    assert torch.allclose(c[0], post @ s[0].T @ d[0], rtol=1e-8)
    zero = torch.distributions.MultivariateNormal(torch.zeros(2 * n, dtype=torch.float64), torch.eye(2 * n, dtype=torch.float64))
    alt = torch.distributions.MultivariateNormal(torch.zeros(2 * n, dtype=torch.float64),
                                                 torch.eye(2 * n, dtype=torch.float64) + s[0] @ torch.diag(gam) @ s[0].T)
    assert torch.allclose(llr[0], alt.log_prob(d[0]) - zero.log_prob(d[0]), rtol=1e-8)
    eps = 1e-6
    for i in range(n):
        up, dn = g.clone(), g.clone()
        up[0, i] += eps
        dn[0, i] -= eps
        num = (epg.sparse_bayes_step(s, d, up)[2] - epg.sparse_bayes_step(s, d, dn)[2]) / (2 * eps)
        assert abs(2 * num.item() - grad[0, i].item()) < 1e-5


def test_inversion_recovers_bias_only_with_the_right_support(epg, sim39, bank39):
    """Noise-free forgery, loads known to 1%: recovery needs the support the evidence selects."""
    layer = epg.ACManifoldLayer(bank39).double()
    vm, va = base_state(sim39)
    p, q = sim39._bus_injections(sim39.net)
    rng, f = np.random.default_rng(5), np.where(bank39["free"])[0]
    good, bad = [], []
    for _ in range(12):
        spec = sim39.sample_attack_spec(rng, "sparse_ac")
        a = sim39.compute_ac_stealth_fdia_v2(vm, va, spec, "sparse_ac", 1.0)
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64)[None]
        s, _ = layer.reduce(layer.jacobian(t(vm + a["a_vm"]), t(va + a["a_va"]), torch.tensor([0])))
        std = t(np.r_[0.01 * np.hypot(p, q)[f], 0.01 * np.hypot(p, q)[f]] + 1e-3)
        d = t(np.r_[a["a_p"][f], a["a_q"][f]])
        true = np.r_[a["a_va"][f], a["a_vm"][f]]
        on = t(np.where(np.isin(f, spec["targets"]), 5.0, -9.0))
        rel = lambda g: float(np.linalg.norm(epg.sparse_bayes_step(s / std[..., None], d / std, g)[0][0].numpy() - true) / np.linalg.norm(true))
        good.append(rel(on)), bad.append(rel(-4.0 - on))
    assert np.median(good) < 0.10 and np.median(bad) > 0.5
