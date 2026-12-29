import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import ROOT


def dense_reference(layer, h, adj, edge_mat):
    """The published O(N^2) attention, kept here as the reference for the neighbor-list version."""
    B, N, D = h.shape
    hs = layer.w_src(h).view(B, N, layer.H, layer.dh).permute(0, 2, 1, 3)
    hd = layer.w_dst(h).view(B, N, layer.H, layer.dh).permute(0, 2, 1, 3)
    pair = hd.unsqueeze(3) + hs.unsqueeze(2)
    if edge_mat is not None:
        pair = pair + layer.w_edge(edge_mat).view(N, N, layer.H, layer.dh).permute(2, 0, 1, 3).unsqueeze(0)
    s = torch.einsum("bhijd,hd->bhij", F.leaky_relu(pair, 0.2), layer.attn_vec)
    if edge_mat is not None:
        s = s + layer.phy_bias(edge_mat).permute(2, 0, 1).unsqueeze(0) + edge_mat[:, :, 2] * layer.y_scale.view(1, -1, 1, 1)
    s = s.masked_fill(~((adj + torch.eye(N)) > 0), -1e9)
    return layer.out_proj(torch.einsum("bhij,bhjd->bhid", torch.softmax(s, -1), hs).permute(0, 2, 1, 3).reshape(B, N, D))


@pytest.mark.parametrize("case", ["ieee39", "ieee118"])
def test_neighbor_list_attention_equals_dense(epg, sims, case):
    sim = sims[(case, "v1")]
    layer = epg.EdgeGATv2(32, 4).eval()
    idx, mask, attr = (torch.tensor(x) for x in epg.neighbor_lists(sim.phy_adj, sim.phy_edge_mat))
    h, adj, em = torch.randn(3, sim.n_buses, 32), torch.tensor(sim.phy_adj), torch.tensor(sim.phy_edge_mat)
    with torch.no_grad():
        ref = dense_reference(layer, h, adj, em)
        assert torch.allclose(layer(h, idx, mask, attr), ref, atol=1e-4, rtol=1e-4)
        cut = mask.clone()
        cut[0, 0, 1] = False                                  # control: one missing edge must show
        assert not torch.allclose(layer(h, idx, cut, attr), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("case", ["ieee39", "ieee118"])
def test_published_checkpoints_load(epg, sims, case):
    path = os.path.join(ROOT, "checkpoints", f"best_ph_stgnn_{case}.pt")
    if os.path.getsize(path) < 10_000:
        pytest.skip("Git LFS pointer only; run `git lfs pull`")
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state.get("state_dict", state))
    cfg = dict(gnn_hidden=128, gnn_heads=4, gnn_layers=2, gnn_dropout=0.15, top_k_nodes=8)
    model = epg.make_model_factory("EdgePhyGraph-SLM (Ours)", sims[(case, "v1")], cfg)
    model.load_state_dict(state)                              # strict
    assert sum(p.numel() for p in model.parameters()) == 733_971


@pytest.fixture(scope="module")
def ami(epg, sim39, bank39, data39):
    splits, stats = data39
    index = {**bank39["index"]}
    lines = sorted({w["topo_line"] for ws in splits.values() for w in ws} - {None})
    bank = epg.build_topology_bank(sim39, lines) if set(lines) - set(index) else bank39
    batch = epg.stack_windows(splits["train"] + splits["zeroday"], bank["index"])
    epg.seed_everything(0)
    return lambda **kw: epg.AttackManifoldInversionNet(sim39, bank, stats, hidden_dim=16, **kw), batch


@pytest.mark.parametrize("kw", [{}, {"physics_layer": False}, {"live_topology": False}, {"project": False},
                                {"sparse_prior": False}, {"modality": "phy_only"},
                                {"physics_layer": False, "readout": "fused"},
                                {"readout": "energy"}, {"readout": "footprint"}])
def test_ami_trains_one_step(epg, ami, kw):
    build, b = ami
    model = build(**kw)
    out = model(b["x_phy"], b["x_cyber"], b["topo_idx"])
    loss, parts = epg.ami_loss(out, b, model)
    loss.backward()
    assert np.isfinite(list(parts.values())).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.clean_head[-1].weight.grad.abs().sum() > 0


def test_protected_injections_do_not_move(ami, bank39):
    """Hard constraint, so it must hold for an untrained network; the ablation must violate it."""
    build, b = ami
    z = torch.tensor(bank39["protected"])
    move = {}
    for name, kw in (("reduced", {}), ("not reduced", {"project": False})):
        m = build(**kw).eval()
        with torch.no_grad():
            m.clean_head[-1].bias[:] = torch.tensor([3.0, 3.0, 0.0, 0.0, 2.0])   # force a large correction
            move[name] = m(b["x_phy"], b["x_cyber"], b["topo_idx"])["forged_pq"][:, z].abs().max().item()
    assert move["reduced"] < 5e-3 < 5e-2 < move["not reduced"]


def test_breaker_status_reaches_the_model(ami):
    build, b = ami
    with torch.no_grad():
        for live in (True, False):
            m = build(live_topology=live).eval()
            a = m(b["x_phy"], b["x_cyber"], torch.zeros_like(b["topo_idx"]))["node_logits"]
            c = m(b["x_phy"], b["x_cyber"], torch.ones_like(b["topo_idx"]))["node_logits"]
            assert torch.equal(a, c) != live


def test_published_training_loop_accepts_v2_windows(epg, sim39, data39):
    """CONFIG["benchmark"] = "v2" feeds notebook cell 06 with these windows."""
    splits, _ = data39
    cfg = dict(gnn_hidden=16, gnn_heads=4, gnn_layers=1, gnn_dropout=0.1, top_k_nodes=8, gnn_lr=1e-3,
               gnn_epochs=1, gnn_batch_size=16, beta_node=1.5)
    val = splits["val"] + splits["test"]
    model, _, hist, tg, tn = epg.train_detector(epg.make_model_factory("EdgePhyGraph-SLM (Ours)", sim39, cfg),
                                                splits["train"], val, cfg)
    r = epg.evaluate_detector(model, splits["zeroday"], threshold=tg, node_threshold=tn)
    assert np.isfinite(hist["train_det"]).all() and 0.0 <= r["Det_F1"] <= 100.0
    bdd = epg.evaluate_wls_bdd_on_received(sim39, splits["test"])
    assert bdd["FAR"] <= 50.0


@pytest.mark.parametrize("name", ["TCN-GCN", "Transformer"])
def test_added_baselines_train_one_step_on_every_input_they_claim(epg, sim39, data39, bank39, name):
    from types import SimpleNamespace
    import train_eval
    ws = SimpleNamespace(epg=epg, sim=sim39)
    net = train_eval.Workspace.build(ws, name, hidden=16)
    t = epg.stack_windows(data39[0]["train"][:8], bank39["index"])
    net.train()
    out = net(t["x_phy"], t["x_cyber"])
    assert out["graph_logit"].shape == (8,) and out["node_logits"].shape == (8, sim39.n_buses)
    loss = epg.focal_loss(out["graph_logit"], t["y_graph"]) + epg.focal_loss(out["node_logits"], t["y_node"])
    loss.backward()
    dead = [n for n, p in net.named_parameters() if p.grad is None or not torch.any(p.grad != 0)]
    assert not dead, dead
    net.eval()                                                # TCN-GCN is a physical-data model, the transformer reads both
    moved = net(t["x_phy"], t["x_cyber"] + 1.0)["node_logits"] - net(t["x_phy"], t["x_cyber"])["node_logits"]
    assert bool(moved.abs().max() > 1e-6) == (name == "Transformer")
