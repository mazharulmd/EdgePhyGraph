# ==============================================================================
# CELL 4b: Attack-Manifold Inversion (AMI) — Live-Topology Physics Layer, Net, Loss
# ==============================================================================
#
# A stealthy AC-FDIA cannot be an arbitrary perturbation. To pass the residual test the forged
# telemetry must be  a = h(x + c) - h(x)  for some state bias c, and to stay credible it must
# leave every injection the operator already knows (zero-injection and generator buses Z) intact.
# Eliminating those buses leaves a square map from the bias of the attackable buses F to their
# forged injections, the zero-injection-reduced AC Jacobian under the live Y_bus:
#
#     a_F = S c_F,    S = J_FF - J_FZ J_ZZ^{-1} J_ZF,    c_Z = -J_ZZ^{-1} J_ZF c_F
#
# The network does not have to learn S^{-1}. From telemetry and cyber features it estimates
#     s_hat, sigma   the injections expected without an attack, and how sure it is,
#     g              per-bus log-odds of being forged,
# and AMI computes the Gaussian posterior of c with prior variance  gamma_i = s0^2 exp(g_i):
#
#     d = s_rx - s_hat,   c = Gamma S' (S Gamma S' + Sigma)^{-1} d
#
# g is refined for K unrolled steps with the sparse-Bayesian evidence gradient. The cut-set, the
# magnitudes, the cleaned state and a likelihood ratio for detection are all read off this solve.

AMI_STATE_SCALE = 5e-3        # s0, rad / p.u.: prior scale of the state bias at even odds
AMI_PQ_SCALE = 1e-2           # p.u.: unit of forged injections inside the cut-set energy
AMI_TAIL = 3                  # frames averaged for the state estimate (v2 windows guarantee 3 forged frames)
AMI_LOGIT_RANGE = (-10.0, 6.0)


def attack_footprints(adj: np.ndarray, free: np.ndarray, protected: np.ndarray) -> np.ndarray:
    """
    footprint[f, i] = 1 if forging the state of free bus f must touch telemetry of bus i: the
    protected buses that have to move with f, plus every electrical neighbor of that set.
    """
    n = adj.shape[0]
    out = np.zeros((n, n), dtype=np.float32)
    for f in np.where(free)[0]:
        moved, stack = {int(f)}, [int(f)]
        while stack:
            for v in np.where(adj[stack.pop()] > 0)[0]:
                if protected[v] and int(v) not in moved:
                    moved.add(int(v))
                    stack.append(int(v))
        idx = list(moved)
        out[f, idx] = 1.0
        out[f, (adj[idx] > 0).any(axis=0)] = 1.0
    return out


def build_topology_bank(sim, line_ids=()) -> dict:
    """
    Y_bus, adjacency and edge attributes for the base case and each listed line outage.
    Index 0 is the base case. This is the output of a control-center topology processor:
    breaker status is known at inference time, so held-out lines may be listed too.
    """
    lines = [None] + sorted({int(l) for l in line_ids if l is not None})
    ybus, adj, edge = [sim.Ybus], [sim.phy_adj], [sim.phy_edge_mat]
    for ln in lines[1:]:
        net = copy.deepcopy(sim.clean_net_snapshot)
        net.line.loc[ln, "in_service"] = False
        pp.runpp(net, algorithm="nr", enforce_q_lims=False, check_connectivity=False, init="flat")
        y, g, b = sim._build_aligned_ybus(net)
        a, e = sim._extract_physical_topology(net, g, b)
        ybus.append(y), adj.append(a), edge.append(e)
    free = ~sim.protected_mask
    free[sim.slack_bus] = False
    protected = sim.protected_mask.copy()
    protected[sim.slack_bus] = False
    return {"lines": lines, "index": {ln: i for i, ln in enumerate(lines)}, "Y": np.stack(ybus),
            "adj": np.stack(adj), "edge_mat": np.stack(edge), "free": free, "protected": protected,
            "footprint": np.stack([attack_footprints(a, free, protected) for a in adj])}


class ACManifoldLayer(nn.Module):
    """
    Differentiable AC injection map under a per-sample Y_bus, its Jacobian, and the reduction
    that keeps protected injections unchanged. Real arithmetic only.
    """
    def __init__(self, topo_bank: dict):
        super().__init__()
        idx, mask, _ = neighbor_lists(topo_bank["adj"])
        rows = np.arange(idx.shape[0])[:, None]
        y = topo_bank["Y"][:, rows, idx] * mask
        n = idx.shape[0]
        z, f = np.where(topo_bank["protected"])[0], np.where(topo_bank["free"])[0]
        for name, val in {
            "idx": idx, "g": y.real.astype(np.float32), "b": y.imag.astype(np.float32),
            "g_full": topo_bank["Y"].real.astype(np.float32), "b_full": topo_bank["Y"].imag.astype(np.float32),
            "z2": np.r_[z, z + n], "f2": np.r_[f, f + n],
        }.items():
            self.register_buffer(name, torch.tensor(val), persistent=False)

    def injections(self, vm, va, topo):
        """P, Q [B, N] from V, theta [B, N]; O(E) through the neighbor lists."""
        e, f = vm * torch.cos(va), vm * torch.sin(va)
        g, b = self.g[topo], self.b[topo]
        en, fn = e[:, self.idx], f[:, self.idx]
        i_re, i_im = (g * en - b * fn).sum(-1), (g * fn + b * en).sum(-1)
        return e * i_re + f * i_im, f * i_re - e * i_im

    def jacobian(self, vm, va, topo):
        """d(P, Q) / d(theta, V), shape [B, 2N, 2N]."""
        e, f = vm * torch.cos(va), vm * torch.sin(va)
        g, b = self.g_full[topo], self.b_full[topo]
        re = g * e[:, None] - b * f[:, None]
        im = g * f[:, None] + b * e[:, None]
        s_re = e[..., None] * re + f[..., None] * im                # V_i conj(Y_ij V_j)
        s_im = f[..., None] * re - e[..., None] * im
        p, q = s_re.sum(-1), s_im.sum(-1)
        top = torch.cat([s_im - torch.diag_embed(q), s_re / vm[:, None] + torch.diag_embed(p / vm)], -1)
        bot = torch.cat([-s_re + torch.diag_embed(p), s_im / vm[:, None] + torch.diag_embed(q / vm)], -1)
        return torch.cat([top, bot], 1)

    def reduce(self, jac):
        """Returns S [B, 2F, 2F] and the elimination map M with c_Z = M c_F."""
        rows_z = jac[:, self.z2]
        m = -torch.linalg.solve(rows_z[:, :, self.z2], rows_z[:, :, self.f2])
        rows_f = jac[:, self.f2]
        return rows_f[:, :, self.f2] + rows_f[:, :, self.z2] @ m, m

    def expand(self, c_f, m):
        """(theta, V) bias of the free buses -> (c_v, c_a) [B, N] on all buses."""
        n = self.g_full.shape[-1]
        full = c_f.new_zeros(c_f.shape[0], 2 * n).index_copy(1, self.f2, c_f)
        if m is not None:
            full = full.index_copy(1, self.z2, (m @ c_f.unsqueeze(-1)).squeeze(-1))
        return full[:, n:], full[:, :n]

    def refine(self, vm, va, c_v, c_a, jac, topo):
        """One Newton correction of c_Z: removes the second-order drift of protected injections."""
        n = vm.shape[1]
        p0, q0 = self.injections(vm, va, topo)
        p1, q1 = self.injections(vm - c_v, va - c_a, topo)
        res = torch.cat([p0 - p1, q0 - q1], 1)[:, self.z2]
        dz = torch.linalg.solve(jac[:, self.z2][:, :, self.z2], res.unsqueeze(-1)).squeeze(-1)
        full = torch.cat([c_a, c_v], 1).index_add(1, self.z2, -dz)
        return full[:, n:], full[:, :n]

    def forged(self, vm, va, c_v, c_a, topo):
        """Exact nonlinear forged injections a = h(x_rx) - h(x_rx - c)."""
        p0, q0 = self.injections(vm, va, topo)
        p1, q1 = self.injections(vm - c_v, va - c_a, topo)
        return p0 - p1, q0 - q1


def sparse_bayes_step(s_w, d_w, g):
    """
    Posterior of c for whitened data d_w = S_w c + N(0, I) and prior c_i ~ N(0, s0^2 exp(g_i)).
    s_w [B, 2F, 2F], d_w [B, 2F], g [B, F]; columns of s_w are ordered (theta_F, V_F).
    Returns c [B, 2F], per-bus evidence gradient 2 dL/dg [B, F] and the log-likelihood ratio
    of "attack with this prior" against "no attack" [B].
    """
    root = (AMI_STATE_SCALE * torch.exp(0.5 * torch.cat([g, g], 1))).unsqueeze(1)
    L = s_w * root
    A = L @ L.transpose(1, 2) + torch.eye(s_w.shape[1], device=s_w.device, dtype=s_w.dtype)
    chol = torch.linalg.cholesky(A)
    half = torch.linalg.solve_triangular(chol, torch.cat([d_w.unsqueeze(-1), L], -1), upper=False)
    h_d, h_l = half[..., 0], half[..., 1:]
    u = (h_l * h_d.unsqueeze(-1)).sum(1)                             # c / prior std
    shrink = h_l.pow(2).sum(1)                                       # 1 - posterior / prior variance
    llr = 0.5 * (d_w.pow(2).sum(1) - h_d.pow(2).sum(1)) - torch.log(torch.diagonal(chol, dim1=1, dim2=2)).sum(1)
    n = g.shape[1]
    grad = u.pow(2) - shrink
    return u * root.squeeze(1), grad[:, :n] + grad[:, n:], llr


class AttackManifoldInversionNet(PH_STGNN):
    """
    PH-STGNN encoder on the live topology with an attack-manifold inversion head.

    Drop-in for PH_STGNN (same graph_logit / node_logits / z_sub / topk_* outputs), adding
      state_bias [B, N, 2] (dV, dtheta), forged_pq [B, N, 2], gate_logits [B, N],
      clean_pq / clean_pq_std [B, N, 2] (expected injections without attack), llr [B].

    Ablation flags
      physics_layer=False  same encoder, inputs and supervision, but bias and cut-set come from
                           MLP heads. With readout="fused" only the inversion is removed: the MLP
                           bias still goes through the AC map and the topology-based readout;
      live_topology=False  encoder and physics layer both keep the base-case graph;
      project=False        protected buses are treated like any other bus (no reduction);
      sparse_prior=False   fixed isotropic prior (ridge inversion), no unrolled refinement;
      readout              cut-set logits: "footprint" = union of the live-topology footprints of the
                           forged buses, "energy" = size of (c, a) at the bus, "fused" = both
                           (default), "classifier" = MLP (only without the physics layer).
    """
    def __init__(self, sim, topo_bank: dict, phy_stats: dict, hidden_dim: int = 64, num_heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.10, top_k: int = 8, modality: str = "both",
                 physics_layer: bool = True, live_topology: bool = True, project: bool = True,
                 sparse_prior: bool = True, unroll: int = 3, readout: str = None):
        super().__init__(sim.n_buses, sim.n_cyber_nodes, sim.phy_adj, sim.phy_edge_mat, sim.cyber_adj,
                         sim.bus_to_gw, hidden_dim, num_heads, num_layers, dropout, top_k, modality,
                         use_physics_weights=True, topo_bank=topo_bank)
        self.physics_layer, self.live_topology = physics_layer, live_topology
        self.project, self.sparse_prior, self.unroll = project, sparse_prior, unroll
        self.readout = readout or ("fused" if physics_layer else "classifier")
        bank = topo_bank
        if not project:
            bank = {**topo_bank, "free": topo_bank["free"] | topo_bank["protected"],
                    "protected": np.zeros_like(topo_bank["protected"])}
            bank["footprint"] = np.stack([attack_footprints(a, bank["free"], bank["protected"]) for a in bank["adj"]])
        self.ac = ACManifoldLayer(bank)
        self.register_buffer("free", torch.tensor(bank["free"].astype(np.float32)), persistent=False)
        self.register_buffer("footprint", torch.tensor(bank["footprint"]), persistent=False)
        self.register_buffer("free_idx", torch.tensor(np.where(bank["free"])[0]), persistent=False)
        self.register_buffer("phy_mean", torch.tensor(phy_stats["phy_mean"][:, 0], dtype=torch.float32))
        self.register_buffer("phy_std", torch.tensor(phy_stats["phy_std"][:, 0], dtype=torch.float32))

        in_dim = hidden_dim * 4 + 24
        mlp = lambda out: nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out))
        self.clean_head = mlp(5)                                     # expected P, Q (z-units), log std, prior log-odds
        nn.init.zeros_(self.clean_head[-1].weight)
        with torch.no_grad():
            self.clean_head[-1].bias[:] = torch.tensor([0.0, 0.0, 0.0, 0.0, -3.0])
        if physics_layer:
            self.node_head = None
            self.evidence = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))   # shared by all buses and steps
            self.evidence_gain = nn.Parameter(torch.tensor(0.5))
        else:
            self.node_head = mlp(1) if self.readout == "classifier" else None
            self.bias_head = mlp(2)
        self.cut_slope = nn.Parameter(torch.tensor(1.0))
        self.cut_level = nn.Parameter(torch.tensor(0.0))
        if self.readout == "fused":
            self.energy_slope, self.energy_level = nn.Parameter(torch.tensor(0.0)), nn.Parameter(torch.tensor(1.0))
        self.graph_head = nn.Sequential(nn.Linear(hidden_dim * 3 + 4, hidden_dim), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        nn.init.constant_(self.graph_head[-1].bias, -0.8)

    def _invert(self, vm, va, d, std, g, topo):
        """Unrolled sparse Bayesian inversion on the attackable buses."""
        jac = self.ac.jacobian(vm, va, topo)
        s, m = self.ac.reduce(jac) if self.project else (jac[:, self.ac.f2][:, :, self.ac.f2], None)
        d_f, std_f = (torch.cat([x[:, self.free_idx, 0], x[:, self.free_idx, 1]], 1) for x in (d, std))
        # Confident priors make I + L L' span ~9 decades: solve in float64, keep the network in float32.
        s_w, d_w = (s / std_f.unsqueeze(-1)).double(), (d_f / std_f).double()
        g_f = g[:, self.free_idx].double()
        g_f = g_f if self.sparse_prior else torch.zeros_like(g_f)
        g0, nf = g_f, g_f.shape[1]
        c_f, ev, llr = sparse_bayes_step(s_w, d_w, g_f)
        for _ in range(self.unroll if self.sparse_prior else 0):
            local = torch.log1p(d_w[:, :nf].pow(2) + d_w[:, nf:].pow(2))
            e = torch.sign(ev) * torch.log1p(ev.abs())
            step = self.evidence_gain * e + self.evidence(torch.stack([e, g_f, g0, local], -1).float()).squeeze(-1)
            g_f = (g_f + step).clamp(*AMI_LOGIT_RANGE)
            c_f, ev, llr = sparse_bayes_step(s_w, d_w, g_f)
        c_f32 = c_f.to(vm.dtype)
        c_v, c_a = self.ac.expand(c_f32, m)
        if self.project and len(self.ac.z2):
            c_v, c_a = self.ac.refine(vm, va, c_v, c_a, jac, topo)
        if not self.sparse_prior:                                    # ridge: read the support off the magnitude
            g_f = torch.log(c_f[:, :nf].pow(2) + c_f[:, nf:].pow(2) + 1e-12) - 2 * math.log(AMI_STATE_SCALE)
        return c_v, c_a, g.new_full(g.shape, AMI_LOGIT_RANGE[0]).index_copy(1, self.free_idx, g_f.to(g.dtype)), llr.to(g.dtype)

    def forward(self, x_phy, x_cyber, topo_idx=None) -> dict:
        B = x_phy.size(0)
        if topo_idx is None or not self.live_topology:
            topo_idx = torch.zeros(B, dtype=torch.long, device=x_phy.device)
        h, h_nbr, h_gw, h_c = self.encode(x_phy, x_cyber, topo_idx)

        tail, head = x_phy[:, :, -AMI_TAIL:].mean(2), x_phy[:, :, :AMI_TAIL].mean(2)
        direct = torch.cat([tail, tail - head], -1)
        direct = torch.sign(direct) * torch.log1p(direct.abs())
        feat = torch.cat([h, h - h_nbr, h_gw, h.mean(1, keepdim=True).expand_as(h),
                          direct, direct.mean(1, keepdim=True).expand_as(direct)], -1)
        out = self.clean_head(feat)
        rx = tail * self.phy_std + self.phy_mean                     # received V, theta, P, Q, ...
        clean = self.phy_mean[:, 2:4] + self.phy_std[:, 2:4] * out[..., :2]
        std = self.phy_std[:, 2:4] * torch.exp(out[..., 2:4].clamp(-4.0, 2.0)) + 1e-3
        d = rx[..., 2:4] - clean
        g = out[..., 4].clamp(*AMI_LOGIT_RANGE)

        if self.physics_layer:
            c_v, c_a, gate_logits, llr = self._invert(rx[..., 0], rx[..., 1], d, std, g, topo_idx)
        else:
            gate_logits, llr = g, (d / std).pow(2).sum((1, 2))
            c_v, c_a = (self.bias_head(feat) * torch.sigmoid(g).unsqueeze(-1) * AMI_STATE_SCALE).unbind(-1)
        a_p, a_q = self.ac.forged(rx[..., 0], rx[..., 1], c_v, c_a, topo_idx)
        c, a = torch.stack([c_v, c_a], -1), torch.stack([a_p, a_q], -1)
        log_e = 0.5 * torch.log((a / AMI_PQ_SCALE).pow(2).sum(-1) + (c / AMI_STATE_SCALE).pow(2).sum(-1) + 1e-4)
        if self.readout == "energy":
            node_logits = F.softplus(self.cut_slope) * (log_e - self.cut_level)
        elif self.readout in ("footprint", "fused"):
            # Bus i is in the cut-set unless none of the buses whose footprint covers it is forged (noisy-OR).
            miss = F.logsigmoid(-(F.softplus(self.cut_slope) * gate_logits - self.cut_level)) * self.free
            log_miss = torch.einsum("bf,bfi->bi", miss, self.footprint[topo_idx]).clamp(max=-1e-6)
            node_logits = torch.log(-torch.expm1(log_miss)) - log_miss
            if self.readout == "fused":
                node_logits = node_logits + F.softplus(self.energy_slope) * (log_e - self.energy_level)
        else:
            node_logits = self.node_head(feat).squeeze(-1)
        node_probs = torch.sigmoid(node_logits)

        w = torch.softmax(self.graph_attn(h), dim=1)
        gate = torch.sigmoid(gate_logits)
        anom = (gate.unsqueeze(-1) * h).sum(1) / gate.sum(1, keepdim=True).clamp(min=1e-4)
        stats = torch.stack([torch.sign(llr) * torch.log1p(llr.abs()), gate_logits.max(1).values,
                             log_e.max(1).values, log_e.mean(1)], -1)
        graph_logit = self.graph_head(torch.cat([(w * h).sum(1), anom, h_c.mean(1), stats], -1)).squeeze(-1)

        topk_scores, topk_idx = torch.topk(node_probs, k=self.top_k, dim=1)
        z_sub = h[torch.arange(B, device=h.device).unsqueeze(-1), topk_idx]
        return {"graph_logit": graph_logit, "node_logits": node_logits, "gate_logits": gate_logits,
                "state_bias": c, "forged_pq": a, "rx_state": rx[..., :4], "clean_pq": clean, "clean_pq_std": std,
                "llr": llr, "z_sub": z_sub, "topk_idx": topk_idx, "topk_scores": topk_scores}


def ami_loss(out: dict, batch: dict, model: nn.Module, beta_node: float = 1.5, w_gate: float = 1.5,
             w_nll: float = 0.25, w_bias: float = 1.0, w_inj: float = 1.0) -> tuple:
    """
    L = L_graph + beta L_cutset + w_gate L_support
        + w_nll   Gaussian NLL of the expected injections    (calibrates s_hat and Sigma)
        + w_bias  SmoothL1((c_hat - c) / s0)                 (state-bias recovery)
        + w_inj   SmoothL1(asinh((a_hat - a) / s_a))         (AC consistency of the implied forgery)
    """
    f = model.free_idx
    std_z = model.phy_std[f, 2:4]
    parts = {
        "graph": focal_loss(out["graph_logit"], batch["y_graph"], alpha=0.70),
        "cutset": beta_node * focal_loss(out["node_logits"], batch["y_node"], alpha=0.88),
        "support": w_gate * focal_loss(out["gate_logits"][:, f], batch["y_support"][:, f], alpha=0.88),
    }
    ratio = out["clean_pq_std"][:, f] / std_z
    err = (out["clean_pq"][:, f] - batch["clean_last"][:, f, 2:4]) / std_z
    parts["nll"] = w_nll * (0.5 * (err / ratio).pow(2) + torch.log(ratio)).mean()
    err_c = (out["state_bias"] - batch["state_bias"]) / AMI_STATE_SCALE
    parts["bias"] = w_bias * F.smooth_l1_loss(err_c, torch.zeros_like(err_c))
    err_a = torch.asinh((out["forged_pq"] - batch["forged_pq"]) / AMI_PQ_SCALE)
    parts["inj"] = w_inj * F.smooth_l1_loss(err_a, torch.zeros_like(err_a))
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def stack_windows(samples: list, topo_index: dict) -> dict:
    """Stacks v2 windows into tensors; topo_idx selects each window's live topology."""
    f = lambda k: torch.tensor(np.stack([s[k] for s in samples]), dtype=torch.float32)
    return {"x_phy": f("x_phy_norm"), "x_cyber": f("x_cyber_norm"), "y_node": f("y_node"), "y_support": f("y_support"),
            "state_bias": f("state_bias"), "forged_pq": f("forged_pq"), "clean_last": f("clean_last"),
            "y_graph": torch.tensor([float(s["y_graph"]) for s in samples]),
            "topo_idx": torch.tensor([topo_index.get(s["topo_line"], 0) for s in samples], dtype=torch.long)}


def call_detector(model: nn.Module, batch: dict) -> dict:
    """Uniform call: topology-aware models get topo_idx, published baselines do not."""
    if isinstance(model, AttackManifoldInversionNet):
        return model(batch["x_phy"], batch["x_cyber"], batch["topo_idx"])
    return model(batch["x_phy"], batch["x_cyber"])


def train_ami(model: nn.Module, train_t: dict, val_t: dict, epochs: int = 25, batch_size: int = 64,
              lr: float = 1.5e-3, seed: int = 0, loss_kw: dict = None) -> dict:
    """
    One training loop for AMI and every node/graph-logit baseline: same optimizer, schedule,
    batches and validation criterion (AUC-PR + cut-set average precision). Baselines without
    an inversion head use the detection terms only.
    """
    seed_everything(seed)
    model.to(device)
    val_t = {k: v.to(device) for k, v in val_t.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * math.ceil(len(train_t["y_graph"]) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for ids in torch.randperm(len(train_t["y_graph"])).split(batch_size):
            b = {k: v[ids].to(device) for k, v in train_t.items()}
            out = call_detector(model, b)
            if "state_bias" in out:
                loss, _ = ami_loss(out, b, model, **(loss_kw or {}))
            else:
                loss = focal_loss(out["graph_logit"], b["y_graph"], alpha=0.70) + 1.5 * focal_loss(
                    out["node_logits"], b["y_node"], alpha=0.88)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(ids)
        p = predict_windows(model, val_t)
        score = (average_precision_score(val_t["y_graph"].cpu(), p["graph_prob"])
                 + average_precision_score(val_t["y_node"].cpu().numpy().ravel(), p["node_prob"].ravel()))
        hist.append({"epoch": ep, "loss": tot / len(train_t["y_graph"]), "val_score": float(score)})
        if score > best:
            best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"history": hist, "best_val_score": float(best)}


@torch.no_grad()
def predict_windows(model: nn.Module, data: dict, batch_size: int = 128) -> dict:
    model.eval()
    acc = defaultdict(list)
    for ids in torch.arange(len(data["y_graph"])).split(batch_size):
        out = call_detector(model, {k: v[ids].to(device) for k, v in data.items()})
        acc["graph_prob"].append(torch.sigmoid(out["graph_logit"]).cpu().numpy())
        acc["node_prob"].append(torch.sigmoid(out["node_logits"]).cpu().numpy())
        for k in ("state_bias", "forged_pq", "rx_state", "clean_pq", "clean_pq_std"):
            if k in out:
                acc[k].append(out[k].cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}


print("[Cell 4b Ready] Attack-Manifold Inversion: live-topology AC layer, network, loss and trainer loaded.")
