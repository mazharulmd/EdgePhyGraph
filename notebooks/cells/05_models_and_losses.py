# ==============================================================================
# CELL 4: Stage 3 — PH-STGNN, Cross-Modal Projectors, Losses & SOTA Baselines
# ==============================================================================

class MultiModalGridDataset(Dataset):
    def __init__(self, samples: list, obs_mask: np.ndarray = None):
        self.samples = samples
        self.obs_mask = obs_mask  # Optional [N_bus] binary mask for partial PMU observability

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        xp = s["x_phy_norm"]
        if self.obs_mask is not None:
            xp = xp * self.obs_mask[:, None, None]
        return {
            "x_phy": torch.tensor(xp, dtype=torch.float32),
            "x_cyber": torch.tensor(s["x_cyber_norm"], dtype=torch.float32),
            "y_graph": torch.tensor(s["y_graph"], dtype=torch.float32),
            "y_node": torch.tensor(s["y_node"], dtype=torch.float32),
            "summary_text": s["summary_text"],
            "rca_text": s["rca_text"],
            "scenario": s["scenario"],
            "sample_idx": idx,
        }


# ------------------------------------------------------------------------------
# Loss Functions (Eq. 9-12 in Manuscript)
# ------------------------------------------------------------------------------
def focal_loss(logits: torch.Tensor, targets: torch.Tensor,
               gamma: float = 2.0, alpha: float = 0.75) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = torch.exp(-bce)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return torch.mean(alpha_t * ((1.0 - p_t) ** gamma) * bce)


def supcon_graph_text_loss(graph_emb: torch.Tensor, text_emb: torch.Tensor,
                           labels_list: list = None, temperature: float = 0.15) -> torch.Tensor:
    """
    De-duplicated symmetric InfoNCE / Supervised Contrastive alignment (L_align).
    Treats windows sharing the exact same diagnostic summary (e.g., multiple 'nominal'
    or same-scenario windows in a batch) as positives rather than false negatives,
    combined with a direct cosine-similarity anchor to prevent embedding collapse.
    """
    B = graph_emb.size(0)
    if B < 2:
        return torch.tensor(0.0, device=graph_emb.device)
    g = F.normalize(graph_emb.float(), dim=-1)
    t = F.normalize(text_emb.float(), dim=-1)
    sim = torch.matmul(g, t.t()) / temperature  # [B, B]

    if labels_list is None:
        pos_mask = torch.eye(B, device=graph_emb.device)
    else:
        pos_mask = torch.tensor(
            [[1.0 if labels_list[i] == labels_list[j] else 0.0 for j in range(B)] for i in range(B)],
            dtype=torch.float32,
            device=graph_emb.device,
        )

    pos_g2t = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pos_t2g = pos_mask.t() / pos_mask.t().sum(dim=1, keepdim=True).clamp(min=1.0)
    l_g2t = -(pos_g2t * F.log_softmax(sim, dim=1)).sum(dim=1).mean()
    l_t2g = -(pos_t2g * F.log_softmax(sim.t(), dim=1)).sum(dim=1).mean()
    l_cos = (1.0 - (g * t).sum(dim=-1)).mean()
    return 0.5 * (l_g2t + l_t2g) + 0.5 * l_cos


def entity_weighted_causal_ce(logits: torch.Tensor, labels: torch.Tensor,
                              weights: torch.Tensor) -> torch.Tensor:
    """
    Entity-weighted autoregressive cross-entropy (L_RCA, Eq. 12).
    Assigns w_l = entity_token_weight on factual tokens (bus/line/gateway IDs,
    digits, attack labels) and w_l = 1.0 elsewhere; ignores label == -100.
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous()

    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)

    valid = (shift_labels != -100).float()
    eff_w = shift_weights.float() * valid
    return (per_tok * eff_w).sum() / eff_w.sum().clamp(min=1.0)


def compute_masked_lm_weighted_loss(model, pad_e: torch.Tensor, pad_m: torch.Tensor,
                                    pad_l: torch.Tensor, pad_w: torch.Tensor) -> torch.Tensor:
    """
    Memory-efficient entity-weighted causal CE (L_RCA).
    Applies lm_head ONLY to valid target positions (label != -100), avoiding
    materializing [B, L, 152064] fp32 logits for prompt & padding tokens (~15-30x
    lower logit VRAM on Qwen2.5's 152k vocabulary).
    """
    shift_labels = pad_l[:, 1:]
    shift_weights = pad_w[:, 1:]
    valid_mask = shift_labels != -100
    if not torch.any(valid_mask):
        return pad_e.sum() * 0.0

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None

    if backbone is not None and lm_head is not None:
        try:
            out_h = backbone(inputs_embeds=pad_e, attention_mask=pad_m, use_cache=False)
            h_valid = out_h.last_hidden_state[:, :-1, :][valid_mask]
            head_dtype = next(lm_head.parameters()).dtype
            logits_valid = lm_head(h_valid.to(head_dtype)).float()
        except Exception:
            out_lm = model(inputs_embeds=pad_e, attention_mask=pad_m, use_cache=False)
            logits_valid = out_lm.logits[:, :-1, :][valid_mask].float()
    else:
        out_lm = model(inputs_embeds=pad_e, attention_mask=pad_m, use_cache=False)
        logits_valid = out_lm.logits[:, :-1, :][valid_mask].float()

    y_valid = shift_labels[valid_mask]
    w_valid = shift_weights[valid_mask].float()
    per_tok = F.cross_entropy(logits_valid, y_valid, reduction="none")
    return (per_tok * w_valid).sum() / w_valid.sum().clamp(min=1.0)


# ------------------------------------------------------------------------------
# Shared Building Blocks
# ------------------------------------------------------------------------------
class TemporalTCNEncoder(nn.Module):
    """2-layer dilated 1D-TCN with concatenated avg+max temporal pooling."""
    def __init__(self, in_channels: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, W, C]
        B, N, W, C = x.shape
        h = x.reshape(B * N, W, C).transpose(1, 2)
        h = F.gelu(self.conv1(h))
        h = self.drop(h)
        h = F.gelu(self.conv2(h))
        h_avg = h.mean(dim=-1)
        h_max = h.max(dim=-1).values
        out = self.proj(torch.cat([h_avg, h_max], dim=-1)).reshape(B, N, -1)
        return self.norm(out)


def neighbor_lists(adj: np.ndarray, edge_mat: np.ndarray = None):
    """
    Padded neighbor lists (self first) of one [N, N] or several [T, N, N] adjacencies.
    Returns idx [N, D], mask [T, N, D], attr [T, N, D, E]; D = 1 + max degree of the union graph.
    """
    adj = np.asarray(adj)
    adj_t = adj[None] if adj.ndim == 2 else adj
    N = adj_t.shape[-1]
    union = (adj_t > 0).any(axis=0)
    np.fill_diagonal(union, False)
    nbrs = [[i] + np.where(union[i])[0].tolist() for i in range(N)]
    D = max(len(x) for x in nbrs)
    idx = np.array([x + [i] * (D - len(x)) for i, x in enumerate(nbrs)], dtype=np.int64)
    real = np.array([[True] * len(x) + [False] * (D - len(x)) for x in nbrs])
    rows = np.arange(N)[:, None]
    mask = (adj_t[:, rows, idx] > 0) & real[None]
    mask[:, :, 0] = True   # self-loop keeps the softmax defined on isolated nodes
    attr = None
    if edge_mat is not None:
        em = np.asarray(edge_mat)
        em = em[None] if em.ndim == 3 else em
        attr = (em[:, rows, idx] * mask[..., None]).astype(np.float32)
    return idx, mask, attr


class EdgeGATv2(nn.Module):
    """
    Multi-head edge-conditioned GATv2 (Brody et al., ICLR 2022) on padded neighbor lists.

    Cost is O(B * H * N * D) with D = 1 + max degree, instead of the O(B * H * N^2) of the
    earlier dense implementation; parameters and outputs are unchanged, so published
    checkpoints load as they are (tests/test_models.py checks both). Neighbor masks and
    edge attributes may differ per sample, which is how N-1 topologies reach the model.
    """
    def __init__(self, hidden_dim: int, num_heads: int = 4, edge_dim: int = 4,
                 dropout: float = 0.15, use_physics_weights: bool = True):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.H = num_heads
        self.dh = hidden_dim // num_heads
        self.use_physics_weights = use_physics_weights

        self.w_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, hidden_dim, bias=False) if edge_dim > 0 else None
        self.attn_vec = nn.Parameter(torch.empty(num_heads, self.dh))
        nn.init.xavier_uniform_(self.attn_vec.unsqueeze(-1))

        if use_physics_weights and edge_dim > 0:
            self.phy_bias = nn.Sequential(
                nn.Linear(edge_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, num_heads),
            )
            self.y_scale = nn.Parameter(torch.full((num_heads,), 0.25))
        else:
            self.phy_bias = None
            self.y_scale = None

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor,
                edge_attr: torch.Tensor = None) -> torch.Tensor:
        # h: [B, N, D]; nbr_idx: [N, K]; nbr_mask: [B|1, N, K]; edge_attr: [B|1, N, K, E] or None
        B, N, D = h.shape
        K = nbr_idx.shape[1]
        src = self.w_src(h)[:, nbr_idx].view(B, N, K, self.H, self.dh)      # messages h_j
        pair = self.w_dst(h).view(B, N, 1, self.H, self.dh) + src

        # GATv2 dynamic attention: a^T LeakyReLU(W_dst h_i + W_src h_j + W_e e_ij)
        if self.w_edge is not None and edge_attr is not None and self.use_physics_weights:
            pair = pair + self.w_edge(edge_attr).view(-1, N, K, self.H, self.dh)
        scores = (F.leaky_relu(pair, 0.2) * self.attn_vec).sum(dim=-1)      # [B, N, K, H]
        if self.phy_bias is not None and edge_attr is not None:
            # Additive admittance structural bias preserves full gradient flow vs multiplicative gating
            scores = scores + self.phy_bias(edge_attr) + edge_attr[..., 2:3] * self.y_scale

        scores = scores.masked_fill(~nbr_mask.unsqueeze(-1), -1e9)
        alpha = self.drop(torch.softmax(scores, dim=2))
        agg = (alpha.unsqueeze(-1) * src).sum(dim=2).reshape(B, N, D)
        return self.out_proj(agg)


class PhysicsWeightedHeteroBlock(nn.Module):
    """
    One heterogeneous spatio-temporal layer fusing:
      1) Physical transmission graph (E_phy) via EdgeGATv2
      2) Hierarchical cyber graph (GW <-> PDC <-> WAN Router, E_cyber) via GATv2
      3) Bidirectional cross-layer bipartite edges (E_cross)
    """
    def __init__(self, hidden_dim: int, num_heads: int = 4, edge_dim: int = 4,
                 dropout: float = 0.15, use_physics_weights: bool = True,
                 enable_cross_layer: bool = True):
        super().__init__()
        self.enable_cross_layer = enable_cross_layer
        self.phy_gat = EdgeGATv2(hidden_dim, num_heads, edge_dim, dropout, use_physics_weights)
        self.cyb_gat = EdgeGATv2(hidden_dim, num_heads, edge_dim=0, dropout=dropout, use_physics_weights=False)

        self.w_p_self = nn.Linear(hidden_dim, hidden_dim)
        self.w_c_self = nn.Linear(hidden_dim, hidden_dim)
        self.w_c2p = nn.Linear(hidden_dim, hidden_dim)
        self.w_p2c = nn.Linear(hidden_dim, hidden_dim)
        self.gate_c2p = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gate_p2c = nn.Linear(hidden_dim * 2, hidden_dim)

        self.norm_p = nn.LayerNorm(hidden_dim)
        self.norm_c = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_phy, h_cyb, phy_nbrs, cyb_nbrs, b2c_mat):
        # phy_nbrs: (idx, mask, edge_attr); cyb_nbrs: (idx, mask)
        # b2c_mat: [N_bus, N_cyber] (1 where bus is monitored by gateway g)
        msg_p = self.phy_gat(h_phy, *phy_nbrs)
        msg_c = self.cyb_gat(h_cyb, *cyb_nbrs)

        if self.enable_cross_layer:
            raw_c2p = torch.matmul(b2c_mat, self.w_c2p(h_cyb))
            g_c2p = torch.sigmoid(self.gate_c2p(torch.cat([h_phy, raw_c2p], dim=-1)))
            msg_c2p = g_c2p * raw_c2p

            c2b = b2c_mat.t()
            c2b_norm = c2b / c2b.sum(dim=-1, keepdim=True).clamp(min=1.0)
            raw_p2c = torch.matmul(c2b_norm, self.w_p2c(h_phy))
            g_p2c = torch.sigmoid(self.gate_p2c(torch.cat([h_cyb, raw_p2c], dim=-1)))
            msg_p2c = g_p2c * raw_p2c
        else:
            msg_c2p = 0.0
            msg_p2c = 0.0

        h_p_next = self.norm_p(h_phy + self.drop(F.gelu(self.w_p_self(h_phy) + msg_p + msg_c2p)))
        h_c_next = self.norm_c(h_cyb + self.drop(F.gelu(self.w_c_self(h_cyb) + msg_c + msg_p2c)))
        return h_p_next, h_c_next


# ------------------------------------------------------------------------------
# Proposed Model: PH-STGNN (Stage 3 of EdgePhyGraph-SLM)
# ------------------------------------------------------------------------------
class PH_STGNN(nn.Module):
    """
    Physics-Weighted Heterogeneous Spatio-Temporal GNN with Top-K Subgraph Extraction.
    Supports ablation flags:
      - modality: "both" | "phy_only" | "cyber_only"
      - use_physics_weights: True | False
      - use_topk: True | False (False -> whole-graph mean pool replicated K times)

    By default the graph is frozen at the base topology, as in the published runs. Passing
    topo_bank=build_topology_bank(sim, lines) and per-sample topo_idx to forward() makes the
    adjacency and admittance features follow the breaker status of each window.
    """
    def __init__(self, n_bus: int, n_cyber: int, phy_adj: np.ndarray, phy_edge_mat: np.ndarray,
                 cyb_adj: np.ndarray, bus_to_gw: np.ndarray, hidden_dim: int = 128,
                 num_heads: int = 4, num_layers: int = 3, dropout: float = 0.15,
                 top_k: int = 8, modality: str = "both", use_physics_weights: bool = True,
                 use_topk: bool = True, topo_bank: dict = None):
        super().__init__()
        self.n_bus = n_bus
        self.n_cyber = n_cyber
        self.hidden_dim = hidden_dim
        self.top_k = min(top_k, n_bus)
        self.modality = modality
        self.use_topk = use_topk

        self.tcn_phy = TemporalTCNEncoder(6, hidden_dim, dropout=dropout * 0.5)
        self.tcn_cyb = TemporalTCNEncoder(8, hidden_dim, dropout=dropout * 0.5)

        enable_cross = (modality == "both")
        self.layers = nn.ModuleList([
            PhysicsWeightedHeteroBlock(
                hidden_dim, num_heads=num_heads, edge_dim=4,
                dropout=dropout, use_physics_weights=use_physics_weights,
                enable_cross_layer=enable_cross,
            )
            for _ in range(num_layers)
        ])

        # Node head fuses [h_v, h_v - h_nbr_mean, h_gw(v)] for sharp local-contrast cut-set localization
        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.graph_attn = nn.Linear(hidden_dim, 1)
        self.graph_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Prior-probability bias initialization (Lin et al., Focal Loss)
        nn.init.constant_(self.graph_head[-1].bias, -0.8)
        nn.init.constant_(self.node_head[-1].bias, -2.0)

        # Standardize edge attributes with base-topology statistics
        e_mat = phy_edge_mat.astype(np.float32).copy()
        nz = phy_adj > 0
        em, es = np.zeros(4, np.float32), np.ones(4, np.float32)
        if np.any(nz):
            em = e_mat[nz].mean(axis=0)
            es = e_mat[nz].std(axis=0) + 1e-6
            e_mat[nz] = (e_mat[nz] - em) / es

        self.register_buffer("phy_adj", torch.tensor(phy_adj, dtype=torch.float32))
        self.register_buffer("phy_edge_mat", torch.tensor(e_mat, dtype=torch.float32))
        self.register_buffer("cyb_adj", torch.tensor(cyb_adj, dtype=torch.float32))

        b2c = torch.zeros((n_bus, n_cyber), dtype=torch.float32)
        for b_i, g_i in enumerate(bus_to_gw):
            b2c[b_i, int(g_i)] = 1.0
        self.register_buffer("b2c_mat", b2c)

        # Neighbor lists are derived data: not saved, so published checkpoints still load strictly.
        adj_t, edge_t = phy_adj[None], e_mat[None]
        if topo_bank is not None:
            adj_t = topo_bank["adj"]
            edge_t = np.where(adj_t[..., None] > 0, (topo_bank["edge_mat"] - em) / es, 0.0)
        for name, val in zip(("nbr_idx", "nbr_mask", "nbr_attr"), neighbor_lists(adj_t, edge_t)):
            self.register_buffer(name, torch.tensor(val), persistent=False)
        for name, val in zip(("cyb_idx", "cyb_mask"), neighbor_lists(cyb_adj)):
            self.register_buffer(name, torch.tensor(val), persistent=False)

    def encode(self, x_phy: torch.Tensor, x_cyber: torch.Tensor, topo_idx: torch.Tensor = None):
        """Returns bus embeddings, their live-neighborhood mean, gateway context and cyber embeddings."""
        B = x_phy.size(0)
        t = topo_idx if topo_idx is not None else torch.zeros(1, dtype=torch.long, device=x_phy.device)
        mask, attr = self.nbr_mask[t], self.nbr_attr[t]
        if self.modality in ("both", "phy_only"):
            h_p = self.tcn_phy(x_phy)
        else:
            h_p = torch.zeros((B, self.n_bus, self.hidden_dim), device=x_phy.device)

        if self.modality in ("both", "cyber_only"):
            h_c = self.tcn_cyb(x_cyber)
        else:
            h_c = torch.zeros((B, self.n_cyber, self.hidden_dim), device=x_cyber.device)

        for layer in self.layers:
            h_p, h_c = layer(h_p, h_c, (self.nbr_idx, mask, attr), (self.cyb_idx, self.cyb_mask), self.b2c_mat)

        h_gw_bc = torch.matmul(self.b2c_mat, h_c)
        if self.modality == "cyber_only":
            h_p_for_loc = h_gw_bc
        else:
            h_p_for_loc = h_p

        # Local Laplacian contrast against electrically connected physical neighbors
        w = mask[:, :, 1:].to(h_p_for_loc.dtype)
        h_nbr = (h_p_for_loc[:, self.nbr_idx[:, 1:]] * w.unsqueeze(-1)).sum(dim=2) / w.sum(-1, keepdim=True).clamp(min=1.0)
        return h_p_for_loc, h_nbr, h_gw_bc, h_c

    def forward(self, x_phy: torch.Tensor, x_cyber: torch.Tensor, topo_idx: torch.Tensor = None) -> dict:
        B = x_phy.size(0)
        h_p_for_loc, h_nbr, h_gw_bc, h_c = self.encode(x_phy, x_cyber, topo_idx)
        node_feat = torch.cat([h_p_for_loc, h_p_for_loc - h_nbr, h_gw_bc], dim=-1)
        node_logits = self.node_head(node_feat).squeeze(-1)  # [B, N_bus]
        node_probs = torch.sigmoid(node_logits)

        attn_w = torch.softmax(self.graph_attn(h_p_for_loc), dim=1)
        g_phy_attn = torch.sum(attn_w * h_p_for_loc, dim=1)
        g_phy_anom = torch.sum(node_probs.unsqueeze(-1) * h_p_for_loc, dim=1) / node_probs.sum(dim=1, keepdim=True).clamp(min=1e-4)
        g_cyb_mean = torch.mean(h_c, dim=1)
        graph_logit = self.graph_head(torch.cat([g_phy_attn, g_phy_anom, g_cyb_mean], dim=-1)).squeeze(-1)

        topk_scores, topk_idx = torch.topk(node_probs, k=self.top_k, dim=1)  # [B, K]
        if self.use_topk:
            b_idx = torch.arange(B, device=x_phy.device).unsqueeze(-1)
            z_sub = h_p_for_loc[b_idx, topk_idx]  # [B, K, D]
        else:
            z_sub = g_phy_attn.unsqueeze(1).expand(B, self.top_k, self.hidden_dim)

        return {
            "graph_logit": graph_logit,
            "node_logits": node_logits,
            "z_sub": z_sub,
            "topk_idx": topk_idx,
            "topk_scores": topk_scores,
        }


# ------------------------------------------------------------------------------
# Cross-Modal Projectors (SwiGLU vs Linear Ablation)
# ------------------------------------------------------------------------------
class CrossModalProjector(nn.Module):
    """
    Maps Top-K subgraph embeddings + topological bus IDs into SLM token space.
    CRITICAL: Scales LayerNorm output by learnable `emb_scale` initialized to the
    target SLM's real token-embedding std (~0.025 for Qwen2.5) so soft graph tokens
    do not overpower text token embeddings (unit-variance LayerNorm is ~40x too loud!).
    """
    def __init__(self, n_bus: int, gnn_dim: int, llm_dim: int, arch: str = "swiglu",
                 target_emb_std: float = 0.025):
        super().__init__()
        self.arch = arch
        self.bus_pos_emb = nn.Embedding(n_bus, gnn_dim)
        if arch == "swiglu":
            self.gate = nn.Linear(gnn_dim, gnn_dim * 2)
            self.up = nn.Linear(gnn_dim, gnn_dim * 2)
            self.down = nn.Linear(gnn_dim * 2, llm_dim)
        else:
            self.linear = nn.Linear(gnn_dim, llm_dim)
        self.norm = nn.LayerNorm(llm_dim, elementwise_affine=False)
        self.emb_scale = nn.Parameter(torch.tensor(float(target_emb_std), dtype=torch.float32))

    def forward(self, z_sub: torch.Tensor, topk_idx: torch.Tensor) -> torch.Tensor:
        h = z_sub + self.bus_pos_emb(topk_idx)
        if self.arch == "swiglu":
            h = self.down(F.silu(self.gate(h)) * self.up(h))
        else:
            h = self.linear(h)
        return self.norm(h) * self.emb_scale


# ------------------------------------------------------------------------------
# SOTA Baselines for Table III (All 5 Neural/Graph Baselines + WLS-BDD + 2 SLMs)
# ------------------------------------------------------------------------------
class BaselineCNNBiLSTM(nn.Module):
    """Baseline 2: Flat 1D-CNN-BiLSTM over concatenated Phy + Cyber features."""
    def __init__(self, n_bus: int, n_cyber: int, hidden_dim: int = 128):
        super().__init__()
        in_dim = n_bus * 6 + n_cyber * 8
        self.conv = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim // 2, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.15)
        self.g_head = nn.Linear(hidden_dim, 1)
        self.n_head = nn.Linear(hidden_dim, n_bus)

    def forward(self, xp, xc):
        B, _, W, _ = xp.shape
        f = torch.cat([
            xp.permute(0, 2, 1, 3).reshape(B, W, -1),
            xc.permute(0, 2, 1, 3).reshape(B, W, -1),
        ], dim=-1)
        h = F.gelu(self.conv(f.transpose(1, 2))).transpose(1, 2)
        h, _ = self.lstm(h)
        pooled = h.mean(dim=1)
        return {"graph_logit": self.g_head(pooled).squeeze(-1), "node_logits": self.n_head(pooled)}


class BaselineChebNetFDIA(nn.Module):
    """Baseline 3: Spectral Chebyshev GNN (Boyaci et al. / Defferrard et al., K=3) on physical graph."""
    def __init__(self, n_bus: int, phy_adj: np.ndarray, hidden_dim: int = 128, cheb_k: int = 3):
        super().__init__()
        self.cheb_k = cheb_k
        self.in_enc = TemporalTCNEncoder(6, hidden_dim)
        self.w1 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(cheb_k)])
        self.w2 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(cheb_k)])
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.n_head = nn.Linear(hidden_dim, 1)
        self.g_attn = nn.Linear(hidden_dim, 1)
        self.g_head = nn.Linear(hidden_dim, 1)
        nn.init.constant_(self.g_head.bias, -0.8)
        nn.init.constant_(self.n_head.bias, -2.0)

        # Normalized scaled Laplacian L_tilde = L_sym - I
        deg = phy_adj.sum(axis=-1)
        d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
        l_sym = np.eye(n_bus) - (d_inv_sqrt[:, None] * phy_adj * d_inv_sqrt[None, :])
        l_tilde = (l_sym - np.eye(n_bus)).astype(np.float32)
        self.register_buffer("l_tilde", torch.tensor(l_tilde, dtype=torch.float32))

    def _cheb_conv(self, x, weights):
        tx_list = [x]
        if self.cheb_k > 1:
            tx_list.append(torch.matmul(self.l_tilde, x))
        for _ in range(2, self.cheb_k):
            tx_list.append(2.0 * torch.matmul(self.l_tilde, tx_list[-1]) - tx_list[-2])
        out = sum(w(tx) for w, tx in zip(weights, tx_list))
        return out

    def forward(self, xp, xc):
        h = self.in_enc(xp)
        h = self.norm1(h + F.gelu(self._cheb_conv(h, self.w1)))
        h = self.norm2(h + F.gelu(self._cheb_conv(h, self.w2)))
        aw = torch.softmax(self.g_attn(h), dim=1)
        g_pool = torch.sum(aw * h, dim=1)
        return {"graph_logit": self.g_head(g_pool).squeeze(-1),
                "node_logits": self.n_head(h).squeeze(-1)}


class BaselineARMAGNN(nn.Module):
    """
    Auto-regressive moving-average graph filter baseline, after the joint detection and
    localization architecture of Boyaci et al. (IEEE TSG 2022): K parallel stacks of T
    recursions X <- act(L_hat X W + X0 V), averaged. Re-implemented from the published
    description with this repository's input encoder; it is not the authors' code.
    """
    def __init__(self, n_bus: int, phy_adj: np.ndarray, hidden_dim: int = 128,
                 num_layers: int = 2, stacks: int = 3, iters: int = 4):
        super().__init__()
        self.stacks, self.iters = stacks, iters
        self.in_enc = TemporalTCNEncoder(6, hidden_dim)
        self.w = nn.ModuleList([nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(stacks)])
                                for _ in range(num_layers)])
        self.v = nn.ModuleList([nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(stacks)])
                                for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.n_head = nn.Linear(hidden_dim, 1)
        self.g_head = nn.Linear(hidden_dim * 2, 1)
        nn.init.constant_(self.g_head.bias, -0.8)
        nn.init.constant_(self.n_head.bias, -2.0)
        a = phy_adj + np.eye(n_bus)
        d = 1.0 / np.sqrt(a.sum(axis=-1))
        self.register_buffer("l_hat", torch.tensor(d[:, None] * a * d[None, :], dtype=torch.float32))

    def forward(self, xp, xc):
        h = self.in_enc(xp)
        for ws, vs, norm in zip(self.w, self.v, self.norms):
            outs = []
            for w, v in zip(ws, vs):
                x, x0 = h, v(h)
                for _ in range(self.iters):
                    x = F.relu(torch.matmul(self.l_hat, w(x)) + x0)
                outs.append(x)
            h = norm(h + torch.stack(outs).mean(dim=0))
        g = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return {"graph_logit": self.g_head(g).squeeze(-1), "node_logits": self.n_head(h).squeeze(-1)}


class BaselineTCNGCN(nn.Module):
    """
    Spatiotemporal baseline after Yu et al. (IEEE IoT-J 2024): a factorized temporal module (the window is
    down-sampled into interleaved sub-sequences, each filtered by a gated convolution, then merged) and graph
    convolutions on the admittance-weighted graph with a learned fine-tuning matrix. Re-implemented from the
    abstract and summary of the paper; it is not the authors' code.
    """
    def __init__(self, n_bus: int, phy_adj: np.ndarray, phy_edge_mat: np.ndarray, hidden_dim: int = 128,
                 num_layers: int = 2, stride: int = 2):
        super().__init__()
        self.stride = stride
        self.filt = nn.ModuleList([nn.Conv1d(6, hidden_dim, 3, padding=1) for _ in range(stride)])
        self.gate = nn.ModuleList([nn.Conv1d(6, hidden_dim, 3, padding=1) for _ in range(stride)])
        self.merge = nn.Sequential(nn.Linear(2 * stride * hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.gcn = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.n_head = nn.Linear(hidden_dim, 1)
        self.g_head = nn.Linear(hidden_dim * 2, 1)
        nn.init.constant_(self.g_head.bias, -0.8)
        nn.init.constant_(self.n_head.bias, -2.0)
        y = np.where(phy_adj > 0, phy_edge_mat[..., 2] - phy_edge_mat[..., 2][phy_adj > 0].min(), 0.0)
        y = phy_adj * (0.1 + y / max(y.max(), 1e-9)) + np.eye(n_bus)            # admittance magnitude, scaled to (0, 1.1]
        d = 1.0 / np.sqrt(y.sum(axis=-1))
        self.register_buffer("a_hat", torch.tensor(d[:, None] * y * d[None, :], dtype=torch.float32))
        self.tune = nn.Parameter(torch.zeros(n_bus, n_bus))                    # regional fine-tuning of the weights

    def forward(self, xp, xc):
        B, N, W, C = xp.shape
        x = xp.reshape(B * N, W, C).transpose(1, 2)
        parts = []
        for k in range(self.stride):
            s = x[:, :, k::self.stride]
            h = torch.tanh(self.filt[k](s)) * torch.sigmoid(self.gate[k](s))
            parts += [h.mean(-1), h.max(-1).values]
        h = self.merge(torch.cat(parts, -1)).reshape(B, N, -1)
        a = self.a_hat * torch.exp(self.tune)
        for lin, norm in zip(self.gcn, self.norms):
            h = norm(h + F.gelu(torch.matmul(a, lin(h))))
        g = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return {"graph_logit": self.g_head(g).squeeze(-1), "node_logits": self.n_head(h).squeeze(-1)}


class BaselineCrossAttnTransformer(nn.Module):
    """Baseline 5: Flat Multimodal Cross-Attention Transformer (Phy + Cyber, NO graph topology)."""
    def __init__(self, n_bus: int, n_cyber: int, hidden_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.tcn_p = TemporalTCNEncoder(6, hidden_dim)
        self.tcn_c = TemporalTCNEncoder(8, hidden_dim)
        self.pos_p = nn.Parameter(torch.randn(1, n_bus, hidden_dim) * 0.02)
        self.pos_c = nn.Parameter(torch.randn(1, n_cyber, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2,
            dropout=0.15, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.n_bus = n_bus
        self.n_head = nn.Linear(hidden_dim, 1)
        self.g_head = nn.Linear(hidden_dim, 1)

    def forward(self, xp, xc):
        hp = self.tcn_p(xp) + self.pos_p
        hc = self.tcn_c(xc) + self.pos_c
        h = self.encoder(torch.cat([hp, hc], dim=1))
        hp_out = h[:, :self.n_bus, :]
        return {"graph_logit": self.g_head(h.mean(dim=1)).squeeze(-1),
                "node_logits": self.n_head(hp_out).squeeze(-1)}


class BaselineHGT(nn.Module):
    """Baseline 6: Heterogeneous Graph Transformer (Hu et al., WWW 2020) without physics edge weights."""
    def __init__(self, n_bus: int, n_cyber: int, phy_adj: np.ndarray, cyb_adj: np.ndarray,
                 bus_to_gw: np.ndarray, hidden_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.tcn_p = TemporalTCNEncoder(6, hidden_dim)
        self.tcn_c = TemporalTCNEncoder(8, hidden_dim)
        self.type_emb = nn.Embedding(2, hidden_dim)
        self.H = num_heads
        self.dh = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        # Relation-specific scalar priors (Hu et al. HGT)
        self.rel_prior = nn.Parameter(torch.ones(4, num_heads))  # 0:self, 1:phy, 2:cyb, 3:cross
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(0.15), nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.n_bus = n_bus
        self.n_head = nn.Linear(hidden_dim, 1)
        self.g_head = nn.Linear(hidden_dim, 1)

        tot = n_bus + n_cyber
        rel_id = np.full((tot, tot), -1, dtype=np.int64)
        for i in range(tot):
            rel_id[i, i] = 0
        pi, pj = np.where(phy_adj > 0)
        rel_id[pi, pj] = 1
        ci, cj = np.where(cyb_adj > 0)
        rel_id[n_bus + ci, n_bus + cj] = 2
        for b_i, g_i in enumerate(bus_to_gw):
            rel_id[b_i, n_bus + int(g_i)] = 3
            rel_id[n_bus + int(g_i), b_i] = 3
        self.register_buffer("rel_id", torch.tensor(rel_id, dtype=torch.long))
        self.register_buffer("node_type", torch.tensor([0] * n_bus + [1] * n_cyber, dtype=torch.long))

    def _hgt_layer(self, h):
        B, T, D = h.shape
        q = self.q_proj(h).view(B, T, self.H, self.dh).permute(0, 2, 1, 3)
        k = self.k_proj(h).view(B, T, self.H, self.dh).permute(0, 2, 1, 3)
        v = self.v_proj(h).view(B, T, self.H, self.dh).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        valid = self.rel_id >= 0
        safe_rid = self.rel_id.clamp(min=0)
        prior = self.rel_prior[safe_rid].permute(2, 0, 1).unsqueeze(0)  # [1, H, T, T]
        scores = (scores * prior).masked_fill(~valid.unsqueeze(0).unsqueeze(0), -1e9)
        attn = torch.softmax(scores, dim=-1)
        agg = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, T, D)
        h = self.norm1(h + self.out_proj(agg))
        h = self.norm2(h + self.ffn(h))
        return h

    def forward(self, xp, xc):
        h = torch.cat([self.tcn_p(xp), self.tcn_c(xc)], dim=1) + self.type_emb(self.node_type).unsqueeze(0)
        h = self._hgt_layer(h)
        h = self._hgt_layer(h)
        hp = h[:, :self.n_bus, :]
        return {"graph_logit": self.g_head(h.mean(dim=1)).squeeze(-1),
                "node_logits": self.n_head(hp).squeeze(-1)}


print("[Cell 4 Ready] PH-STGNN (neighbor-list GATv2 + admittance bias), SwiGLU/Linear projectors, losses, and baselines loaded.")
