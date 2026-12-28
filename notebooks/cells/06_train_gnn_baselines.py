# ==============================================================================
# CELL 5: Stage 4 — Multi-Seed Detection, Localization, Baselines & Stress Tests
# ==============================================================================

def compute_far_at_tpr(y_true: np.ndarray, y_prob: np.ndarray, target_tpr: float = 0.95) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.where(tpr >= target_tpr)[0]
    return float(fpr[idx[0]]) if len(idx) > 0 else 1.0


def evaluate_detector(model: nn.Module, samples: list, obs_mask: np.ndarray = None,
                      batch_size: int = 64, top_k_recall: int = 8,
                      measure_latency: bool = True, threshold: float = 0.5,
                      node_threshold: float = 0.5) -> dict:
    loader = DataLoader(MultiModalGridDataset(samples, obs_mask=obs_mask), batch_size=batch_size, shuffle=False)
    model.eval()
    ygt, ygp, yg_prob, ynt, ynp, yn_prob = [], [], [], [], [], []
    with torch.no_grad():
        for b in loader:
            out = model(b["x_phy"].to(device), b["x_cyber"].to(device))
            gp = torch.sigmoid(out["graph_logit"]).cpu().numpy()
            np_ = torch.sigmoid(out["node_logits"]).cpu().numpy()
            ygt.append(b["y_graph"].numpy())
            yg_prob.append(gp)
            ygp.append((gp > threshold).astype(int))
            ynt.append(b["y_node"].numpy())
            yn_prob.append(np_)
            ynp.append((np_ > node_threshold).astype(int))

    ygt = np.concatenate(ygt).astype(int)
    yg_prob = np.concatenate(yg_prob)
    ygp = np.concatenate(ygp).astype(int)
    ynt = np.concatenate(ynt, axis=0)
    yn_prob = np.concatenate(yn_prob, axis=0)
    ynp = np.concatenate(ynp, axis=0)

    tn, fp, fn, tp = confusion_matrix(ygt, ygp, labels=[0, 1]).ravel()
    far = fp / max(fp + tn, 1)

    # Top-K Bus Recall & Subgraph IoU evaluated on true attack windows
    atk_mask = ygt == 1
    topk_rec_list, iou_list = [], []
    if np.any(atk_mask):
        for gt_row, pr_row, pb_row in zip(ynt[atk_mask], ynp[atk_mask], yn_prob[atk_mask]):
            gt_set = set(np.where(gt_row > 0.5)[0].tolist())
            if not gt_set:
                continue
            k_eff = min(top_k_recall, len(pb_row))
            tk_set = set(np.argsort(pb_row)[-k_eff:].tolist())
            pr_set = set(np.where(pr_row > 0.5)[0].tolist())
            topk_rec_list.append(len(gt_set & tk_set) / len(gt_set))
            union = gt_set | pr_set
            iou_list.append(len(gt_set & pr_set) / max(len(union), 1))

    # Single-sample GPU-synchronized latency (real edge streaming inference)
    lat_ms = 0.0
    if measure_latency and len(samples) > 0:
        s0 = samples[0]
        xp1 = torch.tensor(s0["x_phy_norm"], dtype=torch.float32, device=device).unsqueeze(0)
        xc1 = torch.tensor(s0["x_cyber_norm"], dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            for _ in range(10):
                _ = model(xp1, xc1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_runs = 60
            for _ in range(n_runs):
                _ = model(xp1, xc1)
            torch.cuda.synchronize()
            lat_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    return {
        "Det_F1": f1_score(ygt, ygp, zero_division=0) * 100.0,
        "Prec": precision_score(ygt, ygp, zero_division=0) * 100.0,
        "Rec": recall_score(ygt, ygp, zero_division=0) * 100.0,
        "AUC_PR": (average_precision_score(ygt, yg_prob) * 100.0) if len(np.unique(ygt)) > 1 else 0.0,
        "FAR": far * 100.0,
        "FAR_95TPR": compute_far_at_tpr(ygt, yg_prob, 0.95) * 100.0,
        "Loc_F1": f1_score(ynt.ravel(), ynp.ravel(), zero_division=0) * 100.0,
        "TopK_Rec": float(np.mean(topk_rec_list) * 100.0) if topk_rec_list else 0.0,
        "Sub_IoU": float(np.mean(iou_list) * 100.0) if iou_list else 0.0,
        "Lat_ms": lat_ms,
        "yg_prob": yg_prob,
        "yn_prob": yn_prob,
    }


def find_best_val_threshold(y_true: np.ndarray, y_prob: np.ndarray, max_far: float = 0.08) -> float:
    """Selects validation-only decision threshold: midpoint of all tied-best F1 thresholds for max margin."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    cands = []
    for th in np.linspace(0.20, 0.80, 31):
        pred = (y_prob > th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        far = fp / max(fp + tn, 1)
        f1 = f1_score(y_true, pred, zero_division=0)
        cands.append((float(th), float(f1), float(far)))
    valid = [c for c in cands if c[2] <= max_far]
    pool = valid if valid else cands
    best_f1 = max(c[1] for c in pool)
    tied = [c[0] for c in pool if c[1] >= best_f1 - 1e-6]
    return float(0.5 * (min(tied) + max(tied)))


def find_best_node_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Selects validation-only node threshold: midpoint of tied-best F1 thresholds (fair across all models)."""
    yt = y_true.ravel()
    yp = y_prob.ravel()
    if len(np.unique(yt)) < 2:
        return 0.5
    scores = [(float(th), float(f1_score(yt, (yp > th).astype(int), zero_division=0))) for th in np.linspace(0.25, 0.75, 21)]
    best_f1 = max(s[1] for s in scores)
    tied = [s[0] for s in scores if s[1] >= best_f1 - 1e-6]
    return float(0.5 * (min(tied) + max(tied)))


def train_detector(model: nn.Module, train_s: list, val_s: list, cfg: dict, seed: int = 42,
                   text_embed_fn=None, projector: nn.Module = None, lambda_align: float = 0.0):
    """
    Two-phase Stage-1 training:
      - Phase 1A: Train detector/PH-STGNN purely on L_det (prevents noisy early word-embedding
        gradients from degrading sharp node-level localization).
      - Phase 1B (when projector is supplied): Freeze PH-STGNN and align CrossModalProjector
        to frozen SLM summary embeddings via symmetric InfoNCE (L_align).
    Returns (model, projector, history, best_val_threshold).
    """
    seed_everything(seed)
    model = model.to(device)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["gnn_lr"], weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["gnn_epochs"], eta_min=1e-5)
    eff_bs = min(cfg["gnn_batch_size"], 32) if train_s[0]["x_phy_norm"].shape[0] > 60 else cfg["gnn_batch_size"]
    tr_loader = DataLoader(MultiModalGridDataset(train_s), batch_size=eff_bs, shuffle=True)
    node_alpha = cfg.get("node_focal_alpha", 0.88)

    history = {"train_det": [], "train_align": [], "val_det_f1": [], "val_loc_f1": []}
    best_score = -1.0
    best_state = None
    val_y = np.array([s["y_graph"] for s in val_s], dtype=int)

    for ep in range(1, cfg["gnn_epochs"] + 1):
        model.train()
        ep_det, nb = 0.0, 0
        for b in tr_loader:
            xp = b["x_phy"].to(device)
            xc = b["x_cyber"].to(device)
            yg = b["y_graph"].to(device)
            yn = b["y_node"].to(device)

            out = model(xp, xc)
            l_det = focal_loss(out["graph_logit"], yg, gamma=2.0, alpha=0.70) + (
                cfg["beta_node"] * focal_loss(out["node_logits"], yn, gamma=2.0, alpha=node_alpha)
            )
            opt.zero_grad()
            l_det.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

            ep_det += l_det.item()
            nb += 1
        sched.step()

        # Validation with AUC-PR + Loc-F1 (immune to early threshold under-calibration)
        val_res = evaluate_detector(model, val_s, batch_size=eff_bs, measure_latency=False, threshold=0.5)
        history["train_det"].append(ep_det / max(nb, 1))
        history["train_align"].append(0.0)
        history["val_det_f1"].append(val_res["Det_F1"])
        history["val_loc_f1"].append(val_res["Loc_F1"])

        score = val_res["AUC_PR"] + val_res["Loc_F1"]
        if score >= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Select fair validation-only graph & node thresholds
    val_final = evaluate_detector(model, val_s, batch_size=eff_bs, measure_latency=False, threshold=0.5)
    best_th = find_best_val_threshold(val_y, val_final["yg_prob"], max_far=0.06)
    val_yn = np.stack([s["y_node"] for s in val_s], axis=0)
    best_node_th = find_best_node_threshold(val_yn, val_final["yn_prob"])

    # Phase 1B: Dedicated de-duplicated SupCon/InfoNCE alignment of CrossModalProjector (frozen PH-STGNN)
    if projector is not None and text_embed_fn is not None and lambda_align > 0.0:
        projector = projector.to(device)
        p_opt = torch.optim.AdamW(projector.parameters(), lr=2e-3, weight_decay=1e-4)
        model.eval()
        align_epochs = cfg.get("proj_align_epochs", 12)
        align_curve = []
        for _ in range(align_epochs):
            projector.train()
            ep_al, nb_a = 0.0, 0
            for b in tr_loader:
                xp = b["x_phy"].to(device)
                xc = b["x_cyber"].to(device)
                if xp.size(0) < 2:
                    continue
                with torch.no_grad():
                    out = model(xp, xc)
                    v_t = text_embed_fn(b["summary_text"])
                u_g = projector(out["z_sub"].detach(), out["topk_idx"]).mean(dim=1)
                l_al = supcon_graph_text_loss(u_g, v_t, labels_list=list(b["summary_text"]))
                p_opt.zero_grad()
                l_al.backward()
                p_opt.step()
                ep_al += l_al.item()
                nb_a += 1
            align_curve.append(ep_al / max(nb_a, 1))
        history["proj_align_curve"] = align_curve
        history["train_align"] = np.interp(
            np.linspace(0, max(len(align_curve) - 1, 0), len(history["train_det"])),
            np.arange(len(align_curve)),
            align_curve,
        ).tolist()

    return model, projector, history, best_th, best_node_th


def evaluate_wls_bdd_on_received(sim: CyberPhysicalGridSimulator, test_s: list, cap: int = 300) -> dict:
    """
    Runs exact analytical Gauss-Newton AC WLS + Chi-Square BDD directly on the
    RECEIVED post-network packets (after noise + SimPy transport), caching Y_bus
    for known N-1 line outages.
    """
    ybus_cache = {None: sim.Ybus}
    step = max(1, len(test_s) // cap)
    sub = test_s[::step]

    preds, trues, stealth_evaded = [], [], []
    benign_alarms = []
    t0 = time.perf_counter()
    for s in sub:
        tl = s["tripped_line"] if s["ybus_changed"] else None
        if tl not in ybus_cache:
            net_c = copy.deepcopy(sim.clean_net_snapshot)
            net_c.line.loc[tl, "in_service"] = False
            pp.runpp(net_c, algorithm="nr", enforce_q_lims=False, init="flat")
            ybus_cache[tl], _, _ = sim._build_aligned_ybus(net_c)
        lf = s["x_phy"][:, -1, :]  # [N, 6]: Vm, Va, P, Q, freq, dP
        alarm, _, _ = sim.verify_bdd_stealth(lf[:, 0], lf[:, 2], lf[:, 3], snr_db=sim.snr_db, Ybus=ybus_cache[tl])
        preds.append(int(alarm))
        trues.append(int(s["y_graph"]))
        if s["y_graph"] == 1:
            if s["scenario"] != "partial_knowledge":
                stealth_evaded.append(int(not alarm))
        else:
            benign_alarms.append(int(alarm))
    lat_ms = ((time.perf_counter() - t0) / max(len(sub), 1)) * 1000.0
    tn, fp, fn, tp = confusion_matrix(trues, preds, labels=[0, 1]).ravel()
    evade_rate = 100.0 * float(np.mean(stealth_evaded)) if stealth_evaded else 0.0
    print(f"[{sim.case_name}] WLS-Chi2 BDD on {len(sub)} received frames | "
          f"Benign FAR={100*fp/max(fp+tn,1):.2f}% | Full-AC Stealth Evasion Rate={evade_rate:.2f}% | "
          f"F1={100*f1_score(trues, preds, zero_division=0):.2f}% | {lat_ms:.2f} ms/frame")
    return {
        "Det_F1": f1_score(trues, preds, zero_division=0) * 100.0,
        "Prec": precision_score(trues, preds, zero_division=0) * 100.0,
        "Rec": recall_score(trues, preds, zero_division=0) * 100.0,
        "AUC_PR": (average_precision_score(trues, preds) * 100.0) if len(np.unique(trues)) > 1 else 0.0,
        "FAR": (fp / max(fp + tn, 1)) * 100.0,
        "FAR_95TPR": 100.0,
        "Loc_F1": 0.0,
        "TopK_Rec": 0.0,
        "Sub_IoU": 0.0,
        "Lat_ms": lat_ms,
        "Stealth_Evasion_pct": evade_rate,
    }


def make_model_factory(name: str, sim: CyberPhysicalGridSimulator, cfg: dict):
    kw = dict(
        n_bus=sim.n_buses, n_cyber=sim.n_cyber_nodes,
        phy_adj=sim.phy_adj, phy_edge_mat=sim.phy_edge_mat,
        cyb_adj=sim.cyber_adj, bus_to_gw=sim.bus_to_gw,
        hidden_dim=cfg["gnn_hidden"], num_heads=cfg["gnn_heads"],
        num_layers=cfg["gnn_layers"], dropout=cfg["gnn_dropout"],
        top_k=cfg["top_k_nodes"],
    )
    if name == "1D-CNN-BiLSTM":
        return BaselineCNNBiLSTM(sim.n_buses, sim.n_cyber_nodes, cfg["gnn_hidden"])
    if name == "ChebNet-FDIA":
        return BaselineChebNetFDIA(sim.n_buses, sim.phy_adj, cfg["gnn_hidden"], cheb_k=3)
    if name == "ST-GATv2 (Phy-Only)":
        return PH_STGNN(**kw, modality="phy_only", use_physics_weights=True)
    if name == "Cross-Attn Transformer":
        return BaselineCrossAttnTransformer(sim.n_buses, sim.n_cyber_nodes, cfg["gnn_hidden"], cfg["gnn_heads"])
    if name == "HGT (Hetero, No-Phy)":
        return BaselineHGT(sim.n_buses, sim.n_cyber_nodes, sim.phy_adj, sim.cyber_adj, sim.bus_to_gw, cfg["gnn_hidden"], cfg["gnn_heads"])
    if name == "Abl: Cyber-Only":
        return PH_STGNN(**kw, modality="cyber_only", use_physics_weights=False)
    if name == "Abl: Unweighted Edges":
        return PH_STGNN(**kw, modality="both", use_physics_weights=False)
    if name == "EdgePhyGraph-SLM (Ours)":
        return PH_STGNN(**kw, modality="both", use_physics_weights=True)
    raise ValueError(f"Unknown model: {name}")


MODEL_ORDER = [
    "1D-CNN-BiLSTM",
    "ChebNet-FDIA",
    "ST-GATv2 (Phy-Only)",
    "Cross-Attn Transformer",
    "HGT (Hetero, No-Phy)",
    "Abl: Cyber-Only",
    "Abl: Unweighted Edges",
    "EdgePhyGraph-SLM (Ours)",
]
METRIC_KEYS = ["Det_F1", "AUC_PR", "FAR", "FAR_95TPR", "Loc_F1", "TopK_Rec", "Sub_IoU", "Lat_ms"]

# Load primary SLM tokenizer + 4-bit model ONCE so Stage-1 InfoNCE gets frozen text embeddings
PRIMARY_SLM_ID = CONFIG["slm_models"][0]
tokenizer = AutoTokenizer.from_pretrained(PRIMARY_SLM_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"\n[SLM] Loading frozen input embeddings from {PRIMARY_SLM_ID} for Stage-1 InfoNCE alignment...")
primary_slm_base = AutoModelForCausalLM.from_pretrained(
    PRIMARY_SLM_ID,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=AMP_DTYPE,
        bnb_4bit_use_double_quant=True,
    ),
    device_map="auto",
)
PRIMARY_LLM_DIM = primary_slm_base.config.hidden_size
frozen_embed_weight = primary_slm_base.get_input_embeddings().weight.detach().float().to(device)
PRIMARY_EMB_STD = float(frozen_embed_weight.std().item())
print(f"[SLM] hidden_size={PRIMARY_LLM_DIM}, token_embed_std={PRIMARY_EMB_STD:.4f} (matched in CrossModalProjector)")

def get_frozen_text_pooled(texts: list) -> torch.Tensor:
    toks = tokenizer(texts, padding=True, truncation=True, max_length=72, return_tensors="pt").to(device)
    emb = F.embedding(toks["input_ids"], frozen_embed_weight)
    mask = toks["attention_mask"].unsqueeze(-1).float()
    return (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


ALL_DET_TABLES = {}
ALL_ZERODAY_TABLES = {}
BEST_MODELS = {}
BEST_THRESHOLDS = {}
BEST_NODE_THRESHOLDS = {}
BEST_PROJECTORS = {}
HISTORIES = {}
BDD_REPORTS = {}

for cname in CONFIG["cases"]:
    print(f"\n==================== BENCHMARKING {cname.upper()} ====================")
    ds = DATASETS[cname]
    sim = ds["sim"]
    tr_s, va_s, te_s, zd_s = ds["splits"]["train"], ds["splits"]["val"], ds["splits"]["test"], ds["splits"]["zeroday"]

    bdd_res = evaluate_wls_bdd_on_received(sim, te_s, cap=CONFIG["bdd_eval_cap"])
    BDD_REPORTS[cname] = bdd_res

    rows_summary = []
    zd_summary = []
    rows_summary.append({
        "Model": "WLS + Chi2 BDD",
        **{f"{k}_mean": bdd_res[k] for k in METRIC_KEYS},
        **{f"{k}_std": 0.0 for k in METRIC_KEYS},
    })

    for m_name in MODEL_ORDER:
        seed_metrics, seed_zd = [], []
        for s_i, seed in enumerate(CONFIG["seeds"]):
            model = make_model_factory(m_name, sim, CONFIG)
            use_align = (m_name == "EdgePhyGraph-SLM (Ours)")
            proj = CrossModalProjector(
                sim.n_buses, CONFIG["gnn_hidden"], PRIMARY_LLM_DIM,
                arch="swiglu", target_emb_std=PRIMARY_EMB_STD,
            ) if use_align else None
            lam = CONFIG["lambda_align"] if use_align else 0.0
            model, proj, hist, best_th, best_nth = train_detector(
                model, tr_s, va_s, CONFIG, seed=seed,
                text_embed_fn=(get_frozen_text_pooled if use_align else None),
                projector=proj, lambda_align=lam,
            )
            res_te = evaluate_detector(model, te_s, top_k_recall=CONFIG["top_k_nodes"], threshold=best_th, node_threshold=best_nth)
            res_zd = evaluate_detector(model, zd_s, top_k_recall=CONFIG["top_k_nodes"], threshold=best_th, node_threshold=best_nth)
            seed_metrics.append(res_te)
            seed_zd.append(res_zd)

            if use_align and s_i == 0:
                BEST_MODELS[cname] = model
                BEST_THRESHOLDS[cname] = best_th
                BEST_NODE_THRESHOLDS[cname] = best_nth
                BEST_PROJECTORS[cname] = proj
                HISTORIES[cname] = hist
                torch.save(model.state_dict(), os.path.join(OUT_ROOT, "checkpoints", f"best_ph_stgnn_{cname}.pt"))
                torch.save(proj.state_dict(), os.path.join(OUT_ROOT, "checkpoints", f"best_projector_{cname}.pt"))

        row = {"Model": m_name}
        zrow = {"Model": m_name}
        for k in METRIC_KEYS:
            vals = [r[k] for r in seed_metrics]
            zvals = [r[k] for r in seed_zd]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals, ddof=min(1, len(vals) - 1)))
            zrow[f"{k}_mean"] = float(np.mean(zvals))
            zrow[f"{k}_std"] = float(np.std(zvals, ddof=min(1, len(zvals) - 1)))
        rows_summary.append(row)
        zd_summary.append(zrow)
        print(f"  {m_name:24s} | Det-F1: {row['Det_F1_mean']:5.2f}±{row['Det_F1_std']:.2f} | "
              f"AUC-PR: {row['AUC_PR_mean']:5.2f} | FAR: {row['FAR_mean']:4.2f} | "
              f"Loc-F1: {row['Loc_F1_mean']:5.2f}±{row['Loc_F1_std']:.2f} | "
              f"ZeroDay-F1: {zrow['Det_F1_mean']:5.2f} | {row['Lat_ms_mean']:.2f} ms")

    df_case = pd.DataFrame(rows_summary)
    df_zd = pd.DataFrame(zd_summary)
    ALL_DET_TABLES[cname] = df_case
    ALL_ZERODAY_TABLES[cname] = df_zd
    df_case.to_csv(os.path.join(OUT_ROOT, "tables", f"table3_det_{cname}.csv"), index=False)
    df_zd.to_csv(os.path.join(OUT_ROOT, "tables", f"table_zeroday_{cname}.csv"), index=False)

# Also run Top-K & Projector architecture (Linear vs SwiGLU) sweep on primary case
PRIMARY_CASE = CONFIG["cases"][-1]  # IEEE 118-bus in full_paper; IEEE 39-bus in quick_verify
EVAL_CASE = CONFIG["cases"][0]      # IEEE 39-bus always used for fast per-scenario/SNR plots (+ 118 if present)
p_ds = DATASETS[EVAL_CASE]
p_sim = p_ds["sim"]
p_model = BEST_MODELS[EVAL_CASE]

# Table V: Per-Scenario & Benign Confounder Breakdown
p_th = BEST_THRESHOLDS[EVAL_CASE]
p_nth = BEST_NODE_THRESHOLDS[EVAL_CASE]
te_eval = evaluate_detector(p_model, p_ds["splits"]["test"], threshold=p_th, node_threshold=p_nth)
yg_prob_all = te_eval["yg_prob"]
yn_prob_all = te_eval["yn_prob"]
sc_rows = []
for sc in SCENARIO_LIST:
    idxs = [i for i, s in enumerate(p_ds["splits"]["test"]) if s["scenario"] == sc]
    if not idxs:
        continue
    mp = (yg_prob_all[idxs] > p_th).astype(int)
    is_atk_sc = (sc in ATTACK_SCENARIOS)
    if is_atk_sc:
        acc = float(np.mean(mp == 1) * 100.0)
        lf1 = float(f1_score(
            np.stack([p_ds["splits"]["test"][i]["y_node"] for i in idxs]).ravel(),
            (yn_prob_all[idxs] > p_nth).astype(int).ravel(),
            zero_division=0,
        ) * 100.0)
        far_v = 0.0
    else:
        acc = float(np.mean(mp == 0) * 100.0)
        lf1 = float("nan")
        far_v = float(np.mean(mp == 1) * 100.0)
    sc_rows.append({
        "Scenario": sc,
        "Category": "AC-FDIA" if is_atk_sc else "Benign",
        "Samples": len(idxs),
        "Accuracy_pct": acc,
        "Loc_F1_pct": lf1,
        "FAR_pct": far_v,
    })
df_scenarios = pd.DataFrame(sc_rows)
df_scenarios.to_csv(os.path.join(OUT_ROOT, "tables", f"table5_scenarios_{EVAL_CASE}.csv"), index=False)
print(f"\n=== TABLE V: Per-Scenario Breakdown ({EVAL_CASE.upper()}) ===")
print(df_scenarios.round(2).to_string(index=False))

# Stress Test A: Zero-Retrain SNR Sweep (use test-split repeat phase & distinct seeds per scenario)
snr_rows = []
pm, ps = p_ds["stats"]["phy_mean"], p_ds["stats"]["phy_std"]
cm, cs = p_ds["stats"]["cyb_mean"], p_ds["stats"]["cyb_std"]
snr_rep = CONFIG["train_reps"] + CONFIG["val_reps"]
for snr_v in CONFIG["snr_sweep"]:
    s_list = []
    for sc_i, sc in enumerate(["nominal", "wan_congestion", "n1_line_trip", "sparse_ac", "line_overload", "timing_mimicry"]):
        ep_o = p_sim.run_episode(
            CONFIG["steps_per_ep"], sc, p_sim.attack_targets.get(sc, []),
            rep_idx=snr_rep, snr_override=snr_v, ep_seed=70000 + int(snr_v) * 100 + sc_i,
        )
        ws = build_window_samples(p_sim, ep_o, win_len=CONFIG["window_len"], stride=CONFIG["window_stride"], split_name="snr")
        for x in ws:
            x["x_phy_norm"] = ((x["x_phy"] - pm) / ps).astype(np.float32)
            x["x_cyber_norm"] = ((x["x_cyber"] - cm) / cs).astype(np.float32)
        s_list.extend(ws)
    r = evaluate_detector(p_model, s_list, threshold=p_th, node_threshold=p_nth, measure_latency=False)
    snr_rows.append({"SNR_dB": snr_v, "Det_F1": r["Det_F1"], "Loc_F1": r["Loc_F1"], "FAR": r["FAR"]})
df_snr = pd.DataFrame(snr_rows)
df_snr.to_csv(os.path.join(OUT_ROOT, "tables", f"table_snr_{EVAL_CASE}.csv"), index=False)
print(f"\n=== Zero-Retrain SNR Robustness ({EVAL_CASE.upper()}) ===")
print(df_snr.round(2).to_string(index=False))

# Stress Test B: Partial PMU Observability Sweep (100%, 70%, 50% observed buses)
obs_rows = []
rng_obs = np.random.default_rng(123)
for obs_frac in CONFIG["obs_sweep"]:
    mask = np.ones(p_sim.n_buses, dtype=np.float32)
    if obs_frac < 1.0:
        n_hide = int(round(p_sim.n_buses * (1.0 - obs_frac)))
        hide_idx = rng_obs.choice(p_sim.n_buses, size=n_hide, replace=False)
        mask[hide_idx] = 0.0
    r = evaluate_detector(p_model, p_ds["splits"]["test"], obs_mask=mask, threshold=p_th, node_threshold=p_nth, measure_latency=False)
    obs_rows.append({"Observability_pct": obs_frac * 100.0, "Det_F1": r["Det_F1"], "Loc_F1": r["Loc_F1"], "FAR": r["FAR"]})
df_obs = pd.DataFrame(obs_rows)
df_obs.to_csv(os.path.join(OUT_ROOT, "tables", f"table_obs_{EVAL_CASE}.csv"), index=False)
print(f"\n=== Partial PMU Observability ({EVAL_CASE.upper()}) ===")
print(df_obs.round(2).to_string(index=False))

# Stress Test C: Top-K Subgraph Recall Sweep
topk_rows = []
for k_val in CONFIG["topk_sweep"]:
    r = evaluate_detector(p_model, p_ds["splits"]["test"], top_k_recall=k_val, threshold=p_th, measure_latency=False)
    topk_rows.append({"Top_K": k_val, "TopK_Bus_Recall_pct": r["TopK_Rec"], "Sub_IoU_pct": r["Sub_IoU"]})
df_topk = pd.DataFrame(topk_rows)
df_topk.to_csv(os.path.join(OUT_ROOT, "tables", f"table_topk_{EVAL_CASE}.csv"), index=False)
print(f"\n=== Top-K Subgraph Recall ({EVAL_CASE.upper()}) ===")
print(df_topk.round(2).to_string(index=False))
