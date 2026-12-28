# ==============================================================================
# CELL 6: Stage 5 — Unconfounded QLoRA Edge SLM Fine-Tuning & Ablations
# ==============================================================================
# Compares cleanly separated, UNCONFOUNDED LLM/SLM conditions on EVAL_CASE:
#   1) Zero-Shot Base SLM (Qwen2.5-7B-Instruct, raw text telemetry, NO GNN hints)
#   2) Text-Only QLoRA SLM (independently trained on raw text telemetry, NO GNN tokens/hints)
#   3) EdgePhyGraph-SLM w/o InfoNCE (projector trained from scratch without L_align)
#   4) EdgePhyGraph-SLM (Linear Proj) (single-layer linear projector ablation)
#   5) EdgePhyGraph-SLM (Ours, 7B) (PH-STGNN + SwiGLU + InfoNCE + entity-weighted L_RCA)
#   6) EdgePhyGraph-SLM (Ours, 3B) (Qwen2.5-3B-Instruct edge scaling, in full_paper mode)

SLM_SYSTEM_PROMPT = (
    "You are EdgePhyGraph-SLM, a physics-grounded Smart Grid IIoT security diagnostic assistant. "
    "Diagnose whether the grid telemetry exhibits a stealthy AC-FDIA or a benign event/confounder, "
    "identify exact target buses, coupled cut-set buses, compromised gateways, and provide an AC-OPF mitigation."
)

ENTITY_TOKEN_RE = re.compile(
    r"(\d+|Bus|Buses|Line|GW|PDC|FDIA|STEALTHY|NORMAL|CONGESTION|CONTINGENCY|OUTAGE|RAMP|"
    r"sparse_ac|line_overload|load_redistribution|slow_ramp|partial_knowledge|timing_mimicry|"
    r"ALERT|Mitigation|Isolate|Quarantine|Block|OPF)",
    re.IGNORECASE,
)


def compute_entity_token_weights(token_ids: torch.Tensor, tok, w_ent: float = 2.0) -> torch.Tensor:
    """Assigns higher loss weight w_ent to tokens representing factual grid/cyber entities."""
    ids_list = token_ids.tolist()
    weights = []
    for tid in ids_list:
        piece = tok.decode([tid], skip_special_tokens=False)
        if ENTITY_TOKEN_RE.search(piece):
            weights.append(w_ent)
        else:
            weights.append(1.0)
    return torch.tensor(weights, dtype=torch.float32, device=token_ids.device)


def make_stratified_subset(samples: list, max_n: int, seed: int = 42) -> list:
    rng = random.Random(seed)
    by_sc = defaultdict(list)
    for s in samples:
        by_sc[s["scenario"]].append(s)
    per_sc = max(1, max_n // max(len(by_sc), 1))
    out = []
    for sc in sorted(by_sc.keys()):
        pool = list(by_sc[sc])
        rng.shuffle(pool)
        out.extend(pool[:per_sc])
    rng.shuffle(out)
    return out[:max_n]


def build_text_only_prompt(sample: dict, sim: CyberPhysicalGridSimulator) -> str:
    raw_txt = serialize_raw_telemetry_text(sample, sim)
    return (
        f"<|im_start|>system\n{SLM_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nRaw Telemetry Observation:\n{raw_txt}\n"
        f"Produce a concise, physics-consistent Root-Cause Analysis (RCA) report starting with "
        f"[ALERT: STEALTHY AC-FDIA] or [NORMAL: ...].<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def build_graph_prompt_parts(sample: dict, sim: CyberPhysicalGridSimulator, prob: float,
                             topk: list, suspect_buses: list, graph_th: float = 0.5) -> tuple:
    raw_txt = serialize_raw_telemetry_text(sample, sim)
    status = "ALERT" if prob > graph_th else "NORMAL"
    sus_str = str(suspect_buses[:10]) if suspect_buses else "[]"
    pre = (
        f"<|im_start|>system\n{SLM_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nLocalized Subgraph Anomaly Tokens: "
    )
    suf = (
        f"\nPH-STGNN Screening: Status={status} (p={prob:.3f}, thr={graph_th:.2f}), "
        f"Suspect Buses={sus_str}, Top-K={topk}. "
        f"{raw_txt}\n"
        f"Produce the schema-constrained RCA report.<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return pre, suf


def load_fresh_4bit_slm(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=AMP_DTYPE,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="auto",
    )
    return mdl, tok


def train_and_eval_slm_variant(
    variant_name: str,
    model_id: str,
    sim: CyberPhysicalGridSimulator,
    train_s: list,
    eval_s: list,
    gnn_model: PH_STGNN = None,
    init_projector_state: dict = None,
    pre_align_projector: bool = False,
    proj_arch: str = "swiglu",
    mode: str = "graph_qlora",  # "zero_shot" | "text_qlora" | "graph_qlora"
    cfg: dict = CONFIG,
    reuse_base_model=None,
) -> dict:
    """
    Trains (if not zero_shot) and evaluates one cleanly isolated SLM variant.
    Returns generated texts, latencies (TTFT + full RCA), tok/s, peak VRAM, power, and loss trace.
    """
    print(f"\n--- SLM Variant: {variant_name} ({model_id}, mode={mode}) ---")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    if reuse_base_model is not None:
        base_model, tok = reuse_base_model
    else:
        base_model, tok = load_fresh_4bit_slm(model_id)

    llm_dim = base_model.config.hidden_size
    emb_std = float(base_model.get_input_embeddings().weight.detach().float().std().item())
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [tok.eos_token_id] + ([im_end_id] if (im_end_id is not None and im_end_id != tok.eos_token_id) else [])
    g_th = BEST_THRESHOLDS.get(EVAL_CASE, 0.5)
    n_th = BEST_NODE_THRESHOLDS.get(EVAL_CASE, 0.5)

    projector = None
    loss_trace = []

    if mode == "zero_shot":
        model = base_model
        model.eval()
    else:
        prep = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        prep.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(prep, lora_cfg)
        lora_params = [p for p in model.parameters() if p.requires_grad]
        if mode == "graph_qlora":
            projector = CrossModalProjector(
                sim.n_buses, cfg["gnn_hidden"], llm_dim, arch=proj_arch, target_emb_std=emb_std
            ).to(device)
            if init_projector_state is not None:
                projector.load_state_dict({k: v.to(device) for k, v in init_projector_state.items()})
            elif pre_align_projector and gnn_model is not None:
                # Stage-1B SupCon alignment for secondary SLM backbones (e.g. Qwen2.5-3B)
                f_emb = base_model.get_input_embeddings().weight.detach().float().to(device)
                p_opt = torch.optim.AdamW(projector.parameters(), lr=2e-3)
                gnn_model.eval()
                projector.train()
                for _ in range(cfg.get("proj_align_epochs", 12)):
                    for st_a in range(0, len(train_s), 32):
                        ch = train_s[st_a : st_a + 32]
                        if len(ch) < 2:
                            continue
                        xpa = torch.tensor(np.stack([c["x_phy_norm"] for c in ch]), dtype=torch.float32, device=device)
                        xca = torch.tensor(np.stack([c["x_cyber_norm"] for c in ch]), dtype=torch.float32, device=device)
                        sums = [c["summary_text"] for c in ch]
                        with torch.no_grad():
                            go = gnn_model(xpa, xca)
                            tk = tok(sums, padding=True, truncation=True, max_length=72, return_tensors="pt").to(device)
                            em = F.embedding(tk["input_ids"], f_emb)
                            ms = tk["attention_mask"].unsqueeze(-1).float()
                            vt = (em * ms).sum(dim=1) / ms.sum(dim=1).clamp(min=1.0)
                        ug = projector(go["z_sub"].detach(), go["topk_idx"]).mean(dim=1)
                        la = supcon_graph_text_loss(ug, vt, labels_list=sums)
                        p_opt.zero_grad()
                        la.backward()
                        p_opt.step()
                del f_emb
            opt_groups = [
                {"params": list(projector.parameters()), "lr": cfg.get("proj_lr", cfg["slm_lr"] * 2.5)},
                {"params": lora_params, "lr": cfg["slm_lr"]},
            ]
            opt_params = list(projector.parameters()) + lora_params
        else:
            opt_groups = [{"params": lora_params, "lr": cfg["slm_lr"]}]
            opt_params = lora_params

        try:
            import bitsandbytes as bnb
            opt = bnb.optim.PagedAdamW8bit(opt_groups, weight_decay=0.01)
        except Exception:
            opt = torch.optim.AdamW(opt_groups, weight_decay=0.01)

        from transformers import get_cosine_schedule_with_warmup
        total_opt_steps = max(1, cfg["slm_epochs"] * math.ceil(len(train_s) / (cfg["slm_batch_size"] * cfg["slm_grad_accum"])))
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(2, total_opt_steps // 10), num_training_steps=total_opt_steps)
        embed_layer = model.get_input_embeddings()
        bs = cfg["slm_batch_size"]
        gacc = cfg["slm_grad_accum"]
        model.train()
        if projector is not None:
            projector.train()
        if gnn_model is not None:
            gnn_model.eval()

        for ep in range(1, cfg["slm_epochs"] + 1):
            order = list(range(len(train_s)))
            random.Random(BASE_SEED + ep).shuffle(order)
            opt.zero_grad()
            ep_loss, n_steps_ep = 0.0, 0

            for st in range(0, len(order), bs):
                chunk = [train_s[i] for i in order[st : st + bs]]
                b_embeds, b_labels, b_weights, b_masks = [], [], [], []

                if mode == "graph_qlora":
                    xp = torch.tensor(np.stack([c["x_phy_norm"] for c in chunk]), dtype=torch.float32, device=device)
                    xc = torch.tensor(np.stack([c["x_cyber_norm"] for c in chunk]), dtype=torch.float32, device=device)
                    with torch.no_grad():
                        g_out = gnn_model(xp, xc)
                    z_toks = projector(g_out["z_sub"], g_out["topk_idx"]).to(AMP_DTYPE)  # [B, K, D]

                for ci, c in enumerate(chunk):
                    tgt_str = f"{c['rca_text']}<|im_end|>"
                    tgt_ids = tok(tgt_str, add_special_tokens=False, truncation=True, max_length=190, return_tensors="pt")["input_ids"].to(device)
                    tgt_emb = embed_layer(tgt_ids).to(AMP_DTYPE)
                    tgt_w = compute_entity_token_weights(tgt_ids.squeeze(0), tok, cfg["entity_token_weight"])

                    if mode == "graph_qlora":
                        prob_i = float(torch.sigmoid(g_out["graph_logit"][ci]).item())
                        topk_i = g_out["topk_idx"][ci].cpu().tolist()
                        np_i = torch.sigmoid(g_out["node_logits"][ci]).cpu().numpy()
                        sus_i = sorted(np.where(np_i > n_th)[0].tolist())
                        pre_s, suf_s = build_graph_prompt_parts(c, sim, prob_i, topk_i, sus_i, g_th)
                        pre_ids = tok(pre_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                        suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                        emb_i = torch.cat([
                            embed_layer(pre_ids).to(AMP_DTYPE),
                            z_toks[ci : ci + 1],
                            embed_layer(suf_ids).to(AMP_DTYPE),
                            tgt_emb,
                        ], dim=1).squeeze(0)
                        ign = pre_ids.size(1) + z_toks.size(1) + suf_ids.size(1)
                    else:
                        p_str = build_text_only_prompt(c, sim)
                        p_ids = tok(p_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                        emb_i = torch.cat([embed_layer(p_ids).to(AMP_DTYPE), tgt_emb], dim=1).squeeze(0)
                        ign = p_ids.size(1)

                    lbl_i = torch.cat([
                        torch.full((ign,), -100, dtype=torch.long, device=device),
                        tgt_ids.squeeze(0),
                    ], dim=0)
                    w_i = torch.cat([
                        torch.zeros((ign,), dtype=torch.float32, device=device),
                        tgt_w,
                    ], dim=0)
                    m_i = torch.ones((emb_i.size(0),), dtype=torch.long, device=device)

                    b_embeds.append(emb_i)
                    b_labels.append(lbl_i)
                    b_weights.append(w_i)
                    b_masks.append(m_i)

                max_l = max(e.size(0) for e in b_embeds)
                D = b_embeds[0].size(1)
                pad_e = torch.zeros((len(b_embeds), max_l, D), dtype=AMP_DTYPE, device=device)
                pad_l = torch.full((len(b_embeds), max_l), -100, dtype=torch.long, device=device)
                pad_w = torch.zeros((len(b_embeds), max_l), dtype=torch.float32, device=device)
                pad_m = torch.zeros((len(b_embeds), max_l), dtype=torch.long, device=device)
                for ci, (e, l, w, m) in enumerate(zip(b_embeds, b_labels, b_weights, b_masks)):
                    pad_e[ci, : e.size(0)] = e
                    pad_l[ci, : l.size(0)] = l
                    pad_w[ci, : w.size(0)] = w
                    pad_m[ci, : m.size(0)] = m

                if not pad_e.requires_grad:
                    pad_e.requires_grad_(True)

                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    loss_raw = compute_masked_lm_weighted_loss(model, pad_e, pad_m, pad_l, pad_w)
                    loss = loss_raw / gacc

                loss.backward()
                ep_loss += float(loss_raw.item())
                loss_trace.append(float(loss_raw.item()))
                del pad_e, pad_l, pad_w, pad_m, loss_raw, loss
                n_steps_ep += 1

                if n_steps_ep % gacc == 0 or (st + bs) >= len(order):
                    torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()

            print(f"  Epoch {ep}/{cfg['slm_epochs']} | Weighted L_RCA = {ep_loss / max(n_steps_ep, 1):.4f}")

        # Disable gradient checkpointing & restore KV cache for fast evaluation
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
            model.base_model.config.use_cache = True
        model.eval()
        if projector is not None:
            projector.eval()

    # Save primary proposed adapter & projector
    if variant_name == "EdgePhyGraph-SLM (Ours, 7B)":
        model.save_pretrained(os.path.join(OUT_ROOT, "checkpoints", "edgephygraph_qlora_7b"))
        torch.save(projector.state_dict(), os.path.join(OUT_ROOT, "checkpoints", "projector_7b_joint.pt"))

    # Inference & Hardware Profiling
    embed_layer = model.get_input_embeddings()
    generations, ttft_list, full_ms_list, tok_s_list, power_list = [], [], [], [], []
    proj_ms_list = []

    for ei, s in enumerate(eval_s):
        with torch.no_grad():
            if mode == "graph_qlora":
                xp = torch.tensor(s["x_phy_norm"], dtype=torch.float32, device=device).unsqueeze(0)
                xc = torch.tensor(s["x_cyber_norm"], dtype=torch.float32, device=device).unsqueeze(0)
                g_out = gnn_model(xp, xc)
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                z_tok = projector(g_out["z_sub"], g_out["topk_idx"]).to(AMP_DTYPE)
                torch.cuda.synchronize()
                proj_ms_list.append((time.perf_counter() - tp0) * 1000.0)
                prob_i = float(torch.sigmoid(g_out["graph_logit"][0]).item())
                topk_i = g_out["topk_idx"][0].cpu().tolist()
                np_i = torch.sigmoid(g_out["node_logits"][0]).cpu().numpy()
                sus_i = sorted(np.where(np_i > n_th)[0].tolist())
                pre_s, suf_s = build_graph_prompt_parts(s, sim, prob_i, topk_i, sus_i, g_th)
                pre_ids = tok(pre_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                inp_emb = torch.cat([
                    embed_layer(pre_ids).to(AMP_DTYPE), z_tok, embed_layer(suf_ids).to(AMP_DTYPE)
                ], dim=1)
            else:
                p_str = build_text_only_prompt(s, sim)
                p_ids = tok(p_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                inp_emb = embed_layer(p_ids).to(AMP_DTYPE)

            attn_mask = torch.ones((1, inp_emb.size(1)), dtype=torch.long, device=device)

            # Measure TTFT (1-token prefill + first decode) on first 10 samples to save time
            if ei < 10:
                torch.cuda.synchronize()
                tf0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    _ = model.generate(
                        inputs_embeds=inp_emb, attention_mask=attn_mask,
                        max_new_tokens=1, do_sample=False, use_cache=True,
                        pad_token_id=tok.pad_token_id, eos_token_id=eos_ids,
                    )
                torch.cuda.synchronize()
                ttft_list.append((time.perf_counter() - tf0) * 1000.0)

            pw_before = sample_gpu_power_w()
            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                gen_ids = model.generate(
                    inputs_embeds=inp_emb, attention_mask=attn_mask,
                    max_new_tokens=cfg["slm_max_new_tokens"], do_sample=False, use_cache=True,
                    pad_token_id=tok.pad_token_id, eos_token_id=eos_ids,
                )
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - tg0) * 1000.0
            pw_after = sample_gpu_power_w()

            # transformers >=4.44 returns only newly generated tokens for inputs_embeds
            n_gen = int(gen_ids.size(1))
            txt = tok.decode(gen_ids[0], skip_special_tokens=True).strip()
            generations.append(txt)
            full_ms_list.append(elapsed_ms)
            tok_s_list.append(n_gen / max(elapsed_ms / 1000.0, 1e-4))
            if pw_before is not None and pw_after is not None:
                power_list.append(0.5 * (pw_before + pw_after))

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  [Done] Eval={len(eval_s)} | Mean RCA={np.mean(full_ms_list):.0f} ms | "
          f"TTFT={np.mean(ttft_list) if ttft_list else 0:.0f} ms | "
          f"Tok/s={np.mean(tok_s_list):.1f} | Peak VRAM={peak_vram:.2f} GB"
          + (f" | Power={np.mean(power_list):.1f} W" if power_list else ""))

    # Clean up VRAM thoroughly before next variant
    del model
    if projector is not None:
        del projector
    if "opt" in locals():
        del opt
    if "sched" in locals():
        del sched
    if "opt_params" in locals():
        del opt_params
    if "prep" in locals():
        del prep
    if "embed_layer" in locals():
        del embed_layer
    if reuse_base_model is None:
        del base_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [VRAM after cleanup] {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB allocated")

    return {
        "variant": variant_name,
        "model_id": model_id,
        "generations": generations,
        "ttft_ms": float(np.mean(ttft_list)) if ttft_list else float("nan"),
        "rca_ms": float(np.mean(full_ms_list)),
        "proj_ms": float(np.mean(proj_ms_list)) if proj_ms_list else 0.0,
        "tok_s": float(np.mean(tok_s_list)),
        "peak_vram_gb": float(peak_vram),
        "power_w": float(np.mean(power_list)) if power_list else float("nan"),
        "loss_trace": loss_trace,
    }


# Prepare stratified train/eval subsets on EVAL_CASE
slm_sim = DATASETS[EVAL_CASE]["sim"]
slm_gnn = BEST_MODELS[EVAL_CASE]
aligned_proj_state = {k: v.detach().cpu().clone() for k, v in BEST_PROJECTORS[EVAL_CASE].state_dict().items()}

slm_train_sub = make_stratified_subset(DATASETS[EVAL_CASE]["splits"]["train"], CONFIG["slm_max_train"], seed=42)
slm_eval_sub = make_stratified_subset(DATASETS[EVAL_CASE]["splits"]["test"], CONFIG["slm_eval_n"], seed=99)
print(f"\n[SLM Splits] Train={len(slm_train_sub)}, Eval={len(slm_eval_sub)} (stratified across scenarios)")

SLM_OUTPUTS = {}

# 1. Zero-Shot Base Qwen2.5-7B-Instruct (reuse already-loaded primary_slm_base if present)
_reuse = (primary_slm_base, tokenizer) if ("primary_slm_base" in globals() and primary_slm_base is not None) else None
SLM_OUTPUTS["Zero-Shot Qwen2.5-7B"] = train_and_eval_slm_variant(
    "Zero-Shot Qwen2.5-7B", PRIMARY_SLM_ID, slm_sim, slm_train_sub, slm_eval_sub,
    mode="zero_shot", reuse_base_model=_reuse,
)
# CRITICAL: delete _reuse tuple too so primary_slm_base's 5.5 GB 4-bit weights are actually freed!
_reuse = None
if "primary_slm_base" in globals() and primary_slm_base is not None:
    del primary_slm_base
    primary_slm_base = None
if "frozen_embed_weight" in globals() and frozen_embed_weight is not None:
    del frozen_embed_weight
    frozen_embed_weight = None
gc.collect()
torch.cuda.empty_cache()
print(f"[VRAM before QLoRA runs] {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB allocated")

# 2. Independent Text-Only QLoRA SLM (NO GNN tokens, NO GNN top-K hints)
SLM_OUTPUTS["Text-Only QLoRA (7B)"] = train_and_eval_slm_variant(
    "Text-Only QLoRA (7B)", PRIMARY_SLM_ID, slm_sim, slm_train_sub, slm_eval_sub,
    mode="text_qlora",
)

# 3. Ablation: EdgePhyGraph-SLM w/o InfoNCE alignment (fresh unaligned SwiGLU projector)
SLM_OUTPUTS["Ours w/o InfoNCE (7B)"] = train_and_eval_slm_variant(
    "Ours w/o InfoNCE (7B)", PRIMARY_SLM_ID, slm_sim, slm_train_sub, slm_eval_sub,
    gnn_model=slm_gnn, init_projector_state=None, proj_arch="swiglu", mode="graph_qlora",
)

# 4. Ablation: EdgePhyGraph-SLM (Linear projector)
SLM_OUTPUTS["Ours Linear-Proj (7B)"] = train_and_eval_slm_variant(
    "Ours Linear-Proj (7B)", PRIMARY_SLM_ID, slm_sim, slm_train_sub, slm_eval_sub,
    gnn_model=slm_gnn, init_projector_state=None, proj_arch="linear", mode="graph_qlora",
)

# 5. Proposed Full EdgePhyGraph-SLM (Qwen2.5-7B-Instruct + InfoNCE-aligned SwiGLU + QLoRA)
SLM_OUTPUTS["EdgePhyGraph-SLM (Ours, 7B)"] = train_and_eval_slm_variant(
    "EdgePhyGraph-SLM (Ours, 7B)", PRIMARY_SLM_ID, slm_sim, slm_train_sub, slm_eval_sub,
    gnn_model=slm_gnn, init_projector_state=aligned_proj_state, proj_arch="swiglu", mode="graph_qlora",
)

# 6. Optional Smaller Edge Backbone Scaling (Qwen2.5-3B-Instruct in full_paper mode)
for extra_id in CONFIG["slm_models"][1:]:
    label = f"EdgePhyGraph-SLM ({extra_id.split('/')[-1].replace('-Instruct', '')})"
    SLM_OUTPUTS[label] = train_and_eval_slm_variant(
        label, extra_id, slm_sim, slm_train_sub, slm_eval_sub,
        gnn_model=slm_gnn, init_projector_state=None, pre_align_projector=True,
        proj_arch="swiglu", mode="graph_qlora",
    )

print("\n[Cell 6 Complete] All SLM variants trained & evaluated.")
