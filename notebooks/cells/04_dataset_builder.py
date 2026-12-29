# ==============================================================================
# CELL 3: Stage 2 — Multi-Modal Tensor Builder, Chronological Splits & RCA Corpus
# ==============================================================================

ATTACK_SCENARIOS = {
    "sparse_ac",
    "line_overload",
    "load_redistribution",
    "slow_ramp",
    "partial_knowledge",
    "timing_mimicry",
}

SCENARIO_LIST = [
    "nominal",
    "wan_congestion",
    "n1_line_trip",
    "gen_outage",
    "steep_load_ramp",
    "sparse_ac",
    "line_overload",
    "load_redistribution",
    "slow_ramp",
    "partial_knowledge",
    "timing_mimicry",
]


def _incident_lines_for_buses(sim: CyberPhysicalGridSimulator, buses: list, max_lines: int = 3) -> list:
    lines = []
    seen = set()
    for b in buses:
        for nbr in sim.neighbors.get(b, []):
            pair = (min(b, nbr), max(b, nbr))
            if pair not in seen:
                seen.add(pair)
                lines.append(f"Line {pair[0]}-{pair[1]}")
            if len(lines) >= max_lines:
                return lines
    return lines


def format_rca_report(sim: CyberPhysicalGridSimulator, is_atk: int, ref: dict,
                      style_idx: int = 0) -> tuple:
    """
    Deterministic, simulator-grounded RCA corpus generator using a canonical,
    schema-constrained SCADA operator format (~65-80 tokens for fast edge decoding)
    with 100% exact factual alignment on every bus ID, line pair, gateway, and shift.
    Returns (rca_text, short_summary_for_alignment).
    """
    n_b = sim.n_buses
    if is_atk:
        mode = ref["scenario"]
        t_buses = ref["target_buses"]
        aff = ref["affected_buses"]
        c_gws = ref["compromised_gws"]
        gw_str = ", ".join(f"GW-{g}" for g in c_gws) if c_gws else "GW-0"
        pdc_ids = sorted(set(int(sim.gw_to_pdc[g]) for g in c_gws)) if c_gws else [0]
        pdc_str = ", ".join(f"PDC-{p}" for p in pdc_ids)
        dv_s, dv = ref["dv_sign"], ref["dv_pct"]
        dd_s, dd = ref["ddeg_sign"], ref["ddeg"]
        inc_lines = _incident_lines_for_buses(sim, t_buses, max_lines=3)
        lines_str = ", ".join(inc_lines) if inc_lines else "incident tie-lines"
        lead_line = inc_lines[0] if inc_lines else "incident tie-line"
        aff_preview = aff if sim.v2 else aff[:8]     # v1 text is kept as published; v2 cut-sets reach 15 buses

        if mode == "timing_mimicry":
            cyber_note = "sub-ms C37.118 jitter"
        elif mode == "partial_knowledge":
            cyber_note = "MitM jitter, TCP retx & leakage"
        else:
            cyber_note = "MitM jitter & RTT shift"

        summary = f"ALERT STEALTHY AC-FDIA {mode} target {t_buses} gateways {gw_str}"

        # Canonical, schema-constrained SCADA operator RCA format (~110-130 Qwen2.5 tokens; never truncated at 180)
        text = (
            f"[ALERT: STEALTHY AC-FDIA] Vector: {mode} | "
            f"Target Buses: {t_buses} | Cut-Set: {aff_preview} | "
            f"Ingress: {gw_str} via {pdc_str} ({cyber_note}) | "
            f"Bias: {dv_s}{dv:.1f}% V, {dd_s}{dd:.1f} deg on {lines_str} | "
            f"Mitigation: Isolate {gw_str}; switch Buses {t_buses} to redundant PMU; "
            f"clamp {lead_line} via AC-OPF."
        )
        return text, summary

    # Benign event / confounder
    conf = ref["scenario"]
    if conf == "wan_congestion":
        summary = "NORMAL benign wan_congestion high queue delay no FDIA"
        text = (
            "[NORMAL: BENIGN WAN CONGESTION] Status: No FDIA | "
            "Cyber: Elevated WAN queue delay, UDP drops, and TCP retx from cross-traffic; no localized MitM | "
            f"Physics: Balanced AC power flow across all {n_b} buses | "
            "Mitigation: Maintain nominal AC-OPF dispatch; apply WAN QoS for C37.118."
        )
    elif conf == "n1_line_trip":
        t_line = ref.get("tripped_line")
        summary = "NORMAL benign n1_line_trip branch outage clean cyber no FDIA"
        text = (
            "[NORMAL: BENIGN N-1 LINE CONTINGENCY] Status: No FDIA | "
            "Cyber: Nominal C37.118 jitter across all gateways | "
            f"Physics: Legitimate branch outage (line {t_line}); topology processor updated | "
            "Mitigation: Execute standard N-1 contingency reserve redispatch via AC-OPF."
        )
    elif conf == "gen_outage":
        summary = "NORMAL benign gen_outage curtailment clean cyber no FDIA"
        text = (
            "[NORMAL: BENIGN GENERATOR OUTAGE] Status: No FDIA | "
            "Cyber: Nominal C37.118 RTT residuals across all gateways | "
            "Physics: Legitimate generation curtailment absorbed by reserve | "
            "Mitigation: Redispatch spinning reserve via AC-OPF; no telemetry isolation."
        )
    elif conf == "steep_load_ramp":
        summary = "NORMAL benign steep_load_ramp demand rise clean cyber no FDIA"
        text = (
            "[NORMAL: BENIGN LOAD RAMP] Status: No FDIA | "
            "Cyber: Nominal network jitter; zero packet tampering | "
            "Physics: Coherent rapid demand increase tracked across SCADA/PMU sensors | "
            "Mitigation: Track demand ramp with standard AGC and AC-OPF dispatch."
        )
    else:
        summary = "NORMAL nominal grid operation healthy no FDIA"
        text = (
            "[NORMAL: NOMINAL OPERATION] Status: No FDIA | "
            f"Cyber: Nominal C37.118/DNP3 latency across GW-0..GW-{sim.n_gateways - 1} | "
            f"Physics: All {n_b} bus voltages and line flows within nominal limits | "
            "Mitigation: No operator action required."
        )
    return text, summary


def build_window_samples(sim: CyberPhysicalGridSimulator, ep_out: dict,
                         win_len: int = 15, stride: int = 5,
                         rep_idx: int = 0, split_name: str = "train") -> list:
    """
    Constructs aligned sliding-window tensors:
      - x_phy:   [N_bus, W, 6]  -> [Vm, Va, P_inj, Q_inj, freq_proxy, dP_bal]
      - x_cyber: [N_cyber, W, 8] -> [iat_mean, iat_std, drop_ratio, tcp_retx_rate,
                                     pkt_len_delta, byte_entropy, seq_gap, rtt_residual]
        (first N_gw rows are Substation Gateways; next N_pdc are Regional PDCs; last row is WAN Router)
    """
    step_meta = ep_out["step_meta"]
    rx_gw = ep_out["rx_gw_c37"]
    gw_retx = ep_out["gw_retx"]
    gw_drops = ep_out["gw_drops"]
    final_Ybus = ep_out["final_Ybus"]

    n_steps = len(step_meta)
    n_bus = sim.n_buses
    n_gw = sim.n_gateways
    n_cyb = sim.n_cyber_nodes
    dt = 1.0 / 30.0
    dt_ms = dt * 1000.0

    phy_seq = np.zeros((n_steps, n_bus, 6), dtype=np.float32)
    cyb_seq = np.zeros((n_steps, n_cyb, 8), dtype=np.float32)

    vm0, va0, pi0, qi0 = step_meta[0]["fallback_phy"]
    last_vm, last_va, last_pi, last_qi = vm0.copy(), va0.copy(), pi0.copy(), qi0.copy()
    prev_va = va0.copy()

    last_rx_time = [None for _ in range(n_gw)]
    last_rx_seq = [-1 for _ in range(n_gw)]
    iat_hist = [deque(maxlen=6) for _ in range(n_gw)]
    baseline_rtt_ms = [6.8 for _ in range(n_gw)]  # nominal LAN+WAN RTT

    for s in range(n_steps):
        meta = step_meta[s]
        Y_cur = final_Ybus if meta["Ybus_changed"] else sim.Ybus

        for g in range(n_gw):
            pkt = rx_gw.get((s, g))
            b_list = sim.gw_to_buses[g]
            drop_r = float(gw_drops.get((s, g), 0))
            retx_r = float(gw_retx.get((s, g), 0))

            if pkt is not None:
                vals = pkt["vals"]
                for r_i, b in enumerate(b_list):
                    last_vm[b], last_va[b], last_pi[b], last_qi[b] = vals[r_i]

                if last_rx_time[g] is not None:
                    iat_ms = (pkt["t_rx"] - last_rx_time[g]) * 1000.0
                else:
                    iat_ms = dt_ms
                iat_hist[g].append(iat_ms)
                last_rx_time[g] = pkt["t_rx"]

                seq_gap = float(max(0, pkt["seq"] - last_rx_seq[g] - 1)) if last_rx_seq[g] >= 0 else 0.0
                last_rx_seq[g] = pkt["seq"]

                len_delta = float(pkt["pkt_len"] - sim.gw_base_len_c37[g])
                ent = float(pkt["entropy"])
                rtt_res = float(pkt["rtt_ms"] - baseline_rtt_ms[g])
                # Slowly update rolling baseline on clean/initial steps
                if s < 15:
                    baseline_rtt_ms[g] = 0.85 * baseline_rtt_ms[g] + 0.15 * pkt["rtt_ms"]
            else:
                iat_ms = dt_ms * 1.5
                iat_hist[g].append(iat_ms)
                seq_gap = 1.0
                len_delta = 0.0
                ent = 4.5
                rtt_res = 12.0

            iat_arr = np.array(iat_hist[g], dtype=np.float32)
            cyb_seq[s, g] = [
                float(np.mean(iat_arr)),
                float(np.std(iat_arr)),
                drop_r,
                retx_r,
                len_delta,
                ent,
                seq_gap,
                rtt_res,
            ]

        # Aggregate Regional PDC & WAN Router node features from child gateways
        for p in range(sim.n_pdcs):
            child_gws = [g for g in range(n_gw) if int(sim.gw_to_pdc[g]) == p]
            cyb_seq[s, n_gw + p] = np.mean(cyb_seq[s, child_gws], axis=0)
        cyb_seq[s, n_gw + sim.n_pdcs] = np.mean(cyb_seq[s, :n_gw], axis=0)

        # Bus frequency proxy (Hz) and instantaneous Kirchhoff active-power balance residual
        dtheta = np.angle(np.exp(1j * (last_va - prev_va)))
        freq = np.clip(60.0 + dtheta / (2.0 * math.pi * dt), 55.0, 65.0)
        prev_va = last_va.copy()

        p_calc, _ = sim.ac_injections(last_vm, last_va, Ybus=Y_cur)
        dp_bal = last_pi - p_calc

        phy_seq[s, :, 0] = last_vm
        phy_seq[s, :, 1] = last_va
        phy_seq[s, :, 2] = last_pi
        phy_seq[s, :, 3] = last_qi
        phy_seq[s, :, 4] = freq
        phy_seq[s, :, 5] = dp_bal

    ep_id = ep_out.get("episode_id", f"{split_name}-{rep_idx}-{step_meta[0]['base_scenario']}")
    samples = []
    for w_i, end_s in enumerate(range(win_len, n_steps, stride)):
        start_s = end_s - win_len
        x_phy = np.transpose(phy_seq[start_s:end_s], (1, 0, 2))    # [N_bus, W, 6]
        x_cyb = np.transpose(cyb_seq[start_s:end_s], (1, 0, 2))    # [N_cyber, W, 8]

        mid_s = start_s + win_len // 2
        atk_steps = [step_meta[k] for k in range(mid_s, end_s) if step_meta[k]["atk_on"] == 1]
        is_atk = int(len(atk_steps) >= math.ceil((end_s - mid_s) * 0.6))
        if sim.v2:
            # v1 labels a window with up to 4 forged frames as clean. v2 asks "is the grid under
            # attack at the end of this window?" and drops windows where the answer is ambiguous.
            n_on = sum(step_meta[k]["atk_on"] for k in range(start_s, end_s))
            on_now = step_meta[end_s - 1]["atk_on"] == 1
            if (on_now and n_on < 3) or (not on_now and n_on > 0):
                continue
            is_atk = int(on_now)
            atk_steps = [step_meta[end_s - 1]] if on_now else []
        if is_atk:
            ref = atk_steps[-1]
            win_scenario = ref["scenario"]
        else:
            ref = dict(step_meta[end_s - 1])
            # Prevent attack-onset transition windows (y_graph=0) from carrying an attack scenario name
            if ref["scenario"] in ATTACK_SCENARIOS:
                ref["scenario"] = "nominal"
            win_scenario = ref["scenario"]

        y_node = np.zeros(n_bus, dtype=np.float32)
        if is_atk:
            y_node[ref["affected_buses"]] = 1.0

        style_idx = (rep_idx + w_i) % 3
        rca_text, short_summary = format_rca_report(sim, is_atk, ref, style_idx=style_idx)

        samples.append({
            "x_phy": x_phy,
            "x_cyber": x_cyb,
            "y_graph": is_atk,
            "y_node": y_node,
            "scenario": win_scenario,
            "base_scenario": ref["base_scenario"],
            "target_buses": list(ref["target_buses"]),
            "affected_buses": list(ref["affected_buses"]),
            "compromised_gws": list(ref["compromised_gws"]),
            "load_scale": float(ref["load_scale"]),
            "tripped_line": ref["tripped_line"],
            "ybus_changed": bool(ref["Ybus_changed"]),
            "dv_sign": ref["dv_sign"],
            "ddeg_sign": ref["ddeg_sign"],
            "rca_text": rca_text,
            "summary_text": short_summary,
            "rep_idx": rep_idx,
            "split": split_name,
            "episode_id": ep_id,
        })
        if sim.v2:
            last = step_meta[end_s - 1]
            atk = last["attack"]
            zero = np.zeros(n_bus)
            c_v, c_a = (atk["a_vm"], atk["a_va"]) if atk else (zero, zero)
            y_sup = np.zeros(n_bus, dtype=np.float32)
            if atk:
                y_sup[atk["support_buses"]] = 1.0
            samples[-1].update(
                topo_line=ref["tripped_line"] if ref["Ybus_changed"] else None,
                state_bias=np.stack([c_v, c_a], axis=-1).astype(np.float32),        # [N, 2] forged (dV, dtheta)
                y_support=y_sup,                                                     # buses whose state is biased
                forged_pq=np.stack([atk["a_p"], atk["a_q"]], axis=-1).astype(np.float32) if atk else np.zeros((n_bus, 2), np.float32),
                clean_last=np.stack(last["clean_state"], axis=-1).astype(np.float32),  # [N, 4] noise-free truth
            )
    return samples


def generate_case_dataset(case_name: str, cfg: dict, seed: int = 42) -> dict:
    """
    Generates complete leakage-free dataset for one IEEE bus system:
      - Strict repeat-level chronological split (train / val / test), every split
        containing ALL 11 scenarios with zero overlapping windows across splits.
      - Dedicated Zero-Day spatial/topological test split with held-out target bus
        cut-sets and unseen N-1 outaged line.
      - Train-only z-score normalization for X_phy and X_cyber.
    """
    t0 = time.time()
    sim = CyberPhysicalGridSimulator(case_name=case_name, snr_db=cfg["snr_db"], seed=seed)
    n_tr, n_va, n_te = cfg["train_reps"], cfg["val_reps"], cfg["test_reps"]
    assert n_tr + n_va + n_te == cfg["n_repeats"], "Repeat split counts must sum to n_repeats!"

    splits = {"train": [], "val": [], "test": [], "zeroday": []}
    for rep in range(cfg["n_repeats"]):
        if rep < n_tr:
            sp = "train"
        elif rep < n_tr + n_va:
            sp = "val"
        else:
            sp = "test"

        for sc_i, sc in enumerate(SCENARIO_LIST):
            t_buses = sim.attack_targets.get(sc, [])
            ep_seed = seed * 10000 + rep * 100 + sc_i
            ep_out = sim.run_episode(
                n_steps=cfg["steps_per_ep"],
                scenario_name=sc,
                target_buses=t_buses,
                rep_idx=rep,
                ep_seed=ep_seed,
            )
            ws = build_window_samples(
                sim, ep_out, win_len=cfg["window_len"], stride=cfg["window_stride"],
                rep_idx=rep, split_name=sp,
            )
            splits[sp].extend(ws)

    # Zero-Day Spatial & Topological Generalization Split (unseen targets + unseen N-1 line)
    unseen_line = sim.safe_n1_lines[-1]
    zd_scenarios = ["nominal", "wan_congestion", "n1_line_trip", "sparse_ac", "line_overload", "timing_mimicry"]
    for z_rep in range(cfg["zeroday_repeats"]):
        for sc_i, sc in enumerate(zd_scenarios):
            if sc in sim.attack_targets:
                t_buses = sim.zeroday_targets[sc_i % len(sim.zeroday_targets)]
            else:
                t_buses = []
            ep_seed = seed * 20000 + z_rep * 100 + sc_i
            ep_out = sim.run_episode(
                n_steps=cfg["steps_per_ep"],
                scenario_name=sc,
                target_buses=t_buses,
                rep_idx=cfg["n_repeats"] + z_rep,
                outage_line_override=unseen_line,
                ep_seed=ep_seed,
            )
            ws = build_window_samples(
                sim, ep_out, win_len=cfg["window_len"], stride=cfg["window_stride"],
                rep_idx=cfg["n_repeats"] + z_rep, split_name="zeroday",
            )
            splits["zeroday"].extend(ws)

    # Train-only z-score normalization (strict zero leakage)
    tr_phy = np.stack([s["x_phy"] for s in splits["train"]], axis=0)      # [M, N, W, 6]
    tr_cyb = np.stack([s["x_cyber"] for s in splits["train"]], axis=0)    # [M, Nc, W, 8]
    phy_mean = tr_phy.mean(axis=(0, 1, 2), keepdims=False).astype(np.float32)
    phy_std = (tr_phy.std(axis=(0, 1, 2), keepdims=False) + 1e-6).astype(np.float32)
    cyb_mean = tr_cyb.mean(axis=(0, 1, 2), keepdims=False).astype(np.float32)
    cyb_std = (tr_cyb.std(axis=(0, 1, 2), keepdims=False) + 1e-6).astype(np.float32)

    for sp_list in splits.values():
        for s in sp_list:
            s["x_phy_norm"] = ((s["x_phy"] - phy_mean) / phy_std).astype(np.float32)
            s["x_cyber_norm"] = ((s["x_cyber"] - cyb_mean) / cyb_std).astype(np.float32)

    stats = {
        "phy_mean": phy_mean, "phy_std": phy_std,
        "cyb_mean": cyb_mean, "cyb_std": cyb_std,
    }
    print(f"[{case_name}] Generated in {time.time() - t0:.1f}s | "
          f"Train={len(splits['train'])} (atk={100*np.mean([s['y_graph'] for s in splits['train']]):.1f}%), "
          f"Val={len(splits['val'])} (atk={100*np.mean([s['y_graph'] for s in splits['val']]):.1f}%), "
          f"Test={len(splits['test'])} (atk={100*np.mean([s['y_graph'] for s in splits['test']]):.1f}%), "
          f"ZeroDay={len(splits['zeroday'])} (atk={100*np.mean([s['y_graph'] for s in splits['zeroday']]):.1f}%)")

    # Verify Table II scenario coverage in test set (guards against the split bug!)
    test_sc_counts = pd.Series([s["scenario"] for s in splits["test"]]).value_counts().to_dict()
    print(f"[{case_name}] Test scenario counts: {test_sc_counts}")

    return {"sim": sim, "splits": splits, "stats": stats}


def fit_and_apply_scaler(splits: dict) -> dict:
    """
    Train-only z-score statistics, applied to every split in place. Physical channels are
    standardized per bus on clean training windows, so "large" means unusual for this bus
    rather than a big bus; the operator has this history for every bus, attacked or not.
    """
    tr_phy = np.stack([s["x_phy"] for s in splits["train"] if s["y_graph"] == 0], axis=0)
    tr_cyb = np.stack([s["x_cyber"] for s in splits["train"]], axis=0)
    stats = {
        "phy_mean": tr_phy.mean(axis=(0, 2))[:, None, :].astype(np.float32),              # [N, 1, 6]
        "phy_std": np.maximum(tr_phy.std(axis=(0, 2)), 1e-3)[:, None, :].astype(np.float32),
        "cyb_mean": tr_cyb.mean(axis=(0, 1, 2)).astype(np.float32),
        "cyb_std": (tr_cyb.std(axis=(0, 1, 2)) + 1e-3).astype(np.float32),
    }
    apply_scaler([s for sp in splits.values() for s in sp], stats)
    return stats


def apply_scaler(samples: list, stats: dict) -> list:
    for s in samples:
        s["x_phy_norm"] = ((s["x_phy"] - stats["phy_mean"]) / stats["phy_std"]).astype(np.float32)
        s["x_cyber_norm"] = ((s["x_cyber"] - stats["cyb_mean"]) / stats["cyb_std"]).astype(np.float32)
    return samples


def episode_plan_v2(cfg: dict, seed: int) -> list:
    """Every episode of a v2 dataset as an independent (split, scenario, seed) job, so generation parallelizes."""
    plan = []
    counts = [("train", cfg["train_reps"]), ("val", cfg["val_reps"]),
              ("test", cfg["test_reps"]), ("zeroday", cfg["zeroday_repeats"])]
    offset = 0
    for split, reps in counts:
        for rep in range(offset, offset + reps):
            for sc_i, sc in enumerate(SCENARIO_LIST):
                plan.append({"split": split, "rep": rep, "scenario": sc,
                             "ep_seed": int(np.random.SeedSequence([seed, rep, sc_i, len(split)]).generate_state(1)[0])})
        offset += reps
    return plan


def run_episode_job_v2(sim: CyberPhysicalGridSimulator, job: dict, cfg: dict, **kw) -> list:
    """Simulates one planned episode and returns its labelled windows."""
    ep = sim.run_episode(cfg["steps_per_ep"], job["scenario"], [], rep_idx=job["rep"],
                         ep_seed=job["ep_seed"], heldout=(job["split"] == "zeroday"), **kw)
    ep["episode_id"] = f"{job['split']}-{job['rep']}-{job['scenario']}"
    return build_window_samples(sim, ep, win_len=cfg["window_len"], stride=cfg["window_stride"],
                                rep_idx=job["rep"], split_name=job["split"])


def assemble_case_dataset_v2(sim: CyberPhysicalGridSimulator, windows: list) -> dict:
    splits = {"train": [], "val": [], "test": [], "zeroday": []}
    for s in windows:
        splits[s["split"]].append(s)
    return {"sim": sim, "splits": splits, "stats": fit_and_apply_scaler(splits)}


def generate_case_dataset_v2(case_name: str, cfg: dict, seed: int = 42) -> dict:
    """
    Hardened dataset (see CyberPhysicalGridSimulator, benchmark="v2"). Splits are by whole
    episode; "zeroday" uses targets and N-1 lines that no train/val/test episode can draw.
    """
    t0 = time.time()
    sim = CyberPhysicalGridSimulator(case_name=case_name, snr_db=cfg["snr_db"], seed=seed, benchmark="v2")
    windows = []
    for job in episode_plan_v2(cfg, seed):
        windows.extend(run_episode_job_v2(sim, job, cfg))
    ds = assemble_case_dataset_v2(sim, windows)
    print(f"[{case_name}] v2 generated in {time.time() - t0:.1f}s | " + ", ".join(
        f"{k}={len(v)} (atk={100 * np.mean([s['y_graph'] for s in v]):.1f}%)" for k, v in ds["splits"].items()))
    return ds


def serialize_raw_telemetry_text(sample: dict, sim: CyberPhysicalGridSimulator) -> str:
    """
    Fair, UNCONFOUNDED text serialization of raw received physical & cyber telemetry
    for Zero-Shot and Text-Only QLoRA SLM baselines (NO GNN outputs, NO top-K hints!).
    """
    xp = sample["x_phy"]    # [N, W, 6] -> [Vm, Va, P, Q, freq, dP_bal]
    xc = sample["x_cyber"]  # [Nc, W, 8] -> [iat_m, iat_s, drop, retx, len_d, ent, seq_g, rtt_res]
    last_p = xp[:, -1, :]
    vm, dp = last_p[:, 0], last_p[:, 5]
    top_dp_idx = np.argsort(np.abs(dp))[-4:][::-1].tolist()
    top_dv_idx = np.argsort(np.abs(vm - 1.0))[-4:][::-1].tolist()
    gw_rtt = xc[:sim.n_gateways, :, 7].mean(axis=1)
    gw_jit = xc[:sim.n_gateways, :, 1].mean(axis=1)
    gw_drp = xc[:sim.n_gateways, :, 2].mean(axis=1)
    gw_rtx = xc[:sim.n_gateways, :, 3].mean(axis=1)

    gw_str = "; ".join(
        f"GW-{g}: rtt_res={gw_rtt[g]:+.2f}ms, jit={gw_jit[g]:.2f}ms, drop={gw_drp[g]:.2f}, retx={gw_rtx[g]:.2f}"
        for g in range(sim.n_gateways)
    )
    dp_str = ", ".join(f"Bus {b}: {dp[b]:+.4f}" for b in top_dp_idx)
    vm_str = ", ".join(f"Bus {b}: {vm[b]:.3f}pu" for b in top_dv_idx)
    return (
        f"Grid: {sim.case_name.upper()} ({sim.n_buses} buses). "
        f"Vm range=[{vm.min():.3f}, {vm.max():.3f}] pu; Peak |Vm-1|: {vm_str}. "
        f"Top |dP_bal| (pu): {dp_str}. "
        f"Cyber Gateways: {gw_str}."
    )


# Generate datasets for all configured IEEE bus systems
DATASETS = {}
dataset_summary_rows = []
for cname in CONFIG["cases"]:
    _gen = generate_case_dataset_v2 if CONFIG.get("benchmark", "v1") == "v2" else generate_case_dataset
    DATASETS[cname] = _gen(cname, CONFIG, seed=BASE_SEED)
    for sp_name, sp_list in DATASETS[cname]["splits"].items():
        dataset_summary_rows.append({
            "Grid": cname.upper(),
            "Split": sp_name,
            "Total_Windows": len(sp_list),
            "Attack_Windows": int(sum(s["y_graph"] for s in sp_list)),
            "Benign_Windows": int(sum(1 - s["y_graph"] for s in sp_list)),
            "Attack_Ratio_pct": round(100.0 * np.mean([s["y_graph"] for s in sp_list]), 1),
        })

df_dataset_summary = pd.DataFrame(dataset_summary_rows)
df_dataset_summary.to_csv(os.path.join(OUT_ROOT, "tables", "table2_dataset_splits.csv"), index=False)
print("\n=== TABLE II: Dataset Split Summary ===")
print(df_dataset_summary.to_string(index=False))
