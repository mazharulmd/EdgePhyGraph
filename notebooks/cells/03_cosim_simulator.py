# ==============================================================================
# CELL 2: Stage 1 — Cyber-Physical Co-Simulator (Pandapower + SimPy + C37.118)
# ==============================================================================

def sample_gpu_power_w():
    if not HAS_NVML or NVML_HANDLE is None:
        return None
    try:
        return float(pynvml.nvmlDeviceGetPowerUsage(NVML_HANDLE)) / 1000.0
    except Exception:
        return None


def compute_byte_entropy(buf: bytes) -> float:
    if not buf:
        return 0.0
    arr = np.frombuffer(buf, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / float(len(buf))
    return float(-np.sum(probs * np.log2(probs)))


def pack_c37118_gateway_frame(seq: int, gw_id: int, bus_indices: list,
                              vm: np.ndarray, va: np.ndarray,
                              p_inj: np.ndarray, q_inj: np.ndarray,
                              proto: str = "C37.118") -> bytes:
    """
    Packs an authentic binary gateway concentrator frame WITHOUT any ground-truth
    tampering bit (eliminates wire-level label leakage into byte entropy).
      - C37.118 UDP: SYNC(0xAA01), FRAMESIZE, IDCODE, SOC/SEQ, STAT(0x0000),
                     N * (Vm, Va, P, Q) float32, CRC32.
      - DNP3 TCP:    START(0x0564), LEN, CTRL(0x44), DST, SRC, SEQ,
                     N * (Vm, P, Q) float32, CRC32.
    """
    n_m = len(bus_indices)
    payload_parts = []
    if proto == "C37.118":
        for b in bus_indices:
            payload_parts.append(
                struct.pack("!ffff", float(vm[b]), float(va[b]), float(p_inj[b]), float(q_inj[b]))
            )
        body = b"".join(payload_parts)
        frame_size = 12 + len(body) + 4
        # Standard STAT = 0x0000 (good measurement, no label flag!)
        hdr = struct.pack("!HHHIH", 0xAA01, frame_size, gw_id, seq & 0xFFFFFFFF, 0x0000)
        raw = hdr + body
    else:
        for b in bus_indices:
            payload_parts.append(
                struct.pack("!fff", float(vm[b]), float(p_inj[b]), float(q_inj[b]))
            )
        body = b"".join(payload_parts)
        hdr = struct.pack("!HBBHHI", 0x0564, min(255, 8 + len(body)), 0x44, 100, gw_id, seq & 0xFFFFFFFF)
        raw = hdr + body
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    return raw + struct.pack("!I", crc)


def unpack_c37118_gateway_frame(buf: bytes, proto: str = "C37.118"):
    """Unpacks gateway frame into header fields and float32 measurement array."""
    if proto == "C37.118":
        sync, fsize, gw_id, seq, stat = struct.unpack("!HHHIH", buf[:12])
        body = buf[12:-4]
        vals = np.frombuffer(body, dtype=">f4").reshape(-1, 4).astype(np.float64)
        return gw_id, seq, vals  # columns: [vm, va, p_inj, q_inj]
    else:
        start, flen, ctrl, dst, gw_id, seq = struct.unpack("!HBBHHI", buf[:12])
        body = buf[12:-4]
        vals = np.frombuffer(body, dtype=">f4").reshape(-1, 3).astype(np.float64)
        return gw_id, seq, vals  # columns: [vm, p_inj, q_inj]


def diurnal_load_curve(t_norm: float, rep_idx: int, rng: np.random.Generator) -> float:
    """
    Realistic multi-harmonic diurnal utility load trajectory (morning ramp, midday
    plateau, evening peak, night trough) shifted per repeat to ensure non-stationary
    chronological splits across train/val/test.
    """
    phase = 2.0 * math.pi * ((t_norm * 0.25) + (rep_idx * 0.17))
    base = 0.94 + 0.11 * math.sin(phase - 0.6) + 0.04 * math.sin(2.0 * phase + 0.4)
    return float(np.clip(base + rng.normal(0.0, 0.003), 0.78, 1.16))


class CyberPhysicalGridSimulator:
    """
    Couples nonlinear AC Power Flow (Pandapower) with a discrete-event SG-IIoT network
    (SimPy) transporting dual-protocol binary frames (IEEE C37.118 UDP + DNP3 TCP)
    across topologically contiguous Substation Edge Gateways -> Regional PDCs -> WAN -> SCADA CC.

    Includes:
      - Exact external-bus-aligned Y_bus from makeYbus with runtime Kirchhoff verification.
      - Fast vectorized analytical Gauss-Newton AC WLS State Estimation + Chi-Square BDD.
      - 6 stealthy AC-FDIA modes + 4 benign confounders + nominal operation.
    """

    def __init__(self, case_name: str = "ieee39", snr_db: float = 35.0, seed: int = 42):
        self.case_name = case_name
        self.snr_db = float(snr_db)
        self.rng = np.random.default_rng(seed)

        self.net = pn.case39() if case_name == "ieee39" else pn.case118()
        # Ensure thermal limits exist for AC-OPF checks
        if "max_loading_percent" not in self.net.line.columns or self.net.line["max_loading_percent"].isna().any():
            self.net.line["max_loading_percent"] = 100.0
        self.net.line["max_i_ka"] = self.net.line["max_i_ka"].fillna(1.5).clip(lower=0.4)

        self.base_p = self.net.load["p_mw"].to_numpy().copy()
        self.base_q = self.net.load["q_mvar"].to_numpy().copy()
        self.base_line_status = self.net.line["in_service"].to_numpy().copy()
        self.base_gen_status = self.net.gen["in_service"].to_numpy().copy() if len(self.net.gen) > 0 else np.array([])
        self.base_gen_p = self.net.gen["p_mw"].to_numpy().copy() if len(self.net.gen) > 0 else np.array([])

        pp.runpp(self.net, algorithm="nr", enforce_q_lims=False, init="flat")
        self.bus_ids = self.net.bus.index.to_numpy()
        self.bus_lookup = {int(b): i for i, b in enumerate(self.bus_ids)}
        self.n_buses = len(self.bus_ids)
        slack_ext = int(self.net.ext_grid["bus"].iloc[0])
        self.slack_bus = self.bus_lookup[slack_ext]
        self.non_slack = np.array([i for i in range(self.n_buses) if i != self.slack_bus], dtype=np.int64)
        self.sn_mva = float(self.net.sn_mva)

        # Build exact Y_bus aligned to self.bus_ids
        self.Ybus, self.G, self.B = self._build_aligned_ybus(self.net)
        vm0 = self.net.res_bus["vm_pu"].to_numpy()
        va0 = np.deg2rad(self.net.res_bus["va_degree"].to_numpy())
        pi0 = -self.net.res_bus["p_mw"].to_numpy() / self.sn_mva
        qi0 = -self.net.res_bus["q_mvar"].to_numpy() / self.sn_mva
        pc0, qc0 = self.ac_injections(vm0, va0)
        err_pq = max(float(np.max(np.abs(pc0 - pi0))), float(np.max(np.abs(qc0 - qi0))))
        print(f"[{case_name}] Buses={self.n_buses}, Lines={len(self.net.line)}, "
              f"Slack={self.slack_bus}, Ybus Kirchhoff mismatch={err_pq:.2e} p.u.")
        if err_pq > 5e-2:
            print(f"[Warning] Non-trivial Ybus mismatch ({err_pq:.3f} p.u.); check shunt/trafo scaling.")

        # Identify zero-injection buses (for Load-Redistribution FDIA preservation)
        self.zero_inj_mask = (np.abs(pi0) < 1e-3) & (np.abs(qi0) < 1e-3)
        self.load_bus_indices = [
            self.bus_lookup[int(b)] for b in self.net.load["bus"].unique()
            if self.bus_lookup[int(b)] != self.slack_bus
        ]

        # Build physical adjacency & dense [N, N, 4] admittance tensor
        self.phy_adj, self.phy_edge_mat = self._extract_physical_topology(self.net, self.G, self.B)
        self.neighbors = {
            i: [j for j in range(self.n_buses) if i != j and self.phy_adj[i, j] > 0]
            for i in range(self.n_buses)
        }
        self.valid_edges = set()
        for u in range(self.n_buses):
            for v in self.neighbors[u]:
                self.valid_edges.add((u, v))
                self.valid_edges.add((v, u))

        # Topologically contiguous BFS-partitioned Substation Edge Gateways + Regional PDCs + WAN Router
        self.n_gateways = 6 if case_name == "ieee39" else 10
        self.n_pdcs = 2 if case_name == "ieee39" else 3
        self.bus_to_gw = self._partition_contiguous_gateways(self.n_gateways)
        self.gw_to_buses = {
            g: [i for i in range(self.n_buses) if int(self.bus_to_gw[i]) == g]
            for g in range(self.n_gateways)
        }
        self.gw_to_pdc = np.array([g % self.n_pdcs for g in range(self.n_gateways)], dtype=np.int64)
        self.n_cyber_nodes = self.n_gateways + self.n_pdcs + 1  # GWs + PDCs + WAN Router
        self.cyber_adj = self._build_cyber_adjacency()

        # Baseline nominal frame lengths per gateway (for pkt_len_delta)
        self.gw_base_len_c37 = {
            g: 16 + 16 * len(self.gw_to_buses[g]) for g in range(self.n_gateways)
        }

        # Select safe N-1 candidate lines (never island the grid) and non-slack gen outage candidate
        self.safe_n1_lines = self._find_safe_n1_lines(max_find=6)
        self.safe_gen_idx = self._find_safe_gen()

        # Choose topologically tight attack target sets (train/val/test vs held-out zero-day)
        self.attack_targets, self.zeroday_targets = self._select_attack_target_sets()

        # Keep clean baseline snapshot for fast restoration
        self.clean_net_snapshot = copy.deepcopy(self.net)

    def _build_aligned_ybus(self, net):
        """Extracts Y_bus aligned to self.bus_ids, resilient to pandapower 2.x and 3.x."""
        ppc = net._ppc
        base_mva = float(ppc["baseMVA"])
        ppc_idx = net._pd2ppc_lookups["bus"][self.bus_ids]
        vm_r = net.res_bus["vm_pu"].to_numpy()
        va_r = np.deg2rad(net.res_bus["va_degree"].to_numpy())
        pi_r = -net.res_bus["p_mw"].to_numpy() / self.sn_mva
        qi_r = -net.res_bus["q_mvar"].to_numpy() / self.sn_mva
        vc = vm_r * np.exp(1j * va_r)

        candidates = []
        try:
            y_sparse, _, _ = makeYbus(base_mva, ppc["bus"].copy(), ppc["branch"].copy())
            candidates.append(y_sparse.toarray()[np.ix_(ppc_idx, ppc_idx)])
        except Exception:
            pass
        try:
            y_int = ppc["internal"]["Ybus"].toarray()
            if y_int.shape[0] >= len(self.bus_ids):
                candidates.append(y_int[: len(self.bus_ids), : len(self.bus_ids)])
        except Exception:
            pass

        best_y, best_err = None, float("inf")
        for yc in candidates:
            sc = vc * np.conj(yc @ vc)
            err = max(float(np.max(np.abs(sc.real - pi_r))), float(np.max(np.abs(sc.imag - qi_r))))
            if err < best_err:
                best_err = err
                best_y = yc
        if best_y is None:
            raise RuntimeError("Could not extract Y_bus from pandapower network.")
        return best_y, best_y.real.copy(), best_y.imag.copy()

    def _extract_physical_topology(self, net, G, B):
        adj = np.zeros((self.n_buses, self.n_buses), dtype=np.float32)
        edge_mat = np.zeros((self.n_buses, self.n_buses, 4), dtype=np.float32)
        for _, row in net.line.iterrows():
            if not bool(row["in_service"]):
                continue
            u = self.bus_lookup[int(row["from_bus"])]
            v = self.bus_lookup[int(row["to_bus"])]
            g_uv, b_uv = float(G[u, v]), float(B[u, v])
            y_mag = math.hypot(g_uv, b_uv)
            vn_kv = float(net.bus.loc[int(row["from_bus"]), "vn_kv"])
            s_max_pu = (math.sqrt(3.0) * vn_kv * float(row["max_i_ka"])) / max(self.sn_mva, 1.0)
            adj[u, v] = 1.0
            adj[v, u] = 1.0
            edge_mat[u, v, 0] = g_uv
            edge_mat[u, v, 1] = b_uv
            edge_mat[u, v, 2] = y_mag
            edge_mat[u, v, 3] += s_max_pu
            edge_mat[v, u] = edge_mat[u, v]
        # Include transformers and any remaining coupled branches in Y_bus
        for u in range(self.n_buses):
            for v in range(u + 1, self.n_buses):
                if adj[u, v] == 0.0 and (abs(G[u, v]) > 1e-6 or abs(B[u, v]) > 1e-6):
                    g_uv, b_uv = float(G[u, v]), float(B[u, v])
                    feat = [g_uv, b_uv, math.hypot(g_uv, b_uv), 2.0]
                    adj[u, v] = 1.0
                    adj[v, u] = 1.0
                    edge_mat[u, v] = feat
                    edge_mat[v, u] = feat
        return adj, edge_mat

    def _partition_contiguous_gateways(self, k: int) -> np.ndarray:
        """Greedy multi-source BFS partitioning so each substation gateway monitors a contiguous region."""
        # Pick k well-spaced seed buses using farthest-point BFS
        def bfs_dist(src):
            dist = np.full(self.n_buses, 10 ** 6, dtype=np.int64)
            dist[src] = 0
            q = deque([src])
            while q:
                u = q.popleft()
                for v in self.neighbors[u]:
                    if dist[v] > dist[u] + 1:
                        dist[v] = dist[u] + 1
                        q.append(v)
            return dist

        seeds = [0]
        min_d = bfs_dist(0)
        for _ in range(1, k):
            nxt = int(np.argmax(min_d))
            seeds.append(nxt)
            min_d = np.minimum(min_d, bfs_dist(nxt))

        assign = np.full(self.n_buses, -1, dtype=np.int64)
        queues = [deque([s]) for s in seeds]
        for g, s in enumerate(seeds):
            assign[s] = g

        # Round-robin BFS expansion for balanced, contiguous gateway clusters
        active = True
        while active:
            active = False
            for g in range(k):
                expanded = False
                while queues[g] and not expanded:
                    u = queues[g].popleft()
                    for v in self.neighbors[u]:
                        if assign[v] == -1:
                            assign[v] = g
                            queues[g].append(v)
                            expanded = True
                            active = True
                            break
        # Fallback for any isolated node
        for i in range(self.n_buses):
            if assign[i] == -1:
                assign[i] = i % k
        return assign

    def _build_cyber_adjacency(self) -> np.ndarray:
        m = self.n_cyber_nodes
        adj = np.eye(m, dtype=np.float32)
        router_idx = self.n_gateways + self.n_pdcs
        for g in range(self.n_gateways):
            pdc_idx = self.n_gateways + int(self.gw_to_pdc[g])
            adj[g, pdc_idx] = 1.0
            adj[pdc_idx, g] = 1.0
        for p in range(self.n_pdcs):
            pdc_idx = self.n_gateways + p
            adj[pdc_idx, router_idx] = 1.0
            adj[router_idx, pdc_idx] = 1.0
        return adj

    def _find_safe_n1_lines(self, max_find: int = 6) -> list:
        safe = []
        test_net = copy.deepcopy(self.net)
        for line_idx in test_net.line.index:
            test_net.line.loc[line_idx, "in_service"] = False
            try:
                pp.runpp(test_net, algorithm="nr", enforce_q_lims=False, init="flat")
                safe.append(int(line_idx))
            except Exception:
                pass
            test_net.line.loc[line_idx, "in_service"] = True
            if len(safe) >= max_find:
                break
        return safe if safe else [int(self.net.line.index[0])]

    def _find_safe_gen(self):
        if len(self.net.gen) == 0:
            return None
        order = np.argsort(self.net.gen["p_mw"].to_numpy())
        mid_idx = int(self.net.gen.index[order[len(order) // 3]])
        return mid_idx

    def _select_attack_target_sets(self):
        """Selects 6 distinct contiguous target pairs/triples for regular scenarios + 3 held-out zero-day sets."""
        candidates = []
        used_centers = set()
        for i in range(self.n_buses):
            if i == self.slack_bus or i in used_centers:
                continue
            nbrs = [j for j in self.neighbors[i] if j != self.slack_bus and j not in used_centers]
            if len(nbrs) >= 2:
                cluster = sorted([i, nbrs[0]])
                candidates.append(cluster)
                used_centers.add(i)
                used_centers.add(nbrs[0])
        if len(candidates) < 9:
            # Fill with distinct pairs allowing light overlap if grid is tiny
            for i in range(1, self.n_buses - 1):
                if i == self.slack_bus:
                    continue
                nbrs = [j for j in self.neighbors[i] if j != self.slack_bus]
                if nbrs:
                    c = sorted([i, nbrs[0]])
                    if c not in candidates:
                        candidates.append(c)
                if len(candidates) >= 9:
                    break
        regular = {
            "sparse_ac": candidates[0],
            "line_overload": candidates[1],
            "load_redistribution": candidates[2],
            "slow_ramp": candidates[3],
            "partial_knowledge": candidates[4],
            "timing_mimicry": candidates[5],
        }
        zeroday = [candidates[6], candidates[7], candidates[8]]
        return regular, zeroday

    def ac_injections(self, vm: np.ndarray, va: np.ndarray, Ybus=None):
        """Exact nonlinear AC bus power injections P_i(V, theta), Q_i(V, theta) in p.u."""
        Y = self.Ybus if Ybus is None else Ybus
        vc = vm * np.exp(1j * va)
        ic = Y @ vc
        sc = vc * np.conj(ic)
        return sc.real, sc.imag

    def measurement_sigma(self, vm_ref: np.ndarray, p_ref: np.ndarray, q_ref: np.ndarray, snr_db: float):
        """SNR-matched Gaussian measurement standard deviations (calibrated R = diag(sigma^2))."""
        rel = 10.0 ** (-snr_db / 20.0)
        sig_v = np.maximum(np.abs(vm_ref) * rel, 2e-3)
        sig_a = np.full_like(vm_ref, max(rel * 0.1, 1e-3))
        sig_p = np.maximum(np.abs(p_ref) * rel, 5e-3)
        sig_q = np.maximum(np.abs(q_ref) * rel, 5e-3)
        return sig_v, sig_a, sig_p, sig_q

    def compute_ac_stealth_fdia(self, vm: np.ndarray, va: np.ndarray, target_buses: list,
                                attack_mode: str, progress: float, Ybus=None) -> dict:
        """
        Computes exact nonlinear AC stealthy FDIA vector:
            a = h(x_hat + c) - h(x_hat)
        with operational plausibility bounds (0.92 <= V <= 1.08 p.u.), slack exclusion,
        and zero-injection / zero-sum projection for load_redistribution.
        """
        Y = self.Ybus if Ybus is None else Ybus
        c_vm = np.zeros(self.n_buses, dtype=np.float64)
        c_va = np.zeros(self.n_buses, dtype=np.float64)
        ramp = min(max(0.10 + 0.90 * progress, 0.10), 1.0) if attack_mode == "slow_ramp" else 1.0

        valid_targets = [b for b in target_buses if b != self.slack_bus]
        for k_i, b in enumerate(valid_targets):
            if attack_mode in ("sparse_ac", "slow_ramp", "partial_knowledge", "timing_mimicry"):
                c_vm[b] = 0.042 * ramp
                c_va[b] = np.deg2rad(6.2 * ramp)
            elif attack_mode == "line_overload":
                c_vm[b] = -0.032 * ramp
                c_va[b] = np.deg2rad(-9.0 * ramp)
            elif attack_mode == "load_redistribution":
                # Opposite-sign angle bias across load pair keeps net injection near balanced
                sign = 1.0 if (k_i % 2 == 0) else -1.0
                c_va[b] = sign * np.deg2rad(5.0 * ramp)
                c_vm[b] = sign * 0.015 * ramp

        vm_adv = np.clip(vm + c_vm, 0.92, 1.08)
        va_adv = va + c_va
        p0, q0 = self.ac_injections(vm, va, Ybus=Y)
        p1, q1 = self.ac_injections(vm_adv, va_adv, Ybus=Y)

        a_p = p1 - p0
        a_q = q1 - q0

        # For load_redistribution, opposite-sign angle shifts preserve Kirchhoff balance
        # while redistributing net injections across adjacent buses (and remain BDD-stealthy).
        if attack_mode == "load_redistribution" and np.any(self.zero_inj_mask):
            # Only suppress sub-numerical noise on zero-injection buses; preserve exact AC stealthiness
            a_p = np.where(self.zero_inj_mask & (np.abs(a_p) < 1e-4), 0.0, a_p)
            a_q = np.where(self.zero_inj_mask & (np.abs(a_q) < 1e-4), 0.0, a_q)

        a_vm = vm_adv - vm
        a_va = c_va

        aff_set = set(np.where((np.abs(a_p) > 1e-4) | (np.abs(a_q) > 1e-4))[0].tolist())
        aff_set.update(valid_targets)
        affected = sorted(aff_set)

        return {
            "a_vm": a_vm,
            "a_va": a_va,
            "a_p": a_p,
            "a_q": a_q,
            "affected_buses": affected,
            "target_buses": valid_targets,
            "dv_pct": float(np.max(np.abs(a_vm)) * 100.0) if len(a_vm) else 0.0,
            "dv_sign": "+" if float(np.sum(a_vm)) >= 0 else "-",
            "ddeg": float(np.max(np.abs(np.rad2deg(a_va)))) if len(a_va) else 0.0,
            "ddeg_sign": "+" if float(np.sum(a_va)) >= 0 else "-",
        }

    def verify_bdd_stealth(self, vm_rx: np.ndarray, p_inj_rx: np.ndarray, q_inj_rx: np.ndarray,
                           snr_db: float = None, alpha: float = 0.05, Ybus=None) -> tuple:
        """
        Fast vectorized analytical Gauss-Newton AC WLS State Estimation + Chi-Square BDD.
        Returns (alarm_bool, j_stat, tau).
        """
        Y = self.Ybus if Ybus is None else Ybus
        snr = self.snr_db if snr_db is None else snr_db
        N = self.n_buses
        ns = self.non_slack
        n_ns = len(ns)

        sig_v, _, sig_p, sig_q = self.measurement_sigma(vm_rx, p_inj_rx, q_inj_rx, snr)
        w = 1.0 / np.concatenate([sig_v, sig_p, sig_q]) ** 2
        z = np.concatenate([vm_rx, p_inj_rx, q_inj_rx])

        vm_est = np.clip(vm_rx.astype(np.float64).copy(), 0.85, 1.15)
        va_est = np.zeros(N, dtype=np.float64)
        eye_v = np.eye(N, dtype=np.float64)
        eye_reg = 1e-6 * np.eye(n_ns + N, dtype=np.float64)

        for _ in range(12):
            vc = vm_est * np.exp(1j * va_est)
            vnorm = vc / np.maximum(vm_est, 1e-6)
            ic = Y @ vc
            sc = vc * np.conj(ic)
            h = np.concatenate([vm_est, sc.real, sc.imag])
            r = z - h
            if np.max(np.abs(r)) < 1e-5:
                break

            # Analytical MATPOWER dSbus_dV Jacobian
            dS_dVm = (vc[:, None] * np.conj(Y * vnorm[None, :])) + np.diag(np.conj(ic) * vnorm)
            dS_dVa = 1j * vc[:, None] * (np.diag(np.conj(ic)) - np.conj(Y * vc[None, :]))

            H = np.zeros((3 * N, n_ns + N), dtype=np.float64)
            H[:N, n_ns:] = eye_v
            H[N : 2 * N, :n_ns] = dS_dVa.real[:, ns]
            H[N : 2 * N, n_ns:] = dS_dVm.real
            H[2 * N :, :n_ns] = dS_dVa.imag[:, ns]
            H[2 * N :, n_ns:] = dS_dVm.imag

            htw = H.T * w[None, :]
            g_mat = htw @ H + eye_reg
            try:
                dx = np.linalg.solve(g_mat, htw @ r)
            except np.linalg.LinAlgError:
                return True, 1e9, 1.0
            dx = np.clip(dx, -0.35, 0.35)
            va_est[ns] += dx[:n_ns]
            vm_est = np.clip(vm_est + dx[n_ns:], 0.75, 1.25)
            if np.max(np.abs(dx)) < 1e-6:
                break

        pf, qf = self.ac_injections(vm_est, va_est, Ybus=Y)
        res = z - np.concatenate([vm_est, pf, qf])
        j_obj = float(np.sum((res ** 2) * w))
        dof = 3 * N - (2 * N - 1)
        tau = float(chi2.ppf(1.0 - alpha, df=dof))
        return bool(j_obj > tau), j_obj, tau

    def run_episode(self, n_steps: int, scenario_name: str, target_buses: list,
                    rep_idx: int = 0, snr_override: float = None,
                    outage_line_override: int = None, ep_seed: int = None):
        """
        Simulates one synchronized 30 Hz cyber-physical episode using gateway-concentrated
        IEEE C37.118 (UDP) + DNP3 (TCP with retransmission) framing over SimPy.
        """
        rng = self.rng if ep_seed is None else np.random.default_rng(ep_seed)
        snr_active = self.snr_db if snr_override is None else float(snr_override)

        # Reset network cleanly for this episode (never mutate across episodes!)
        net = copy.deepcopy(self.clean_net_snapshot)
        is_attack_scenario = scenario_name in (
            "sparse_ac", "line_overload", "load_redistribution",
            "slow_ramp", "partial_knowledge", "timing_mimicry"
        )
        attack_mode = scenario_name if is_attack_scenario else "none"
        confounder = scenario_name if not is_attack_scenario else "none"

        atk_start = int(0.30 * n_steps)
        atk_end = int(0.76 * n_steps)
        event_step = int(0.35 * n_steps)

        env = simpy.Environment()
        wan_bps = 10e6
        wan_link = simpy.Resource(env, capacity=1)
        dt = 1.0 / 30.0
        duration_s = n_steps * dt

        rx_gw_c37 = {}   # (seq, gw_id) -> received dict
        gw_retx = defaultdict(int)     # (seq, gw_id) -> TCP retransmission count
        gw_drops = defaultdict(int)    # (seq, gw_id) -> UDP drop count
        step_meta = {}
        active_Ybus = self.Ybus.copy()
        tripped_line_id = None

        # 1. Background Pareto WAN cross-traffic (benign congestion or nominal traffic)
        def bg_traffic():
            bg_rate = 8.4e6 if confounder == "wan_congestion" else 2.8e6
            while env.now < duration_s + 0.25:
                sz = int(rng.integers(512, 1460))
                tx_t = (sz * 8.0) / wan_bps
                with wan_link.request() as req:
                    yield req
                    yield env.timeout(tx_t)
                idle = float((rng.pareto(1.6) + 0.7) * (sz * 8.0 / bg_rate))
                yield env.timeout(min(idle, 0.035))

        # 2. Gateway-concentrated C37.118 UDP + DNP3 TCP packet transport
        def send_gateway_bundle(seq: int, gw_id: int, t_tx: float, raw_udp: bytes, raw_tcp: bytes,
                                mitm_active: bool, atk_v: dict, proto_pad: int):
            b_list = self.gw_to_buses[gw_id]
            # Substation LAN hop (100 Mbps + 0.8 ms prop + exponential jitter)
            lan_d = (len(raw_udp) * 8.0) / 100e6 + 0.0008 + float(rng.exponential(0.00018))
            # Realistic periodic benign local gateway housekeeping/NTP burst (~8% chance per gw-step)
            if (not mitm_active) and (rng.random() < 0.08):
                lan_d += float(rng.uniform(0.0014, 0.0036))
            yield env.timeout(lan_d)

            # Compromised PDC MitM interception
            if mitm_active and atk_v is not None:
                if attack_mode == "timing_mimicry":
                    # Adaptive adversary uses low-overhead inline rewriting
                    mitm_d = float(rng.uniform(0.00035, 0.00105))
                else:
                    # Standard MitM intercept -> decode -> compute a=h(x+c)-h(x) -> re-encode
                    mitm_d = float(rng.uniform(0.0018, 0.0048))
                yield env.timeout(mitm_d)

                _, _, vals = unpack_c37118_gateway_frame(raw_udp, "C37.118")
                vm_tmp = np.zeros(self.n_buses)
                va_tmp = np.zeros(self.n_buses)
                pi_tmp = np.zeros(self.n_buses)
                qi_tmp = np.zeros(self.n_buses)
                aff_set = set(atk_v["affected_buses"])
                for row_i, b in enumerate(b_list):
                    vm_b, va_b, pi_b, qi_b = vals[row_i]
                    if b in aff_set:
                        vm_b += float(atk_v["a_vm"][b])
                        va_b += float(atk_v["a_va"][b])
                        pi_b += float(atk_v["a_p"][b])
                        qi_b += float(atk_v["a_q"][b])
                    vm_tmp[b], va_tmp[b], pi_tmp[b], qi_tmp[b] = vm_b, va_b, pi_b, qi_b
                raw_udp = pack_c37118_gateway_frame(seq, gw_id, b_list, vm_tmp, va_tmp, pi_tmp, qi_tmp, "C37.118")
                if proto_pad > 0:
                    # Subtle optional re-encapsulation padding (e.g., tunnel header alignment)
                    raw_udp = raw_udp + bytes([0x00] * proto_pad)

            # Shared WAN bottleneck for C37.118 UDP frame
            tq = env.now
            with wan_link.request() as req:
                yield req
                q_wait = env.now - tq
                drop_prob = 0.002 + (0.14 if q_wait > 0.014 else 0.0)
                if rng.random() < drop_prob:
                    gw_drops[(seq, gw_id)] += 1
                    return
                wan_tx = (len(raw_udp) * 8.0) / wan_bps + 0.0055
                yield env.timeout(wan_tx)
            t_rx = env.now

            # Companion DNP3 TCP telemetry frame (models TCP retransmission on congestion or MitM desync)
            retx_prob = 0.003 + (0.12 if q_wait > 0.012 else 0.0) + (0.04 if (mitm_active and attack_mode != "timing_mimicry") else 0.0)
            if rng.random() < retx_prob:
                gw_retx[(seq, gw_id)] += 1

            # Parse core C37.118 body (excluding any trailing alignment bytes)
            core_len = self.gw_base_len_c37[gw_id]
            _, rx_seq, rx_vals = unpack_c37118_gateway_frame(raw_udp[:core_len], "C37.118")
            rx_gw_c37[(seq, gw_id)] = {
                "seq": rx_seq,
                "t_tx": t_tx,
                "t_rx": t_rx,
                "rtt_ms": (t_rx - t_tx) * 1000.0,
                "q_ms": q_wait * 1000.0,
                "pkt_len": len(raw_udp),
                "entropy": compute_byte_entropy(raw_udp[:core_len]),
                "vals": rx_vals,  # [n_gw_bus, 4]
            }

        # 3. 30 Hz Physical Grid Stepping Driver
        def grid_driver():
            nonlocal active_Ybus, tripped_line_id
            prev_converged = False
            for seq in range(n_steps):
                t_now = seq * dt
                t_norm = seq / max(n_steps - 1, 1)

                # Apply benign contingency confounders
                if confounder == "n1_line_trip" and seq == event_step:
                    tripped_line_id = (
                        outage_line_override if outage_line_override is not None
                        else self.safe_n1_lines[rep_idx % len(self.safe_n1_lines)]
                    )
                    net.line.loc[tripped_line_id, "in_service"] = False
                    prev_converged = False
                elif confounder == "gen_outage" and seq == event_step and self.safe_gen_idx is not None:
                    net.gen.loc[self.safe_gen_idx, "p_mw"] = self.base_gen_p[list(net.gen.index).index(self.safe_gen_idx)] * 0.25
                    prev_converged = False

                scale = diurnal_load_curve(t_norm, rep_idx, rng)
                if confounder == "steep_load_ramp" and seq >= event_step:
                    ramp_frac = min((seq - event_step) / 30.0, 1.0)
                    scale *= (1.0 + 0.11 * ramp_frac)
                if attack_mode == "line_overload":
                    scale *= 1.06

                net.load["p_mw"] = self.base_p * scale
                net.load["q_mvar"] = self.base_q * scale

                try:
                    pp.runpp(net, algorithm="nr", enforce_q_lims=False, check_connectivity=False,
                             init=("results" if prev_converged else "flat"), numba=True)
                    prev_converged = True
                except Exception:
                    net.load["p_mw"] = self.base_p
                    net.load["q_mvar"] = self.base_q
                    pp.runpp(net, algorithm="nr", enforce_q_lims=False, check_connectivity=False,
                             init="flat", numba=True)
                    prev_converged = True

                # Update control-center topology processor Y_bus when breaker trips
                if confounder == "n1_line_trip" and seq == event_step:
                    active_Ybus, _, _ = self._build_aligned_ybus(net)

                vm = net.res_bus["vm_pu"].to_numpy()
                va = np.deg2rad(net.res_bus["va_degree"].to_numpy())
                pi = -net.res_bus["p_mw"].to_numpy() / self.sn_mva
                qi = -net.res_bus["q_mvar"].to_numpy() / self.sn_mva

                sig_v, sig_a, sig_p, sig_q = self.measurement_sigma(vm, pi, qi, snr_active)
                vm_m = vm + rng.normal(0.0, sig_v)
                va_m = va + rng.normal(0.0, sig_a)
                pi_m = pi + rng.normal(0.0, sig_p)
                qi_m = qi + rng.normal(0.0, sig_q)

                atk_on = is_attack_scenario and (atk_start <= seq <= atk_end)
                atk_v = None
                affected = []
                compromised_gws = []
                if atk_on:
                    prog = (seq - atk_start) / max(atk_end - atk_start, 1)
                    # Omniscient attacker uses true operating state (exact AC residual invariance);
                    # partial_knowledge attacker uses noisy measurements and misses boundary gateway.
                    ref_vm = vm_m if attack_mode == "partial_knowledge" else vm
                    ref_va = va_m if attack_mode == "partial_knowledge" else va
                    atk_v = self.compute_ac_stealth_fdia(ref_vm, ref_va, target_buses, attack_mode, prog, Ybus=active_Ybus)
                    affected = atk_v["affected_buses"]
                    full_gws = sorted(set(int(self.bus_to_gw[b]) for b in affected))
                    if attack_mode == "partial_knowledge" and len(full_gws) > 1:
                        # Intentionally miss one boundary neighbor gateway -> partial-knowledge leakage
                        compromised_gws = sorted(set(int(self.bus_to_gw[b]) for b in atk_v["target_buses"]))
                    else:
                        compromised_gws = full_gws

                step_meta[seq] = {
                    "t": t_now,
                    "load_scale": float(scale),
                    "atk_on": int(atk_on),
                    "scenario": scenario_name if (atk_on or not is_attack_scenario) else "nominal",
                    "base_scenario": scenario_name,
                    "target_buses": atk_v["target_buses"] if atk_v else [],
                    "affected_buses": affected,
                    "compromised_gws": compromised_gws,
                    "tripped_line": tripped_line_id,
                    "dv_pct": atk_v["dv_pct"] if atk_v else 0.0,
                    "dv_sign": atk_v["dv_sign"] if atk_v else "+",
                    "ddeg": atk_v["ddeg"] if atk_v else 0.0,
                    "ddeg_sign": atk_v["ddeg_sign"] if atk_v else "+",
                    "fallback_phy": (vm_m, va_m, pi_m, qi_m),
                    "Ybus_changed": (confounder == "n1_line_trip" and seq >= event_step),
                }

                # Dispatch 1 gateway-concentrated C37.118 + DNP3 bundle per gateway
                for g in range(self.n_gateways):
                    b_list = self.gw_to_buses[g]
                    raw_u = pack_c37118_gateway_frame(seq, g, b_list, vm_m, va_m, pi_m, qi_m, "C37.118")
                    raw_t = pack_c37118_gateway_frame(seq, g, b_list, vm_m, va_m, pi_m, qi_m, "DNP3")
                    mitm_here = atk_on and (g in compromised_gws)
                    pad = 4 if (mitm_here and attack_mode != "timing_mimicry" and rng.random() < 0.25) else 0
                    env.process(send_gateway_bundle(seq, g, t_now, raw_u, raw_t, mitm_here, atk_v, pad))

                yield env.timeout(dt)

        env.process(bg_traffic())
        env.process(grid_driver())
        env.run(until=duration_s + 0.35)
        return {
            "step_meta": step_meta,
            "rx_gw_c37": rx_gw_c37,
            "gw_retx": gw_retx,
            "gw_drops": gw_drops,
            "final_Ybus": active_Ybus,
            "tripped_line": tripped_line_id,
        }

print("[Cell 2 Ready] CyberPhysicalGridSimulator defined with analytical WLS-BDD and zero-leakage C37.118/DNP3 framing.")
