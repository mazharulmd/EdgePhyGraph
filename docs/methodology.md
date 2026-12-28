# EdgePhyGraph-SLM — Finalized Methodology & Math-to-Code Specification

**Target Venue:** *IEEE Internet of Things Journal (IEEE IoT-J)*  
**Routing Area:** *IoT Security and Edge Intelligence*  
**Title:** *EdgePhyGraph-SLM: Physics-Grounded Multi-Modal Graph-Language Alignment for Stealthy FDIA Detection and Root-Cause Analysis in Smart Grid IIoT*

---

## 1. Exact System & Threat Model (Section III)

### 1.1 AC State Estimation & Bad Data Detection
For an $N$-bus transmission grid with complex bus admittance matrix $\mathbf{Y}_{bus} = \mathbf{G} + j\mathbf{B} \in \mathbb{C}^{N \times N}$, the system state is $\mathbf{x} = [\boldsymbol{\theta}_{\setminus s}^T, \mathbf{V}^T]^T \in \mathbb{R}^{2N-1}$ (excluding slack bus $s$). Complex bus power injections follow:
$$\mathbf{S}(\mathbf{x}) = \mathbf{V}_c \odot (\mathbf{Y}_{bus}\mathbf{V}_c)^* = \mathbf{P}(\mathbf{x}) + j\mathbf{Q}(\mathbf{x}), \quad \mathbf{V}_c = \mathbf{V} \odot e^{j\boldsymbol{\theta}}$$
With measurement vector $\mathbf{z} = [\mathbf{V}^T, \mathbf{P}^T, \mathbf{Q}^T]^T + \mathbf{e} \in \mathbb{R}^{3N}$ and noise covariance $\mathbf{R} = \operatorname{diag}(\sigma_1^2, \dots, \sigma_{3N}^2)$ ($\mathbf{W} = \mathbf{R}^{-1}$), Gauss-Newton WLS solves $\min_{\mathbf{x}} (\mathbf{z} - \mathbf{h}(\mathbf{x}))^T \mathbf{W} (\mathbf{z} - \mathbf{h}(\mathbf{x}))$ using the analytical Jacobian $\mathbf{H}(\mathbf{x}) = \partial \mathbf{h} / \partial \mathbf{x}$. The $\chi^2$ BDD raises an alarm if $J(\hat{\mathbf{x}}) = \|\mathbf{W}^{1/2}(\mathbf{z} - \mathbf{h}(\hat{\mathbf{x}}))\|_2^2 > \tau_{\chi^2, 1-\alpha}$ with $\text{dof} = 3N - (2N - 1) = N + 1$ ($\alpha = 0.05$).

### 1.2 Exact AC Stealthy FDIA Construction
Under the linearized DC model, $\mathbf{a} = \mathbf{H}\mathbf{c}$ keeps residuals strictly invariant. Under the full nonlinear AC model, an attacker injecting state bias $\mathbf{c} = [\Delta\boldsymbol{\theta}^T, \Delta\mathbf{V}^T]^T$ supported on a sparse target bus set $\mathcal{B}_{tar}$ ($s \notin \mathcal{B}_{tar}$) constructs:
$$\mathbf{a} = \mathbf{h}(\hat{\mathbf{x}} + \mathbf{c}) - \mathbf{h}(\hat{\mathbf{x}})$$
subject to operational plausibility $0.92 \le V_i + \Delta V_i \le 1.08\text{ p.u.}$, zero-injection preservation (for LR-FDIA), and $J(\hat{\mathbf{x}}_a) \le \tau_{\chi^2}$. The **coupled attack cut-set** is $\mathcal{B}_{aff} = \{i : |a_{P,i}| > 10^{-4} \lor |a_{Q,i}| > 10^{-4}\} \cup \mathcal{B}_{tar}$ (target buses plus electrically coupled 1-hop neighbors).

### 1.3 Six Attack Archetypes & Four Benign Confounders
| Scenario Key | Class | Engineering Specification |
|---|---|---|
| `nominal` | Benign | Clean diurnal load curve + AR(1) fluctuations + normal Pareto WAN background traffic (2.8 Mbps on 10 Mbps link). |
| `wan_congestion` | Benign | Bursty 8.4 Mbps background cross-traffic inducing high WAN queue wait, drops, and TCP retransmissions (no physical tampering). |
| `n1_line_trip` | Benign | Sudden single transmission-line outage at $t = 0.35 T$ (topology processor updates $\mathbf{Y}_{bus}$; clean cyber links). |
| `gen_outage` | Benign | Non-slack generator curtailment/trip (50–100% output drop on a selected unit) with clean cyber links. |
| `steep_load_ramp` | Benign | Rapid $\pm 12\%$ demand ramp over 1.0 s mimicking industrial load switching with clean cyber links. |
| `sparse_ac` | AC-FDIA | $|\mathcal{B}_{tar}| = 2\text{--}3$, $\Delta V \in [+3\%, +5\%]$, $\Delta \theta \in [+5^\circ, +7.5^\circ]$; full cut-set intercepted atomically. |
| `line_overload` | AC-FDIA | Masks elevated tie-line phase angle separation ($\Delta \theta \in [-10^\circ, -7.5^\circ]$, $\Delta V = -3\%$) on stressed corridor. |
| `load_redistribution` | AC-FDIA | Perturbs load buses while projecting $\sum \Delta P_i = 0$ and zeroing perturbation on zero-injection buses. |
| `slow_ramp` | AC-FDIA | Linearly ramps state bias from $10\%$ to $100\%$ across the entire attack window to evade step-change detectors. |
| `partial_knowledge` | AC-FDIA | Attacker intercepts only target-bus gateways, leaving 1+ boundary neighbor gateways uncompromised (minor residual leakage). |
| `timing_mimicry` | AC-FDIA | Adaptive adversary using low-overhead inline packet rewriting ($\Delta t_{mitm} \in [0.35, 1.0]\text{ ms}$) that overlaps benign jitter. |

---

## 2. Heterogeneous SG-IIoT Graph & PH-STGNN (Section IV.A–B)

### 2.1 Dynamic Heterogeneous Graph $\mathcal{G}^{(t)}$
Over sliding window $W = 15$ frames ($0.5\text{ s}$ at $30\text{ Hz}$ PMU sampling, stride $3$ or $5$):
- **Physical Nodes ($\mathcal{V}_{phy}$, $|\mathcal{V}_{phy}| = N \in \{39, 118\}$):** Buses carrying $\mathbf{X}_{phy}^{(t)} \in \mathbb{R}^{N \times W \times 6}$: $[V_i, \theta_i, P_i^{inj}, Q_i^{inj}, f_i, \Delta P_i^{bal}]$, where $f_i = 60.0 + \frac{1}{2\pi}\frac{\Delta \theta_i}{\Delta t}$ (finite-difference bus frequency proxy clamped to realistic bounds) and $\Delta P_i^{bal} = P_i^{inj} - P_i(\mathbf{V}, \boldsymbol{\theta})$.
- **Cyber Nodes ($\mathcal{V}_{cyber}$):** Topologically contiguous Substation Edge Gateways ($N_{gw} = 6$ for IEEE 39-bus, $10$ for IEEE 118-bus) clustered via BFS growth over $\mathbf{Y}_{bus}$, each carrying $\mathbf{X}_{cyber}^{(t)} \in \mathbb{R}^{N_{gw} \times W \times 8}$ extracted from dual-protocol frames (C37.118 UDP + DNP3 TCP):
  1. Inter-arrival time (IAT) mean (ms)
  2. IAT jitter / std (ms)
  3. UDP packet drop ratio
  4. TCP retransmission rate
  5. Payload byte-length delta vs. gateway baseline
  6. Payload Shannon byte entropy (bits/byte, **zero label bits in packet**)
  7. Sequence-number gap
  8. End-to-end RTT residual relative to rolling benign baseline (ms)
  *(Plus $N_{pdc}$ regional PDC aggregation nodes and 1 WAN router node modeled in the cyber backbone adjacency $\mathbf{A}_{cyber}$: total $|\mathcal{V}_{cyber}| = N_{gw} + N_{pdc} + 1$ with PDC/router features aggregated from their ingress gateways.)*
- **Physical Edge Attributes ($\mathbf{E}_{phy}$):** $[G_{uv}, B_{uv}, |Y_{uv}|, S_{uv}^{max}]$ derived from `makeYbus` and Pandapower line/transformer ratings (standardized using train-only stats).
- **Cross-Layer Bipartite Edges ($\mathcal{E}_{cross}$):** Binary mapping $\mathbf{M}_{c2p} \in \{0, 1\}^{N \times N_{gw}}$ connecting each substation gateway to its monitored buses.

### 2.2 PH-STGNN Architecture
1. **Type-Specific Dilated 1D-TCN Encoders:** Separate 2-layer dilated 1D-TCNs (kernel 3, dilations 1 and 2, GELU, adaptive avg+max pooling projection, LayerNorm) mapping $\mathbf{X}_{phy}$ and $\mathbf{X}_{cyber}$ to $\mathbf{h}_{phy}^{(0)} \in \mathbb{R}^{N \times d}$ and $\mathbf{h}_{cyber}^{(0)} \in \mathbb{R}^{|\mathcal{V}_{cyber}| \times d}$ ($d = 128$).
2. **2-Layer Multi-Head Physics-Weighted Heterogeneous GATv2:** At each layer $l \in \{1, 2\}$ ($H = 4$ heads, $d_h = 32$):
   - Edge-conditioned GATv2 attention scores along $\mathcal{E}_{phy}$:
     $$e_{uv}^{(l,h)} = \mathbf{a}_h^T \operatorname{LeakyReLU}\big(\mathbf{W}_{s,h}\mathbf{h}_u + \mathbf{W}_{t,h}\mathbf{h}_v + \mathbf{W}_{e,h}\mathbf{e}_{uv}^{phy}\big)$$
     masked by physical adjacency $\mathbf{A}_{phy}$ and softmax-normalized to $\alpha_{uv}^{(l,h)}$ (modulated by learned positive admittance gate $\sigma(\text{MLP}(\mathbf{e}_{uv}^{phy}))$ when `use_physics_weights=True`).
   - Bidirectional cross-layer fusion (`c2p` and `p2c`) via $\mathbf{M}_{c2p}$ and cyber-backbone GATv2/message passing across Gateway $\leftrightarrow$ PDC $\leftrightarrow$ WAN Router.
   - Residual connections, LayerNorm, and dropout ($0.20$).
3. **Detection, Localization & Top-$K$ Subgraph Extraction:**
   - Node head $\hat{p}_v = \sigma(\text{MLP}_{loc}(\mathbf{z}_v))$ for bus-level compromise probabilities.
   - Graph head combining attention-pooled physical representation, mean-pooled cyber representation, and max-pooled anomaly-weighted node embedding.
   - Top-$K$ selector ($K = 8$ default; swept over $\{4, 8, 12, 16\}$) extracts $\mathbf{Z}_{sub}^{(t)} \in \mathbb{R}^{K \times d}$ and indices $\mathcal{I}_K^{(t)}$.

---

## 3. Cross-Modal Alignment & QLoRA Edge SLM (Section IV.C–D)

### 3.1 SwiGLU Projector & Symmetric InfoNCE
$$\tilde{\mathbf{Z}}_{graph}^{(t)} = \operatorname{LayerNorm}\Big(\mathbf{W}_{down}\big(\operatorname{SiLU}(\mathbf{W}_{gate}\tilde{\mathbf{h}}) \odot \mathbf{W}_{up}\tilde{\mathbf{h}}\big)\Big), \quad \tilde{\mathbf{h}} = \mathbf{Z}_{sub}^{(t)} + \mathbf{E}_{pos}^{topo}(\mathcal{I}_K^{(t)})$$
Pooled normalized graph tokens $\mathbf{u}_i$ are aligned against frozen SLM input-embedding averages $\mathbf{v}_i$ of ground-truth structured physical-state summaries via symmetric InfoNCE ($\mathcal{L}_{align}$, temperature $\tau_c = 0.07$). (Also tested against a single-layer `Linear` projector and `w/o L_align` in ablations.)

### 3.2 Two-Stage Optimization & Entity-Weighted $\mathcal{L}_{RCA}$
- **Stage 1A (Detection & Localization):** Optimize PH-STGNN with $\mathcal{L}_{det} = \mathcal{L}_{FL}^{graph} + 1.50\,\mathcal{L}_{FL}^{node}$ ($\gamma = 2.0$, graph $\alpha = 0.70$, node $\alpha = 0.88$). **Stage 1B (Alignment):** Freeze PH-STGNN and align the Projector via $\mathcal{L}_{align}$ so early word-embedding gradients do not distort localization features.
- **Stage 2 (QLoRA RCA Fine-Tuning):** Load `Qwen/Qwen2.5-7B-Instruct` (and `Qwen/Qwen2.5-3B-Instruct` for edge scaling) in 4-bit NF4 with `bfloat16` compute and double quantization. Attach LoRA adapters ($r=16, \alpha=32$) to `q_proj, k_proj, v_proj, o_proj`. Jointly train the projector and LoRA adapters using **entity-weighted** causal cross-entropy $\mathcal{L}_{RCA}$ where tokens corresponding to critical factual spans (numeric IDs, bus/line/gateway tokens, attack labels, voltage/angle digits) receive weight $w_l = 2.0$ (others $w_l = 1.0$).

### 3.3 Dual-Timescale Edge Inference
1. **Fast Path (Continuous, target $< 50\text{ ms}$):** PH-STGNN screens every incoming 0.5 s window.
2. **Slow Path (Event-Triggered on $\hat{y}_{graph} > 0.5$ or operator query):** Projector + 4-bit QLoRA SLM generates the schema-constrained RCA report in 1 of 3 structured operator styles (Alert/Normal header, Attack Vector, Target & Coupled Buses, Cyber Forensics & Gateway, Physical Impact, Verified Mitigation).

---

## 4. Closed-Loop Verification Metrics (Section VI)

- **Detection & Localization:** Detection F1, Precision, Recall, AUC-PR, False Alarm Rate (FAR), FAR@99TPR (or FAR@95TPR), Node-level Localization F1, Top-$K$ Bus Recall, Subgraph IoU.
- **NLP Fidelity:** ROUGE-L, METEOR (optional), BERTScore-F1 (`distilbert-base-uncased` / `microsoft/deberta-v3-small` for Colab L4 speed, clearly stated in paper).
- **Physics-Consistency Score (PCS):**
  $$\text{PCS} = \frac{1}{N_{eval}}\sum_{i=1}^{N_{eval}} \big(0.35\,\mathbb{I}_{topo,i} + 0.35\,\mathbb{I}_{law,i} + 0.30\,\mathbb{I}_{safe,i}\big) \times 100\%$$
  - $\mathbb{I}_{topo}$: Fraction of cited buses, transmission lines (`Line u-v`), and gateways (`GW-g`) that physically exist and satisfy adjacency in the grid graph (1.0 if all valid).
  - $\mathbb{I}_{law}$: Checks correct event class (FDIA vs. exact benign confounder), attack mode label (when FDIA), and sign/direction consistency.
  - $\mathbb{I}_{safe}$: Restores the exact test episode's operating state & line status, checks that isolating the cited target buses removes the injected bias (for FDIA), and runs **closed-loop `pandapower.runopp()`** (with safe convergence check) verifying bus voltages remain in $[0.92, 1.08]\text{ p.u.}$ and monitored line loadings remain $\le 100\%$.
- **Entity-Grounded Hallucination Rate (EG-HR):** Fraction of extracted technical entities (buses, lines, gateways) that are either non-existent in the grid (topological hallucination) or fall outside the ground-truth compromised cut-set / gateways (causal hallucination). Lower is better.
- **Edge Profiling (NVIDIA L4, 24 GB VRAM):** Single-sample `torch.cuda.synchronize()` latency (PH-STGNN ms, Projector ms, SLM TTFT ms, SLM full RCA ms), throughput (tok/s), peak VRAM (GB), and average GPU power draw (W via `pynvml`).

---

## 5. Strict IEEE IoT-J 8-Page Budget

| Section | Initial Draft Target | Notes |
|---|---|---|
| Title, Authors, Abstract (~218 words), Index Terms | 0.45 pp | Single paragraph, no citations, no displayed math |
| I. Introduction + 4 Contributions | 0.90 pp | Omit boilerplate paper-organization paragraph |
| II. Related Work + Table I (Comparison Matrix) | 0.70 pp | Compare against 7–8 verified 2021–2026 papers |
| III. System & Adversarial Threat Model | 0.85 pp | Exact AC WLS-SE + AC stealthy FDIA + 6 attacks / 4 confounders |
| IV. EdgePhyGraph-SLM Framework + Fig. 1 | 1.60 pp | Full-width `figure*` architecture + math |
| V. Co-Simulation Testbed & Dataset + Table II | 0.60 pp | `Pandapower + SimPy + C37.118/DNP3`, contiguous GWs, splits |
| VI. Experimental Evaluation + Tables III–V + Figs. 2–4 | 1.75 pp | 8 baselines, IEEE 39/118, ablations, stress tests, PCS/EG-HR, L4 profiling |
| VII. Conclusion & Future Work | 0.25 pp | Honest discussion of SimPy vs. HIL/Mininet & NERC CIP |
| References (30–32 IEEE-abbreviated entries) | 0.65 pp | Compact IEEEtran style |
| **Total Initial Submission** | **~7.4–7.7 pp** | Leaves ~0.3–0.6 pp for revisions + camera-ready bios ($\le 8.0$ pp) |

---

## 6. Benchmark v2 and Attack-Manifold Inversion (added after the published run)

Sections 1–5 describe the published pipeline (benchmark v1). Two statements there do not match its code: the graph is static (base-case `Y_bus` buffers), and `load_redistribution` is not zero-sum on the 39-bus grid. Details: [`benchmark_v2_and_ami.md`](benchmark_v2_and_ami.md).

### 6.1 Attacker of benchmark v2
For 1–3 nearby target buses drawn from the pool of the split, the attacker picks a bias $\mathbf c_F$ on attackable buses $F$ and moves the protected buses $Z$ (zero injection, or generation only) so that their injections stay unchanged:
$$\mathbf h_Z(\mathbf x+\mathbf c)=\mathbf h_Z(\mathbf x),\qquad \mathbf a=\mathbf h(\mathbf x+\mathbf c)-\mathbf h(\mathbf x)$$
$\mathbf c$ is scaled so that the largest relative change of any bus's apparent injection equals $\rho\in[0.15,0.50]$.

### 6.2 Inversion
$$\mathbf S=\mathbf J_{FF}-\mathbf J_{FZ}\mathbf J_{ZZ}^{-1}\mathbf J_{ZF},\quad \hat{\mathbf c}_F=\boldsymbol\Gamma\mathbf S^\top(\mathbf S\boldsymbol\Gamma\mathbf S^\top+\boldsymbol\Sigma)^{-1}(\mathbf s_{rx}-\hat{\mathbf s}),\quad \boldsymbol\Gamma=\operatorname{diag}(s_0^2e^{\mathbf g})$$

| Symbol | Code (`05b_attack_manifold_inversion.py`) |
|---|---|
| $\mathbf J$, $\mathbf S$, $\mathbf c_Z=-\mathbf J_{ZZ}^{-1}\mathbf J_{ZF}\mathbf c_F$ | `ACManifoldLayer.jacobian`, `.reduce`, `.expand`, `.refine` |
| $\hat{\mathbf a}=\mathbf h(\mathbf x_{rx})-\mathbf h(\mathbf x_{rx}-\hat{\mathbf c})$ | `ACManifoldLayer.forged` |
| Posterior, evidence gradient, likelihood ratio | `sparse_bayes_step` |
| $\hat{\mathbf s},\boldsymbol\Sigma,\mathbf g$ and unrolled refinement | `AttackManifoldInversionNet.forward`, `._invert` |
| Cut-set as union of footprints | `attack_footprints`, noisy-OR in `forward` |
| Loss | `ami_loss` |
