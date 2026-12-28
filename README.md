# EdgePhyGraph-SLM

**Physics-Grounded Multi-Modal Graph-Language Alignment for Stealthy FDIA Detection and Root-Cause Analysis in Smart Grid IIoT**

[![Target Venue](https://img.shields.io/badge/Target%20Venue-IEEE%20IoT--J-00629B.svg)](https://ieee-iotj.org/)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![SLM](https://img.shields.io/badge/Edge%20SLM-Qwen2.5--7B%20%2F%203B%20(4--bit%20QLoRA)-6E40C9.svg)](https://huggingface.co/Qwen)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Repository:** `https://github.com/mazharulmd/EdgePhyGraph.git`  
> **Target Journal:** *IEEE Internet of Things Journal (IEEE IoT-J)* — *IoT Security and Edge Intelligence* (8-page IEEEtran manuscript ready for Overleaf compilation)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Research Background, Motivation, and Objectives](#2-research-background-motivation-and-objectives)
3. [Problem Formulation and Core Contributions](#3-problem-formulation-and-core-contributions)
4. [Theoretical Foundations and Mathematical Formulations](#4-theoretical-foundations-and-mathematical-formulations)
5. [Proposed Methodology and Dual-Timescale Architecture](#5-proposed-methodology-and-dual-timescale-architecture)
6. [Technologies, Frameworks, and Dependencies](#6-technologies-frameworks-and-dependencies)
7. [Repository Structure](#7-repository-structure)
8. [Installation and Environment Setup](#8-installation-and-environment-setup)
9. [Step-by-Step Execution Guide (Google Colab L4 & Local GPU)](#9-step-by-step-execution-guide-google-colab-l4--local-gpu)
10. [Co-Simulation Dataset and Preprocessing Procedures](#10-co-simulation-dataset-and-preprocessing-procedures)
11. [Experimental Configuration, Metrics, and Key Findings](#11-experimental-configuration-metrics-and-key-findings)
12. [Reproducibility Guidelines and Artifact Integrity](#12-reproducibility-guidelines-and-artifact-integrity)
13. [Known Limitations and Future Research Directions](#13-known-limitations-and-future-research-directions)
14. [Citation and References](#14-citation-and-references)

---

## 1. Overview

**EdgePhyGraph-SLM** is a dual-timescale, physics-grounded graph-language framework for **stealthy AC False Data Injection Attack (FDIA) detection**, **bus-level coupled cut-set localization**, and **closed-loop AC-OPF-verified Root-Cause Analysis (RCA)** in Smart Grid Industrial Internet of Things (SG-IIoT) deployments.

- **Continuous Fast Path (~7.0 ms/window on NVIDIA L4):** A **Physics-Weighted Heterogeneous Spatio-Temporal Graph Neural Network (PH-STGNN)** screens every 0.5 s sliding window (15 frames at 30 Hz) by fusing physical bus telemetry with eight zero-leakage cyber side-channel features over an admittance-biased heterogeneous graph, isolating the top-$K$ ($K=8$) anomalous subgraph while suppressing false alarms during benign wide-area network (WAN) congestion, $N{-}1$ line trips, generator outages, and steep load ramps.
- **Event-Triggered Slow Path (on alert):** A contrastively aligned **SwiGLU cross-modal projector** maps only the localized top-$K$ subgraph embeddings into 8 soft graph tokens consumed by a **4-bit NF4 QLoRA Small Language Model (`Qwen2.5-7B-Instruct` or `Qwen2.5-3B-Instruct`)** to produce structured, operator-ready RCA reports and AC-OPF-verifiable mitigations inside an air-gapped substation/control-room edge budget (`9.56 GB` VRAM for 7B; `4.24 GB` VRAM for 3B).

![EdgePhyGraph-SLM Dual-Timescale Architecture](results/full_paper/figures/fig1_architecture.png)

---

## 2. Research Background, Motivation, and Objectives

Modern transmission grids operate as large-scale SG-IIoT infrastructures linking Phasor Measurement Units (PMUs), Remote Terminal Units (RTUs), substation edge gateways, and Regional Phasor Data Concentrators (PDCs) over shared IP/WAN links. This connectivity creates two coupled operational gaps:

1. **Unimodal Blindness Under Stealthy AC-FDIAs & Confounders:** Nonlinear AC stealthy FDIAs preserve measurement-residual invariance against Gauss-Newton Weighted Least Squares (WLS) and $\chi^2$/LNR Bad Data Detectors (BDD) — achieving a **98.26% evasion rate** on IEEE 39-bus — yet executing them in transit across SG-IIoT gateways/PDCs induces subtle cyber-layer side channels (inter-arrival jitter shifts, RTT residuals, TCP retransmissions). Unimodal physical detectors miss stealthy or subtly shifting perturbations, while unimodal cyber detectors suffer high False Alarm Rates (FAR) during benign WAN congestion.
2. **Opaque Alarms vs. Hallucinating Standalone LLMs:** Deep learning and GNN detectors output binary alerts or node probabilities without actionable forensics. Conversely, standalone text-only LLMs/SLMs lack topological and Kirchhoff-law grounding, causing unsafe hallucinations (non-existent transmission lines, wrong target buses, or false attack alerts during benign $N{-}1$ contingencies). Furthermore, NERC-CIP-style privacy and operational rules preclude sending raw substation telemetry to external cloud LLM APIs.

**Primary Research Objectives:**
- Build a 100% reproducible, zero-leakage pure-Python SG-IIoT co-simulation benchmark capturing exact nonlinear AC power flow and binary C37.118/DNP3 network dynamics.
- Fuse multi-modal cyber-physical telemetry through an admittance-biased heterogeneous spatio-temporal GNN that generalizes to unseen bus clusters and unseen $N{-}1$ topologies.
- Ground quantized on-premise SLMs in localized graph embeddings to eliminate topological and causal hallucinations during diagnostic RCA generation.
- Audit every generated RCA recommendation in closed loop using real AC Optimal Power Flow (`pandapower.runopp`) and validate gains with rigorous multi-seed and nonparametric paired statistical tests.

---

## 3. Problem Formulation and Core Contributions

### Problem Statement
Given a discrete sliding window of $W = 15$ synchronized 30 Hz frames ($0.5\text{ s}$) containing physical bus measurements $\mathbf{X}_{\mathrm{phy}}^{(t)} \in \mathbb{R}^{N \times W \times 6}$, cyber gateway/PDC/router side-channel streams $\mathbf{X}_{\mathrm{cyber}}^{(t)} \in \mathbb{R}^{|\mathcal{V}_{\mathrm{cyber}}| \times W \times 8}$, and the live grid admittance matrix $\mathbf{Y}_{\mathrm{bus}} \in \mathbb{C}^{N \times N}$, the system must simultaneously:
1. **Detect** whether the window contains a stealthy AC-FDIA ($\hat{y}_{\mathrm{graph}} \in \{0, 1\}$) while rejecting benign disturbances (`nominal`, `wan_congestion`, `n1_line_trip`, `gen_outage`, `steep_load_ramp`);
2. **Localize** per-bus compromise probabilities $\hat{p}_v \in [0, 1]$ covering the coupled cut-set $\mathcal{B}_{\mathrm{aff}}$; and
3. **Diagnose & Mitigate** via a structured natural-language RCA report $\mathcal{R}^{(t)}$ identifying the attack archetype, target and cut-set buses, compromised ingress gateways/PDCs, voltage/angle bias, and an AC-OPF-feasible remedial action.

### Four Core Contributions
1. **Zero-Leakage SG-IIoT Co-Simulation Benchmark:** Pure-Python testbed coupling Pandapower nonlinear AC power flow with SimPy discrete-event networking transporting binary IEEE C37.118.2 (UDP, fixed `STAT=0x0000`, CRC-32 — **zero label bits on the wire**) and DNP3 (TCP) frames across topologically contiguous BFS-partitioned gateways on IEEE 39-bus and IEEE 118-bus systems (`8,600` total windows across 6 AC-FDIA archetypes, 4 benign confounders, strict repeat-level chronological splits, and zero-day unseen-subgraph/unseen-$N{-}1$ splits).
2. **Physics-Weighted Heterogeneous ST-GNN (PH-STGNN):** Unites physical buses, substation gateways, regional PDCs, and a WAN router using type-specific dilated 1D-TCNs, two layers of admittance-biased multi-head GATv2 attention, gated bidirectional cross-layer (`c2p`/`p2c`) fusion, and a local Laplacian-contrast localization head.
3. **Contrastive Graph-to-SLM Alignment with Entity Weighting:** Pairs a topological-position-aware SwiGLU projector (`s_emb`-scaled to Qwen2.5 token-embedding std), de-duplicated supervised symmetric InfoNCE alignment against frozen SLM summary embeddings, and an entity-weighted (`w_l = 2.0`) causal cross-entropy loss over 4-bit NF4 QLoRA SLMs (`Qwen2.5-7B` and `Qwen2.5-3B`).
4. **Closed-Loop AC-OPF Physics Auditing & Edge Profiling:** Evaluates against 8 unconfounded baselines (including an independently fine-tuned `Text-Only QLoRA` SLM with zero GNN tokens or hints), introducing the closed-loop **Physics-Consistency Score (PCS)**, **Entity-Grounded Hallucination Rate (EG-HR)**, paired Wilcoxon/McNemar/Holm-Bonferroni statistical verification, stress sweeps (SNR, partial PMU observability, Top-$K$, zero-day), and single-GPU NVIDIA L4 profiling.

---

## 4. Theoretical Foundations and Mathematical Formulations

Full derivations and the math-to-code map are documented in [`docs/methodology.md`](docs/methodology.md) and [`paper/main.tex`](paper/main.tex). Key equations implemented in `notebooks/cells/`:

### 4.1 Nonlinear AC Power Flow, WLS State Estimation, and Stealthy AC-FDIA
For an $N$-bus grid with complex admittance matrix $\mathbf{Y}_{\mathrm{bus}} = \mathbf{G} + j\mathbf{B}$, state $\mathbf{x} = [\boldsymbol{\theta}_{\setminus s}^{\top}, \mathbf{V}^{\top}]^{\top} \in \mathbb{R}^{2N-1}$, and complex voltages $\mathbf{V}_c = \mathbf{V} \odot e^{j\boldsymbol{\theta}}$:

$$\mathbf{S}(\mathbf{x}) = \mathbf{V}_c \odot (\mathbf{Y}_{\mathrm{bus}}\mathbf{V}_c)^{*} = \mathbf{P}(\mathbf{x}) + j\mathbf{Q}(\mathbf{x})$$

Gauss-Newton WLS minimizes $J(\mathbf{x}) = (\mathbf{z} - \mathbf{h}(\mathbf{x}))^{\top}\mathbf{W}(\mathbf{z} - \mathbf{h}(\mathbf{x}))$ ($\mathbf{W} = \mathbf{R}^{-1}$) using the vectorized analytical Jacobian $\mathbf{H}(\mathbf{x}) = \partial\mathbf{h}/\partial\mathbf{x}$; the $\chi^2$ BDD flags bad data if $J(\hat{\mathbf{x}}) > \tau_{\chi^2, 1-\alpha}$ with $\mathrm{dof} = N + 1$ ($\alpha = 0.05$).

A nonlinear **AC stealthy FDIA** chooses a sparse target bus set $\mathcal{B}_{\mathrm{tar}}$ ($s \notin \mathcal{B}_{\mathrm{tar}}$) and nonzero state bias $\mathbf{c} = [\Delta\boldsymbol{\theta}^{\top}, \Delta\mathbf{V}^{\top}]^{\top}$ to inject $\mathbf{z}_a = \mathbf{z} + \mathbf{a}$:

$$\mathbf{a} = \mathbf{h}(\hat{\mathbf{x}} + \mathbf{c}) - \mathbf{h}(\hat{\mathbf{x}}), \quad \text{s.t. } 0.92 \le V_i + \Delta V_i \le 1.08\;\text{p.u.},\; J(\hat{\mathbf{x}}_a) \le \tau_{\chi^2, 1-\alpha}$$

Preserving stealth requires atomically modifying all buses in the **coupled cut-set** $\mathcal{B}_{\mathrm{aff}} = \mathcal{B}_{\mathrm{tar}} \cup \{i : |a_{P,i}| > 10^{-4} \lor |a_{Q,i}| > 10^{-4}\}$.

### 4.2 PH-STGNN Admittance-Biased Multi-Head GATv2
Type-specific two-layer dilated 1D-TCNs ($d \in \{1, 2\}$, GELU, avg+max pooling) encode $\mathbf{X}_{\mathrm{phy}}^{(t)}$ and $\mathbf{X}_{\mathrm{cyber}}^{(t)}$ into $d_g = 128$ embeddings. Across $L = 2$ heterogeneous layers ($H = 4$ heads), physical message passing uses edge-conditioned GATv2 with an additive admittance structural bias $\psi_{uv}^{(h)} = \mathrm{MLP}(\mathbf{e}_{uv}^{\mathrm{phy}})_h + \gamma_h \tilde{y}_{uv}$:

$$\alpha_{uv}^{(l,h)} = \operatorname{softmax}_{v \in \mathcal{N}_{\mathrm{phy}}(u)}\!\Big(\mathbf{a}_h^{\top}\operatorname{LeakyReLU}\!\big(\mathbf{W}_t \mathbf{h}_u + \mathbf{W}_s \mathbf{h}_v + \mathbf{W}_e \mathbf{e}_{uv}^{\mathrm{phy}}\big) + \psi_{uv}^{(h)}\Big)$$

Cross-layer messages traverse bipartite gateway-to-bus edges $\mathbf{M}_{c2p}$ via sigmoid-gated projections $\mathbf{g}_{c2p} \odot (\mathbf{M}_{c2p}\mathbf{W}_{c2p}\mathbf{H}_{\mathrm{cyber}})$ (and symmetrically `p2c`). The localization head operates on local Laplacian-contrast features $[\mathbf{z}_v, \mathbf{z}_v - \bar{\mathbf{z}}_{\mathcal{N}(v)}, \mathbf{z}_{\mathrm{gw}(v)}]$, and a Top-$K$ selector ($K = 8$) extracts $\mathcal{I}_K^{(t)}$ and $\mathbf{Z}_{\mathrm{sub}}^{(t)} \in \mathbb{R}^{K \times d_g}$.

### 4.3 SwiGLU Cross-Modal Projector, Supervised InfoNCE, and Entity-Weighted QLoRA Loss
The projector binds $\mathbf{Z}_{\mathrm{sub}}^{(t)}$ to learnable topological asset embeddings $\mathbf{E}_{\mathrm{pos}}^{\mathrm{topo}}(\mathcal{I}_K^{(t)})$ and scales outputs by $s_{\mathrm{emb}}$ (initialized to $\approx 0.025$ to match Qwen2.5's empirical token-embedding std):

$$\tilde{\mathbf{Z}}_{\mathrm{graph}}^{(t)} = s_{\mathrm{emb}}\,\operatorname{LN}\!\Big(\mathbf{W}_d\big(\operatorname{SiLU}(\mathbf{W}_g \tilde{\mathbf{h}}) \odot \mathbf{W}_u \tilde{\mathbf{h}}\big)\Big), \quad \tilde{\mathbf{h}} = \mathbf{Z}_{\mathrm{sub}}^{(t)} + \mathbf{E}_{\mathrm{pos}}^{\mathrm{topo}}(\mathcal{I}_K^{(t)})$$

Optimization uses a two-stage curriculum minimizing $\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{det}} + \lambda_1 \mathcal{L}_{\mathrm{align}} + \lambda_2 \mathcal{L}_{\mathrm{RCA}}$:
- **Stage 1A (PH-STGNN):** Graph + node Focal Loss ($\gamma = 2$, graph $\alpha = 0.70$, node $\alpha = 0.88$, $\beta = 1.50$).
- **Stage 1B (Projector Alignment, PH-STGNN frozen):** De-duplicated supervised symmetric InfoNCE ($\tau_c = 0.15$) + cosine anchor against frozen SLM summary embeddings, grouping identical-scenario strings $\mathcal{P}(i) = \{j : s_j = s_i\}$ as positives to prevent false-negative repulsion.
- **Stage 2 (Joint Projector + 4-bit NF4 QLoRA, $r=16, \alpha=32$):** Entity-weighted autoregressive cross-entropy (computed strictly over target tokens via masked `lm_head` projection):

$$\mathcal{L}_{\mathrm{RCA}} = -\frac{1}{\sum_{l=1}^{T} w_l}\sum_{l=1}^{T} w_l \log P_{\Theta_{\mathrm{LoRA}}, \phi}\!\big(y_l \mid y_{<l}, \mathbf{H}_{\mathrm{in}}^{(t)}\big), \quad w_l = \begin{cases} 2.0 & \text{if } y_l \in \text{grid/cyber entity} \\ 1.0 & \text{otherwise} \end{cases}$$

### 4.4 Closed-Loop Verification Metrics and Computational Complexity
- **Physics-Consistency Score (PCS):**

$$\mathrm{PCS} = \frac{1}{N_{\mathrm{eval}}}\sum_{i=1}^{N_{\mathrm{eval}}}\big(0.35\,\mathbb{I}_{\mathrm{topo},i} + 0.35\,\mathbb{I}_{\mathrm{law},i} + 0.30\,\mathbb{I}_{\mathrm{safe},i}\big)\times 100\%$$

  where $\mathbb{I}_{\mathrm{topo}}$ validates every cited bus, `Line u-v`, and `GW-g`; $\mathbb{I}_{\mathrm{law}}$ verifies event class, attack mode, and bias sign; and $\mathbb{I}_{\mathrm{safe}}$ restores the exact episode operating state and executes closed-loop Pandapower AC-OPF (`pp.runopp`, with bounded AC-PF fallback) after clamping cited lines to 95% thermal loading alongside checking target-bus isolation recall.
- **Entity-Grounded Hallucination Rate (EG-HR, lower is better):** Penalizes non-existent entities (`1.0`, `Topo-HR`) and valid entities outside the ground-truth cut-set/gateways (`0.5`, `Causal-HR`), normalized by total cited entities.
- **Complexity:** Fast-path PH-STGNN scales linearly with grid size $N$ on sparse transmission graphs ($O(W|\mathcal{V}|d_g^2 + L(|\mathcal{V}|d_g^2 + |\mathcal{E}|d_g))$ — verified empirically at `7.00 ms` on IEEE 39-bus vs. `7.06 ms` on IEEE 118-bus). Projector cost $O(K d_g d_{\mathrm{llm}})$ ($\approx 0.42\text{ ms}$) and SLM prompt length are completely decoupled from $N$ via constant $K = 8$.

---

## 5. Proposed Methodology and Dual-Timescale Architecture

Execution follows **Algorithm 1** (detailed in `paper/main.tex` Section IV):
1. **Stage 1 — SG-IIoT Ingestion:** 30 Hz Pandapower AC PF + SimPy C37.118 UDP / DNP3 TCP packet capture.
2. **Stage 2 — Dynamic Hetero-Graph Assembly:** Assemble $\mathcal{G}^{(t)}$ with train-only z-score normalization and live $\mathbf{Y}_{\mathrm{bus}}$ edge attributes.
3. **Stage 3 — Continuous Fast Path (`PH-STGNN`):** Run every 0.5 s window (`~7.0 ms` GPU-synced); if $\hat{y}_{\mathrm{graph}} < \tau^*$ (validation-tuned), emit `NORMAL` and skip the SLM.
4. **Stage 4 — Contrastive Cross-Modal Projection:** On alert, extract $\mathcal{I}_K = \mathrm{argtop}K(\hat{\mathbf{p}})$ ($K=8$) and project $\mathbf{Z}_{\mathrm{sub}}$ to 8 soft tokens (`~0.4 ms`).
5. **Stage 5 — Event-Triggered Edge SLM & AC-OPF Audit:** Splice soft tokens with the structured telemetry prompt into 4-bit NF4 QLoRA `Qwen2.5-7B`/`3B`, decode the schema-constrained RCA report, and audit topology, physical laws, and AC-OPF feasibility.

---

## 6. Technologies, Frameworks, and Dependencies

| Layer | Core Packages & Tools | Role in Pipeline |
|---|---|---|
| **Power Grid Physics** | `pandapower`, `scipy`, `networkx`, `numba` | Nonlinear Newton-Raphson AC PF, `makeYbus`, vectorized analytical AC WLS-$\chi^2$ BDD, closed-loop `pp.runopp` AC-OPF auditing |
| **IIoT Network Simulation** | `simpy`, Python `struct`, `zlib` | Discrete-event 100 Mbps LAN / PDC / 10 Mbps WAN bottleneck, Pareto cross-traffic, binary C37.118.2 UDP (CRC-32) + DNP3 TCP framing |
| **GNN & Deep Learning** | `torch>=2.2.0`, `scikit-learn`, `numpy`, `pandas` | `PH-STGNN`, `SwiGLU`/`Linear` projectors, 6 neural/graph baselines, Focal Loss, SupCon InfoNCE, multi-seed evaluation |
| **Quantized Edge SLMs** | `transformers>=4.45.0`, `peft>=0.13.0`, `bitsandbytes>=0.44.0`, `accelerate>=0.34.0`, `safetensors` | 4-bit NF4 QLoRA (`Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`), `PagedAdamW8bit`, masked `lm_head` entity-weighted loss |
| **RCA & Hardware Telemetry** | `rouge-score`, `bert-score`, `pynvml`, `matplotlib`, `seaborn`, `tabulate` | ROUGE-L, BERTScore (`distilbert-base-uncased`), `torch.cuda.synchronize()` latency, VRAM, GPU power (W), 300-DPI IEEE figures |
| **Manuscript & Tooling** | `IEEEtran` LaTeX (Overleaf `pdfLaTeX`), PowerShell 5.1, Git LFS | 8-page IEEE IoT-J manuscript, 32-entry verified BibTeX, notebook builder, statistical test verifier |

---

## 7. Repository Structure

```text
EdgePhyGraph/
├── README.md                                  # Complete project documentation (this file)
├── AGENTS.md                                  # AI coding assistant context, invariants & workflow guide
├── CLAUDE.md                                  # Claude-specific repository & research-integrity guide
├── requirements.txt                           # Python pip dependencies
├── environment.yml                            # Reproducible Conda environment specification
├── CITATION.cff                               # GitHub Citation File Format (CFF 1.2.0)
├── LICENSE                                    # MIT License
├── .gitignore                                 # Ignores caches, LaTeX aux, runtime outputs & bulky zips
├── .gitattributes                             # Git LFS tracking for *.pt and *.safetensors checkpoints
│
├── configs/
│   ├── full_paper.json                        # Exact published full_paper configuration (IEEE 39+118, 3 seeds, 7B+3B)
│   └── quick_verify.json                      # Fast ~12-min smoke-test configuration (IEEE 39, 1 seed, 7B)
│
├── docs/
│   ├── methodology.md                         # Mathematical formulations, equations, and math-to-code mapping
│   └── audit_and_fixes.md                     # Technical audit of 9 Q1 integrity/leakage fixes implemented
│
├── notebooks/
│   ├── EdgePhyGraph_SLM_Colab_L4.ipynb        # Canonical 10-cell Google Colab L4 pipeline notebook
│   ├── build_notebook.ps1                     # Rebuilds .ipynb cleanly from notebooks/cells/ (with JSON/syntax checks)
│   └── cells/                                 # Modular, diff-friendly source files for all 10 notebook cells
│       ├── 01_intro.md                        # Pipeline overview & Colab runtime instructions
│       ├── 02_setup_config.py                 # Dependencies, hardware check, deterministic seeds, CONFIG presets
│       ├── 03_cosim_simulator.py              # Pandapower + SimPy co-simulator, C37.118/DNP3, analytical WLS-BDD
│       ├── 04_dataset_builder.py              # 6-ch phy + 8-ch cyber extraction, chronological & zero-day splits, RCA corpus
│       ├── 05_models_and_losses.py            # PH-STGNN, SwiGLU/Linear projectors, losses, and 6 neural/graph baselines
│       ├── 06_train_gnn_baselines.py          # Multi-seed training, ablations, per-scenario, zero-day & stress sweeps
│       ├── 07_train_slm_qlora.py              # Unconfounded Zero-Shot, Text-Only QLoRA, and EdgePhyGraph-SLM (7B & 3B)
│       ├── 08_pcs_audit_and_profiling.py      # Closed-loop AC-OPF PCS verifier, EG-HR, ROUGE/BERTScore, L4 profiling
│       ├── 09_figures_ieee.py                 # 300-DPI IEEE PDF/PNG figure generator (Figs. 1-6)
│       └── 10_export_and_package.py           # CSV, metrics_summary.json, IEEE LaTeX tables & archive export
│
├── scripts/
│   ├── compute_rca_stats.py                   # Reproduces paired Wilcoxon, exact McNemar & Holm-Bonferroni tests
│   ├── generate_fig1_architecture.py          # Standalone 300-DPI vector Fig. 1 generator (PDF/PNG/SVG)
│   └── populate_latex_results.py              # Populates paper/main.tex placeholders from metrics_summary.json
│
├── checkpoints/                               # Trained publication-run weights (tracked via Git LFS, 55.9 MiB total)
│   ├── best_ph_stgnn_ieee39.pt                # PH-STGNN weights on IEEE 39-bus (3.0 MB)
│   ├── best_projector_ieee39.pt               # Stage-1B aligned SwiGLU projector, IEEE 39-bus (4.0 MB)
│   ├── projector_7b_joint.pt                  # Stage-2 jointly fine-tuned SwiGLU projector for 7B (4.0 MB)
│   ├── best_ph_stgnn_ieee118.pt               # PH-STGNN weights on IEEE 118-bus (3.3 MB)
│   ├── best_projector_ieee118.pt              # Stage-1B aligned SwiGLU projector, IEEE 118-bus (4.0 MB)
│   └── edgephygraph_qlora_7b/                 # Stage-2 4-bit NF4 QLoRA adapter for Qwen2.5-7B-Instruct
│       ├── adapter_config.json                # PEFT LoRA config (r=16, alpha=32, q/k/v/o)
│       ├── adapter_model.safetensors          # Adapter weights (40.4 MB, Git LFS)
│       └── README.md                          # Verified PEFT model card
│
├── results/                                   # Preserved, unmodified Colab L4 experimental outputs
│   ├── full_paper/                            # Final publication run (IEEE 39+118, 3 seeds, Qwen2.5-7B & 3B)
│   │   ├── config.json                        # Exact hyperparameters used for the published run
│   │   ├── metrics_summary.json               # Consolidated machine-readable headline metrics
│   │   ├── figures/                           # fig1..fig6 in both vector PDF and 300-DPI PNG
│   │   ├── logs/                              # rca_detailed_generations.json (N=44 x 6), qualitative_case_study.json
│   │   └── tables/                            # All CSV & auto-generated LaTeX tables (Tables II-V, zero-day, SNR, obs, Top-K)
│   └── quick_verify/                          # Intermediate smoke-test runs preserved for audit trail
│       ├── v1/                                # Initial quick_verify run (IEEE 39-bus, 1 seed)
│       └── v2/                                # Post-fix quick_verify v2 run (IEEE 39-bus, 1 seed)
│
└── paper/                                     # IEEE Internet of Things Journal (IEEE IoT-J) manuscript package
    ├── main.tex                               # Complete 8-page IEEEtran manuscript (100% populated & audited)
    ├── references.bib                         # 32 IEEE-Xplore-verified BibTeX entries (0 missing, 0 unused)
    ├── cover_letter.tex                       # Ready-to-send IEEE IoT-J cover letter
    ├── SUBMISSION_CHECKLIST_IEEE_IoTJ.md      # ScholarOne portal guide, Overleaf steps & 5 verified reviewers
    ├── EdgePhyGraph_SLM_Paper.pdf             # 8-page formatted preview PDF
    ├── EdgePhyGraph_SLM_Overleaf.zip          # Self-contained Overleaf upload bundle (main.tex, references.bib, 5 PDFs)
    └── figures/                               # Final vector figures referenced by paper/main.tex (fig1..fig6 PDF + fig1 SVG)
```

---

## 8. Installation and Environment Setup

### Prerequisites
- **Git & Git LFS** (required to download binary checkpoints in `checkpoints/`):
  ```bash
  git lfs install
  git clone https://github.com/mazharulmd/EdgePhyGraph.git
  cd EdgePhyGraph
  git lfs pull
  ```
- **Hardware for Full Reproduction:** NVIDIA GPU with $\ge 24\text{ GB}$ VRAM and native `bfloat16` support (tested on **Google Colab NVIDIA L4, 24 GB VRAM**). `Qwen2.5-3B-Instruct` fits within `4.24 GB` VRAM (`Qwen2.5-7B-Instruct` uses `9.56 GB` peak inference VRAM and `~14-16 GB` during 4-bit QLoRA training with gradient checkpointing and masked `lm_head` loss).
- **CPU-Only Analysis / Auditing:** Any Python 3.10+ environment can run `scripts/compute_rca_stats.py`, `scripts/generate_fig1_architecture.py`, and `scripts/populate_latex_results.py` without a GPU.

### Option A: `pip` / `venv` Setup (Local Linux/Windows GPU)
```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
# Install CUDA-enabled PyTorch matching your CUDA toolkit (example: CUDA 12.4):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Option B: Conda Setup
```bash
conda env create -f environment.yml
conda activate edgephygraph-slm
```

*(Optional)* Set a Hugging Face token if downloading `Qwen/Qwen2.5-7B-Instruct` / `Qwen/Qwen2.5-3B-Instruct` repeatedly to avoid Hub rate-limit warnings:
```bash
export HF_TOKEN="your_huggingface_token"
```

---

## 9. Step-by-Step Execution Guide (Google Colab L4 & Local GPU)

### A. Running on Google Colab (Recommended — Matches Published Environment)
1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb` (or open it directly from GitHub via **File -> Open notebook -> GitHub -> `mazharulmd/EdgePhyGraph`**).
2. Select **Runtime -> Change runtime type -> L4 GPU** (24 GB VRAM) and click **Save**.
3. In **Cell 1 (`02_setup_config.py`)**, choose your run mode:
   - `MODE = "quick_verify"` (~12–15 min on L4): IEEE 39-bus, 1 seed, 5 repeats, `Qwen2.5-7B-Instruct`, all baselines, ablations, PCS audit, and figures.
   - `MODE = "full_paper"` (default, ~60–75 min on L4; set `USE_GOOGLE_DRIVE = True` to auto-backup): IEEE 39-bus + IEEE 118-bus, 3 seeds (`[42, 123, 2026]`), 8 chronological repeats + 2 zero-day repeats (`8,600` windows), `Qwen2.5-7B-Instruct` + `Qwen2.5-3B-Instruct`, all stress tests, figures, and checkpoints.
4. Click **Runtime -> Run all**. Verify the built-in scientific sanity checks printed during execution:
   - `Ybus Kirchhoff mismatch < 1e-4 p.u.` (observed: `3.31e-11 p.u.` on IEEE 39-bus).
   - `WLS-Chi2 BDD` benign FAR $\approx 5\%$ and full-AC stealth evasion rate $> 95\%$ on IEEE 39-bus (`5.67%` FAR, `98.26%` evasion).
5. Cell 10 exports all tables, figures, logs, and checkpoints to `outputs_<MODE>/EdgePhyGraph_SLM_Results_<MODE>.zip`.

### B. Running Locally with Jupyter or Modular Scripts
1. Launch JupyterLab with your GPU environment active:
   ```bash
   jupyter lab notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb
   ```
   *(If running outside Colab, keep `USE_GOOGLE_DRIVE = False` in Cell 1 and comment out the Colab-only `files.download(...)` line at the end of Cell 10 if running non-interactively.)*
2. **Rebuilding the `.ipynb` after editing modular cells (`notebooks/cells/*.py`):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File notebooks/build_notebook.ps1
   ```
   This rebuilds `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb` with LF normalization, round-trip JSON verification, and static Python delimiter-balance checks.

### C. Reproducing Statistical Tests, Figures, and LaTeX Compilation (No GPU Needed)
1. **Verify paired RCA significance tests** (Wilcoxon signed-rank, exact McNemar, rank-biserial $r$, Cohen's $d_z$, Holm-Bonferroni) directly from preserved `full_paper` logs:
   ```bash
   python scripts/compute_rca_stats.py --log results/full_paper/logs/rca_detailed_generations.json
   ```
2. **Regenerate standalone Fig. 1 vector diagram (PDF/PNG/SVG):**
   ```bash
   python scripts/generate_fig1_architecture.py
   ```
3. **Compile camera-ready IEEE IoT-J PDF on Overleaf:**
   - Upload `paper/EdgePhyGraph_SLM_Overleaf.zip` to Overleaf (`New Project -> Upload Project`), set **Compiler -> `pdfLaTeX`** (TeX Live 2024+).
   - Replace the 5 author metadata placeholders on lines 30–38 of `main.tex` (see `paper/SUBMISSION_CHECKLIST_IEEE_IoTJ.md`).
   - Recompile and confirm `<= 8.0` pages with `0` errors.

---

## 10. Co-Simulation Dataset and Preprocessing Procedures

The dataset is generated deterministically on the fly by `notebooks/cells/03_cosim_simulator.py` and `notebooks/cells/04_dataset_builder.py` (no proprietary utility data required):

### Grid Topologies & Cyber Overlay
- **IEEE 39-Bus (New England):** $N = 39$ buses, $N_{\mathrm{gw}} = 6$ BFS-partitioned contiguous substation gateways, $N_{\mathrm{pdc}} = 2$ regional PDCs, 1 shared WAN router ($|\mathcal{V}_{\mathrm{cyber}}| = 9$).
- **IEEE 118-Bus:** $N = 118$ buses, $N_{\mathrm{gw}} = 10$ BFS-partitioned contiguous gateways, $N_{\mathrm{pdc}} = 3$ regional PDCs, 1 shared WAN router ($|\mathcal{V}_{\mathrm{cyber}}| = 14$).
- **Network Stack:** 30 Hz multi-harmonic diurnal load trajectories (shifted phase per repeat), 35 dB nominal Gaussian sensor noise, 100 Mbps LAN hops, PDC MitM processing queue, 10 Mbps WAN bottleneck with Pareto cross-traffic (`2.8 Mbps` nominal; `8.4 Mbps` during `wan_congestion`), plus benign gateway housekeeping jitter (`1.4–3.6 ms` on 8% of frames).

### Multi-Modal Features (Train-Only Z-Score Standardized)
- **Physical Node Channels (`6` per bus, $W = 15$ frames = $0.5\text{ s}$):** $[V_i, \theta_i, P_i, Q_i, f_i, \Delta P_i^{\mathrm{bal}}]$.
- **Cyber Node Channels (`8` per gateway/PDC/router):** (1) IAT mean, (2) IAT jitter (std), (3) UDP drop ratio, (4) TCP retransmission rate, (5) payload length delta, (6) payload Shannon byte entropy (**zero label bits in wire bytes**), (7) sequence-number gap, (8) end-to-end RTT residual.
- **Physical Edge Attributes (`4` per line/transformer):** $[G_{uv}, B_{uv}, |Y_{uv}|, S_{uv}^{\max}]$.

### 11 Scenarios per Repeat (5 Benign + 6 Stealthy AC-FDIA)
- **Benign (5):** `nominal`, `wan_congestion`, `n1_line_trip` (live $\mathbf{Y}_{\mathrm{bus}}$ update), `gen_outage` (75% non-slack curtailment), `steep_load_ramp` (`+11%` over 1.0 s).
- **Stealthy AC-FDIA (6):** `sparse_ac` ($\Delta V{=}+4.2\%$, $\Delta\theta{=}+6.2^\circ$), `line_overload` ($\Delta V{=}-3.2\%$, $\Delta\theta{=}-9.0^\circ$), `load_redistribution` ($\pm 5.0^\circ$ zero-sum load shift), `slow_ramp` ($10\%\to 100\%$ linear ramp), `partial_knowledge` (unperturbed boundary neighbor gateway), `timing_mimicry` (adaptive inline MitM $\Delta t \in [0.35, 1.05]\text{ ms}$ overlapping benign jitter).

### Exact `full_paper` Dataset Splits (Strict Repeat-Level Chronological + Zero-Day)
| Grid | Split | Total Windows | Attack Windows | Benign Windows | Attack Ratio (%) |
|---|---|---:|---:|---:|---:|
| IEEE 39-Bus | `train` (5 repeats) | 2,365 | 690 | 1,675 | 29.2% |
| IEEE 39-Bus | `val` (1 repeat, tunes $\tau^*, \tau_{\mathrm{node}}^*$) | 473 | 138 | 335 | 29.2% |
| IEEE 39-Bus | `test` (2 repeats) | 946 | 276 | 670 | 29.2% |
| IEEE 39-Bus | `zeroday` (unseen bus cluster + unseen $N{-}1$) | 516 | 138 | 378 | 26.7% |
| IEEE 118-Bus | `train` / `val` / `test` / `zeroday` | 2,365 / 473 / 946 / 516 | 690 / 138 / 276 / 138 | 1,675 / 335 / 670 / 378 | 29.2% / 26.7% |
| **Total** | **Both Grids Combined** | **8,600** | **2,484** | **6,116** | **28.9%** |

---

## 11. Experimental Configuration, Metrics, and Key Findings

All results below are preserved verbatim from `results/full_paper/` (single **NVIDIA L4 24 GB GPU**, seeds `{42, 123, 2026}`).

### 11.1 Detection & Bus-Level Localization (Chronological Test + Zero-Day Splits)

#### IEEE 39-Bus (3 Seeds, Mean $\pm$ Std)
| Method | Det-F1 (%) | AUC-PR (%) | FAR (%) | Loc-F1 (%) | Zero-Day Loc-F1 (%) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| WLS + $\chi^2$ BDD (post-network) | 26.52 | 33.81 | 5.67 | 0.00 | -- | 2.96 |
| 1D-CNN-BiLSTM | 99.21 ± 0.17 | 99.98 | **0.00** | 94.90 ± 0.68 | 12.40 ± 2.49 | **0.71** |
| ChebNet-FDIA | 98.98 ± 0.30 | 99.81 | 0.45 ± 0.44 | 94.78 ± 0.24 | 81.37 ± 1.54 | 1.57 |
| ST-GATv2 (Phy-Only) | **99.70 ± 0.09** | **100.00** | **0.00** | **95.91 ± 0.14** | **95.23 ± 1.31** | 5.61 |
| Cross-Attn Transformer | 99.09 ± 0.45 | 99.92 | 0.20 ± 0.19 | 95.18 ± 0.13 | 85.95 ± 0.97 | 1.89 |
| HGT (Hetero, No-Phy) | 99.27 ± 0.00 | 99.89 | 0.20 ± 0.07 | 92.80 ± 1.40 | 94.37 ± 1.50 | 2.97 |
| Abl: Cyber-Only | 94.40 ± 0.29 | 98.50 | 1.49 ± 0.53 | 54.03 ± 1.21 | 39.86 ± 2.71 | 5.04 |
| Abl: Unweighted Edges | 99.27 ± 0.15 | 99.96 | 0.25 ± 0.07 | 94.34 ± 0.24 | 86.80 ± 1.13 | 6.59 |
| **EdgePhyGraph-SLM (Ours)** | **99.08 ± 0.40** | **99.96** | **0.00** | **94.76 ± 0.15** | **88.26 ± 4.15** | **7.00** |

#### IEEE 118-Bus (3 Seeds, Mean $\pm$ Std — $3\times$ Grid Scale)
| Method | Det-F1 (%) | AUC-PR (%) | FAR (%) | Loc-F1 (%) | Zero-Day Loc-F1 (%) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| WLS + $\chi^2$ BDD* | 45.17 | 29.18 | 100.00 | 0.00 | -- | 41.06 |
| 1D-CNN-BiLSTM | 97.27 ± 0.44 | 99.76 | 0.95 ± 0.28 | 94.27 ± 0.22 | 4.41 ± 0.71 | **0.73** |
| ChebNet-FDIA | 97.93 ± 0.10 | 99.80 | 0.45 ± 0.24 | 93.90 ± 0.32 | 80.87 ± 7.18 | 1.59 |
| ST-GATv2 (Phy-Only) | 98.31 ± 0.16 | 99.91 | 0.70 ± 0.37 | 94.14 ± 0.28 | 87.68 ± 1.44 | 5.68 |
| Cross-Attn Transformer | 98.37 ± 0.16 | **99.92** | 0.65 ± 0.14 | 94.60 ± 0.36 | 84.85 ± 2.77 | 1.91 |
| HGT (Hetero, No-Phy) | 97.48 ± 0.25 | 99.53 | 1.24 ± 0.39 | 94.12 ± 0.28 | 84.00 ± 4.64 | 3.12 |
| Abl: Cyber-Only | 93.42 ± 0.71 | 98.85 | 1.54 ± 0.60 | 47.85 ± 1.11 | 19.14 ± 1.55 | 5.01 |
| Abl: Unweighted Edges | 98.54 ± 0.30 | **99.92** | **0.35 ± 0.14** | 94.47 ± 0.21 | 92.02 ± 1.74 | 6.75 |
| **EdgePhyGraph-SLM (Ours)** | **98.55 ± 0.15** | **99.87** | **0.55 ± 0.19** | **94.78 ± 0.19** | **92.44 ± 1.53** | **7.06** |

*\*Fixed-iteration Gauss-Newton WLS diverges/exceeds $\tau_{\chi^2}$ on noisy post-network IEEE 118-bus frames. On IEEE 118-bus, EdgePhyGraph-SLM ranks **#1** in Det-F1, Loc-F1, Sub-IoU (`94.49%`), and Zero-Day Loc-F1 (`92.44%`, vs. `4.41%` for flat `1D-CNN-BiLSTM`) with only `+0.06 ms` latency overhead.*

![Baselines and Ablations on IEEE 39-Bus](results/full_paper/figures/fig3_baselines_ablation.png)

### 11.2 RCA Quality, Closed-Loop AC-OPF PCS, Hallucination Audit & L4 Edge Profiling ($N_{\mathrm{eval}} = 44$)

| SLM Variant | Det-F1 (%) | ROUGE-L (%) | BERTSc. (%) | PCS $\uparrow$ (%) | EG-HR $\downarrow$ (%) | Topo-HR (%) | TTFT (ms) | RCA (ms) | VRAM (GB) | Power (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot Qwen2.5-7B | 70.59 | 9.32 | 75.00 | 50.00 | 44.03 | 0.00* | 252 | **9,852** | 9.28 | 63.0 |
| Text-Only QLoRA (7B) | 70.27 | 48.81 | 90.44 | 65.55 | 30.33 | 25.00 | 280 | 10,314 | 9.50 | 57.2 |
| Ours w/o InfoNCE (7B) | **100.00** | 75.73 | 95.72 | 95.71 | 1.22 | 0.97 | 307 | 12,672 | 9.56 | 56.8 |
| Ours Linear-Proj (7B) | **100.00** | **77.39** | **96.08** | 95.61 | 1.08 | **0.45** | 307 | 12,646 | 9.56 | 57.1 |
| **EdgePhyGraph-SLM (7B)** | **100.00**† | 72.99 | 95.24 | **95.43**† | **1.31**† | 0.97 | 307 | 12,664 | 9.56 | 56.5 |
| **EdgePhyGraph-SLM (3B)** | **100.00**† | 77.12 | 95.87 | **96.13**† | **0.71**† | 0.57 | **164** | 13,947 | **4.24** | **46.6** |

*\*Zero-shot cites valid bus IDs (`Topo-HR = 0.00%`) yet triggers `100.0%` FAR and `88.07%` causal hallucination. †Statistically significant vs. `Text-Only QLoRA (7B)` ($p < 10^{-3}$, paired Wilcoxon/McNemar, Holm-Bonferroni corrected).*

**Key Statistical & Stress-Test Findings:**
- **Paired Statistical Validation (`scripts/compute_rca_stats.py`, $N_{\mathrm{eval}}=44$):**
  - `Ours (7B)` vs. `Text-Only QLoRA (7B)`: PCS `+29.89 pp` ($p = 2.28 \times 10^{-5}$, $r = 0.963$); EG-HR `-29.02 pp` (**95.7% relative reduction**, $p = 3.88 \times 10^{-5}$, $r = -1.000$, 0 losses); exact McNemar alert classification $p = 9.77 \times 10^{-4}$.
  - `Ours (3B)` vs. `Text-Only QLoRA (7B)`: PCS `+30.59 pp` ($p = 1.20 \times 10^{-5}$); EG-HR `-29.62 pp` (**97.7% relative reduction**, $p = 3.52 \times 10^{-5}$); statistically equivalent to `Ours (7B)` ($p = 0.48$ PCS, $p = 0.18$ EG-HR) while cutting VRAM by **55.6%** (`4.24 GB`), TTFT by **46.6%** (`164 ms`), and GPU power by **17.5%** (`46.6 W`).
  - `Ours (7B)` vs. `Zero-Shot Qwen2.5-7B`: PCS & EG-HR $p < 10^{-8}$; exact McNemar $p = 1.91 \times 10^{-6}$.
- **Per-Scenario & Robustness:** 100.0% accuracy / 0.0% FAR on all 5 benign classes (`670` windows) and 5/6 AC-FDIA modes including `timing_mimicry` (`100.0%` Loc-F1); zero-retrain SNR holds `100.0%` Det-F1 (`0.0%` FAR) from 40 down to 30 dB; masking 30% of PMUs (`70%` observability) retains `98.3%` Det-F1 and `80.6%` Loc-F1; Top-$K$ sweep (`K=4,8,12,16` → `66.0%, 96.3%, 98.0%, 99.1%` recall) confirms a clear elbow at $K=8$.

![RCA Physics-Consistency and L4 Latency](results/full_paper/figures/fig4_rca_physics_latency.png)

---

## 12. Reproducibility Guidelines and Artifact Integrity

- **Deterministic Seeding:** All detection/localization runs use fixed seeds `[42, 123, 2026]` (`seed_everything` across Python, NumPy, and PyTorch CPU/CUDA).
- **Zero-Leakage Guarantees:** Verified in `docs/audit_and_fixes.md` (strict repeat-level chronological splits, train-only z-score statistics, validation-only threshold selection $\tau^*, \tau_{\mathrm{node}}^*$, zero tampering bits in wire C37.118/DNP3 frames, unconfounded zero-shot and text-only QLoRA baselines).
- **Trained Checkpoints (Git LFS):** All 6 `full_paper` PyTorch/safetensors weight files (`55.9 MiB` total) are versioned under `checkpoints/` via Git LFS so inference, auditing, and ablation extensions can resume without re-running the 60-minute training loop.
- **Notebook Execution Outputs Note:** `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb` is the exact canonical 10-cell source notebook built from `notebooks/cells/` via `notebooks/build_notebook.ps1` (stored cleanly with cleared cell output buffers to keep Git diffs clean). Every genuine Colab NVIDIA L4 execution output — all CSVs, LaTeX tables, `metrics_summary.json`, `rca_detailed_generations.json` (`N=44 × 6` full generations), `qualitative_case_study.json`, 300-DPI figures, and trained weights — is preserved unmodified under `results/full_paper/`, `results/quick_verify/`, and `checkpoints/`.

---

## 13. Known Limitations and Future Research Directions

1. **Discrete-Event vs. Hardware-in-the-Loop (HIL) Emulation:** The current testbed uses SimPy discrete-event queues and synthetic multi-harmonic diurnal load curves rather than RTDS/Mininet/Linux-kernel PCAP stacks or live utility PMU traces.
2. **Benign Confounder Subtype Disambiguation in RCA:** While binary attack-vs.-normal separation is 100.0% across the $N_{\mathrm{eval}} = 44$ RCA suite, the SLM occasionally mislabels benign confounder subtypes (e.g., `wan_congestion` vs. `N-1` contingency), accounting for the remaining gap between `100.0%` Det-F1 and `90.45%` $\mathbb{I}_{\mathrm{law}}$.
3. **Inference Engine Optimization:** Full-report decoding takes `12.66 s` (7B) / `13.95 s` (3B) under unoptimized HuggingFace `bitsandbytes` NF4 generation (`~8.5–9.6 tok/s`); integrating `vLLM`, `TensorRT-LLM`, or `llama.cpp` / AWQ engines on embedded NVIDIA Jetson Orin hardware is a direct next step.
4. **Encrypted Telemetry & Safety Preference Alignment:** Extending cyber side-channel extraction to encrypted IEC 62351/TLS streams and applying Direct Preference Optimization (DPO) over AC-OPF-verified vs. constraint-violating RCA pairs.

---

## 14. Citation and References

See [`CITATION.cff`](CITATION.cff) and [`paper/references.bib`](paper/references.bib) (32 IEEE-Xplore-verified references spanning classical state estimation, AC-FDIA, spectral/attentional/heterogeneous GNNs, cyber-physical fusion, QLoRA, and Graph-LLMs).

```bibtex
@article{edgephygraphslm2026,
  title   = {{EdgePhyGraph-SLM}: Physics-Grounded Multi-Modal Graph-Language Alignment for Stealthy {FDIA} Detection and Root-Cause Analysis in Smart Grid {IIoT}},
  author  = {EdgePhyGraph-SLM Authors},
  journal = {IEEE Internet of Things Journal (Under Preparation / Submission)},
  year    = {2026},
  url     = {https://github.com/mazharulmd/EdgePhyGraph}
}
```
*(Update the `author` and DOI fields once the manuscript completes IEEE IoT-J peer review.)*

---

## License

Code, notebooks, scripts, and documentation are released under the [MIT License](LICENSE). Third-party base language model weights (`Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`) are downloaded directly from Hugging Face and remain governed by their respective upstream licenses.
