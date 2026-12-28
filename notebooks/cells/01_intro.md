# EdgePhyGraph-SLM: Complete Q1 Experimental Pipeline (Google Colab L4 GPU)

**Paper Title:** *EdgePhyGraph-SLM: Physics-Grounded Multi-Modal Graph-Language Alignment for Stealthy FDIA Detection and Root-Cause Analysis in Smart Grid IIoT*  
**Target Venue:** *IEEE Internet of Things Journal (IEEE IoT-J)* — *IoT Security & Edge Intelligence*  
**Recommended Runtime:** **Google Colab L4 GPU (24 GB VRAM, native `bfloat16`)**

### How to Run
1. Select **Runtime → Change runtime type → L4 GPU** and click **Save**.
2. In **Cell 1**, leave `MODE = "quick_verify"` (~10–12 min on L4) for a full end-to-end smoke test, **or** set `MODE = "full_paper"` (~45–65 min on L4, with `USE_GOOGLE_DRIVE = True` recommended) to generate the final **IEEE 39-bus + IEEE 118-bus, 3-seed ($\mu \pm \sigma$), Qwen2.5-7B + Qwen2.5-3B** publication tables and 300-DPI figures.
3. Click **Runtime → Run all**.

> `CONFIG["benchmark"] = "v1"` (default) reproduces the published run, including the label leaks described in `docs/benchmark_v2_and_ami.md`. Set it to `"v2"` for new experiments.

### Complete Experimental Coverage
| Stage | Cell(s) | What It Executes |
|---|---|---|
| **1. Setup & Config** | Cell 1 | Installs dependencies, checks L4 GPU / BF16 / `pynvml`, optionally mounts Google Drive, sets deterministic seeds & preset `CONFIG`. |
| **2. Co-Simulation** | Cell 2 | `Pandapower` AC PF + exact `makeYbus` + **vectorized analytical Gauss-Newton AC WLS + $\chi^2$ BDD** + `SimPy` SG-IIoT network (dual IEEE C37.118 UDP + DNP3 TCP frames, **zero label leakage in wire bytes**, topologically contiguous BFS Substation Gateways, Regional PDCs, WAN router). Covers **6 stealthy AC-FDIA modes** and **4 benign confounders**. |
| **3. Dataset & Splits** | Cell 3 | Extracts **6 physical channels** ($V, \theta, P, Q, f, \Delta P^{bal}$) and **8 cyber channels** (IAT mean/std, drop ratio, TCP retx rate, pkt-len delta, byte entropy, seq gap, RTT residual). Enforces **strict repeat-level chronological split** (every split contains all 11 scenarios, zero boundary overlap), plus a **Zero-Day unseen target subgraph & unseen $N-1$** test split and **3-style verified RCA corpus**. |
| **4. Models & Losses** | Cell 4 | `PH-STGNN` (dilated 1D-TCN + 2-layer **multi-head edge-conditioned admittance-biased GATv2** + bidirectional cross-layer/cyber fusion + local Laplacian contrast + Top-$K$ subgraph extraction), `SwiGLU` & `Linear` projectors, Focal Loss, Symmetric InfoNCE, **entity-weighted $\mathcal{L}_{RCA}$**, and 6 neural/graph baselines (`1D-CNN-BiLSTM`, `ChebNet-FDIA`, `ST-GATv2`, `Cross-Attn Transformer`, `HGT`, plus ablations). |
| **4b. Attack-Manifold Inversion** | Cell 4b | Defines the AMI layer, network, loss and training loop (solves for the attacker's state bias on the live AC Jacobian). It only defines them; `scripts/train_eval.py` trains and evaluates AMI on benchmark v2. |
| **5. Detection & Stress** | Cell 5 | Multi-seed ($\mu \pm \sigma$) training & benchmarking on IEEE 39-bus (and IEEE 118-bus in `full_paper`), WLS-$\chi^2$ BDD on **received post-network frames**, Table III, Table V (per-scenario & confounder), Zero-Day spatial generalization, SNR sweep (`40→20 dB`), partial PMU observability (`100/70/50%`), and Top-$K$ sweep (`4/8/12/16`). |
| **6. QLoRA Edge SLMs** | Cell 6 | **Unconfounded** SLM comparison: (a) Zero-Shot Base `Qwen2.5-7B-Instruct` on raw text telemetry (no GNN hints), (b) independently trained **Text-Only QLoRA SLM** (no graph tokens, no GNN hints), (c) `EdgePhyGraph-SLM w/o InfoNCE`, (d) `EdgePhyGraph-SLM` (`Qwen2.5-7B-Instruct`), and (e) `Qwen2.5-3B-Instruct` scaling (in `full_paper`). |
| **7. PCS Audit & Profile** | Cell 7 | **True closed-loop AC-OPF/AC-PF PCS verifier** (restores exact episode state, verifies cited buses/lines/gateways, checks isolation & `pp.runopp()` voltage/thermal feasibility), `EG-HR` (topological + causal), `ROUGE-L`, `BERTScore`, and synced L4 profiling (GNN ms, Projector ms, TTFT ms, full RCA ms, tok/s, peak VRAM, `pynvml` Watts). |
| **8. Figures & Export** | Cells 8–9 | Generates 6 publication-grade 300-DPI PDF/PNG figures (including **Fig. 1 system architecture**), saves `metrics_summary.json`, CSVs, and ready-to-paste IEEE LaTeX tables (`ieee_iotj_tables.tex`), copies to Google Drive, and downloads the ZIP archive. |
