# AGENTS.md — AI Coding Assistant Guide for EdgePhyGraph-SLM

This file provides repository-specific architecture, invariants, workflows, and scientific-integrity rules for autonomous coding agents and AI assistants (Codex, Antigravity, GitHub Copilot, ChatGPT, Claude, etc.) operating on `EdgePhyGraph`.

---

## 1. Project Identity & Scientific Goal

- **Project:** **EdgePhyGraph-SLM** — *Physics-Grounded Multi-Modal Graph-Language Alignment for Stealthy FDIA Detection and Root-Cause Analysis in Smart Grid IIoT*.
- **Target Publication:** *IEEE Internet of Things Journal (IEEE IoT-J)*, Area: *IoT Security and Edge Intelligence*, Single-Blind, Traditional/Subscription track, **strictly `<= 8.0` pages** (`\documentclass[journal]{IEEEtran}`).
- **Core Stack:** Pure-Python `Pandapower` (AC PF, `makeYbus`, analytical AC WLS-$\chi^2$ BDD, AC-OPF `pp.runopp`) + `SimPy` (binary IEEE C37.118.2 UDP + DNP3 TCP) + `PyTorch` (`PH-STGNN`, SwiGLU projector, 6 neural/graph baselines) + `Transformers` / `PEFT` / `bitsandbytes` (4-bit NF4 QLoRA `Qwen2.5-7B-Instruct` and `Qwen2.5-3B-Instruct` on a single 24 GB NVIDIA L4 GPU).

---

## 2. Source-of-Truth Hierarchy (Never Break Sync)

| Artifact | Authoritative Source | Derived / Downstream Outputs |
|---|---|---|
| Experimental Pipeline | `notebooks/cells/01_intro.md` .. `10_export_and_package.py` | `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb` (rebuilt via `notebooks/build_notebook.ps1`) |
| Published Experimental Numbers | `results/full_paper/` (`metrics_summary.json`, `tables/*.csv`, `logs/*.json`) | `paper/main.tex`, `README.md`, `paper/figures/*.pdf` |
| Paired Statistical Tests | `results/full_paper/logs/rca_detailed_generations.json` | Computed deterministically via `scripts/compute_rca_stats.py` |
| Trained Weights | `checkpoints/` (tracked via Git LFS: `*.pt`, `*.safetensors`) | Paired with `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) |
| Camera-Ready Manuscript | `paper/main.tex` + `paper/references.bib` + `paper/figures/*.pdf` | `paper/EdgePhyGraph_SLM_Overleaf.zip` + `paper/EdgePhyGraph_SLM_Paper.pdf` |

**Workflow Rule:** When modifying notebook code, ALWAYS edit the modular source files under `notebooks/cells/` first, then regenerate `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb` using `notebooks/build_notebook.ps1`. Never edit the raw JSON of `.ipynb` directly unless syncing back to `notebooks/cells/`.

---

## 3. Non-Negotiable Scientific Integrity & Zero-Leakage Invariants

Nine critical research-integrity bugs were audited and eliminated in [`docs/audit_and_fixes.md`](docs/audit_and_fixes.md). **Never reintroduce any of the following:**

1. **No Label Leakage in Wire Bytes:** Binary IEEE C37.118.2 UDP frames MUST keep `STAT=0x0000` with real CRC-32 and zero ground-truth tampering bits in payload bytes. Track attack metadata strictly out-of-band.
2. **Strict Repeat-Level Chronological Splits:** Train/val/test splits MUST be partitioned by whole repeat ID (`train_reps=5`, `val_reps=1`, `test_reps=2` in `full_paper`), never by slicing concatenated scenario lists. Every split must contain all 11 scenarios with zero overlapping sliding windows across boundaries.
3. **Train-Only Standardization & Val-Only Thresholds:** Z-score mean/std scalers must be fit strictly on the `train` split; decision thresholds $(\tau^*, \tau_{\mathrm{node}}^*)$ must be tuned strictly on `val`.
4. **Topologically Contiguous Gateways & Post-Network BDD Verification:** Gateways must be partitioned via BFS over $\mathbf{Y}_{\mathrm{bus}}$ (not modulo bus indexing). Full-knowledge AC-FDIAs must intercept all gateways covering the coupled cut-set $\mathcal{B}_{\mathrm{aff}}$ atomically; WLS-$\chi^2$ BDD must be evaluated on *received post-network* frames using exact `makeYbus` bus-index lookup (`Kirchhoff mismatch < 1e-4 p.u.`).
5. **Unconfounded LLM/SLM Baselines:** `Zero-Shot Qwen2.5-7B` and `Text-Only QLoRA (7B)` MUST receive raw text-serialized telemetry ONLY — zero graph tokens and zero PH-STGNN logits or Top-$K$ hints. `Text-Only QLoRA` must be fine-tuned independently from scratch.
6. **True Closed-Loop AC-OPF PCS Auditing:** Restore the exact episode operating state and topology before auditing; run real `pp.runopp()` (with bounded AC-PF fallback), never dummy `pp.runpp()` alone, because power flow ignores `max_loading_percent`.
7. **Zero Fabrication Policy:** Never fabricate, edit, or smooth metrics in `results/`, `paper/main.tex`, or `README.md`. Never fabricate author names, affiliations, ORCIDs, or BibTeX DOIs. Preserve all existing `results/` files verbatim.

---

## 4. Architecture & Memory Constraints (NVIDIA L4, 24 GB VRAM)

- **PH-STGNN (`05_models_and_losses.py`):** `d_g = 128`, `H = 4` heads, `L = 2` heterogeneous GATv2 layers with additive admittance bias $\psi_{uv}^{(h)}$, gated `c2p`/`p2c` cross-layer fusion, local Laplacian-contrast node head, `K = 8` Top-$K$ subgraph extraction.
- **SwiGLU Projector (`05_models_and_losses.py`):** Includes learnable topological asset embeddings $\mathbf{E}_{\mathrm{pos}}^{\mathrm{topo}}$ and learnable `s_emb` scaling initialized to `~0.025` (matching Qwen2.5 token-embedding std).
- **4-Bit QLoRA Memory Budget (`07_train_slm_qlora.py`):** Qwen2.5 has a `152k` vocabulary. Always keep:
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  - 4-bit NF4 double quantization + `bfloat16` compute + `gradient_checkpointing` (`use_cache=False`)
  - `PagedAdamW8bit` optimizer
  - Masked `lm_head` projection computed strictly over non-ignored target tokens (`labels != -100`) to avoid materializing full `[B, seq_len, 152064]` float32 logits (prevents CUDA OOM on 24 GB L4).
  - Explicit `eos_token_id` list including Qwen2.5's `<|im_end|>` token.
- **Checkpoint Compatibility:** `checkpoints/edgephygraph_qlora_7b/` MUST be paired with `checkpoints/best_ph_stgnn_ieee39.pt` and `checkpoints/projector_7b_joint.pt` (8 soft tokens of dimension `3584`).

---

## 5. Manuscript & Verification Rules (`paper/`)

- Keep `paper/main.tex` strictly **ASCII-only** (no smart quotes or raw Unicode math; use LaTeX macros), balanced braces/environments, **0 missing/unused citations** (`32/32` matched against `paper/references.bib`), **Abstract 150–250 words** (currently `241` words, single paragraph, 0 citations), and **`<= 8.0` pages** compiled under `\documentclass[journal]{IEEEtran}`.
- Only 5 intentional `\tbd{...}` author metadata placeholders remain in `paper/main.tex` (`L30–L38`); do not leave any metric `\tbd{...}` tags.
- After modifying `paper/main.tex` or `paper/figures/`, rebuild `paper/EdgePhyGraph_SLM_Overleaf.zip` containing `main.tex`, `references.bib`, and strictly the 5 referenced PDF figures (`fig1`, `fig3`, `fig4`, `fig5`, `fig6`).

---

## 6. Quick Verification Commands

```bash
# 1. Verify paired RCA statistical tests (no GPU required)
python scripts/compute_rca_stats.py --log results/full_paper/logs/rca_detailed_generations.json

# 2. Rebuild & validate Colab notebook from modular cells (Windows PowerShell)
powershell -ExecutionPolicy Bypass -File notebooks/build_notebook.ps1

# 3. Regenerate Fig. 1 architecture vector graphic
python scripts/generate_fig1_architecture.py

# 4. Verify Git LFS tracking for checkpoints
git lfs ls-files
```
