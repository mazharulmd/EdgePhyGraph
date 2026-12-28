# CLAUDE.md

This file provides guidance to Claude and Claude Code when working in the `EdgePhyGraph` repository. See [`AGENTS.md`](AGENTS.md) for the complete cross-assistant specification and [`docs/methodology.md`](docs/methodology.md) for full mathematical derivations.

---

## Repository Snapshot

- **Title:** *EdgePhyGraph-SLM: Physics-Grounded Multi-Modal Graph-Language Alignment for Stealthy FDIA Detection and Root-Cause Analysis in Smart Grid IIoT*
- **Target Journal:** *IEEE Internet of Things Journal (IEEE IoT-J)* — `<= 8.0` pages (`IEEEtran` double-column).
- **Core Pipeline:** `notebooks/cells/01_intro.md` through `10_export_and_package.py` compile into the single-file Google Colab L4 notebook `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb`.
- **Preserved Results:** `results/full_paper/` (final 3-seed IEEE 39-bus + IEEE 118-bus + Qwen2.5-7B/3B run, `8,600` windows), `results/quick_verify/` (smoke-test audit trail), and `checkpoints/` (6 trained weight files tracked via Git LFS).

---

## Key Commands

```bash
# Reproduce exact paired Wilcoxon / exact McNemar / Holm-Bonferroni RCA statistics
python scripts/compute_rca_stats.py --log results/full_paper/logs/rca_detailed_generations.json

# Rebuild notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb from notebooks/cells/ (Windows PowerShell)
powershell -ExecutionPolicy Bypass -File notebooks/build_notebook.ps1

# Populate LaTeX placeholders from a fresh metrics_summary.json run
python scripts/populate_latex_results.py \
  --metrics results/full_paper/metrics_summary.json \
  --tables-dir results/full_paper/tables \
  --tex-in paper/main.tex \
  --tex-out paper/main_filled.tex

# Regenerate Fig. 1 vector architecture diagram
python scripts/generate_fig1_architecture.py
```

---

## Coding Conventions & Edit Discipline

1. **Modular Cell Editing:** Edit `notebooks/cells/*.py` rather than hand-editing JSON inside `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb`, then rebuild with `notebooks/build_notebook.ps1`.
2. **Pure-Python Reproducibility:** Keep the co-simulator (`03_cosim_simulator.py`) self-contained in Python (`pandapower` + `simpy`) with no external C++/MPI/NS-3 binary dependencies so the entire pipeline runs cleanly on a single Google Colab L4 GPU.
3. **Preserve Historical Artifacts:** Never overwrite, re-simulate, or modify files inside `results/` or `checkpoints/` unless the user explicitly asks to replace them with a newly executed run.
4. **Prevent CUDA OOM on 24 GB L4:** In `07_train_slm_qlora.py`, preserve `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 4-bit NF4 double quantization, `PagedAdamW8bit`, gradient checkpointing (`use_cache=False`), and masked `lm_head` loss computation over target tokens only.
5. **Enforce All 9 Integrity Fixes (`docs/audit_and_fixes.md`):**
   - Zero tampering flags in binary C37.118/DNP3 frames (`STAT=0x0000`).
   - Strict whole-repeat chronological splits (`train`/`val`/`test`) + held-out zero-day split.
   - Train-only z-score statistics; val-only threshold tuning $(\tau^*, \tau_{\mathrm{node}}^*)$.
   - BFS-contiguous substation gateways; atomic cut-set interception for full-knowledge AC-FDIAs; post-network analytical WLS-BDD.
   - Unconfounded `Zero-Shot` and `Text-Only QLoRA` baselines (no graph tokens, no PH-STGNN hints).
   - Real closed-loop `pp.runopp()` AC-OPF verification in `08_pcs_audit_and_profiling.py`.
6. **LaTeX Discipline (`paper/main.tex`):**
   - Keep pure ASCII, 0 unresolved `\cite`/`\ref`, Abstract within 150–250 words (`241` currently), and final page count strictly `<= 8.0` pages.
   - Do not fabricate author metadata (only the 5 personal `\tbd{...}` author placeholders remain on lines 30–38) or unverified BibTeX DOIs.
   - Keep `paper/EdgePhyGraph_SLM_Overleaf.zip` synchronized whenever `paper/main.tex`, `paper/references.bib`, or `paper/figures/` changes.

---

## Extension Ideas (Aligned With Section VII Future Work)

- Swap SimPy queue emulation for real Mininet/Linux-kernel PCAP replay with IEC 62351/TLS encrypted traffic.
- Export quantized `Qwen2.5-3B` + `PH-STGNN` to `vLLM` / `TensorRT-LLM` and benchmark on NVIDIA Jetson Orin.
- Add Direct Preference Optimization (DPO) using AC-OPF-passing vs. AC-OPF-violating RCA pairs to eliminate benign confounder subtype confusion (`wan_congestion` vs. `N-1`).
