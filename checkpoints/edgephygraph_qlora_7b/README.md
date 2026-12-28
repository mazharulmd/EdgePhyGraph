---
base_model: Qwen/Qwen2.5-7B-Instruct
library_name: peft
pipeline_tag: text-generation
license: mit
tags:
- base_model:adapter:Qwen/Qwen2.5-7B-Instruct
- lora
- qlora
- smart-grid
- fdia
- root-cause-analysis
- transformers
---

# EdgePhyGraph-SLM QLoRA Adapter (`Qwen2.5-7B-Instruct`)

This directory contains the Stage-2 4-bit NF4 QLoRA adapter (`r=16`, `alpha=32`, `dropout=0.05`, targeting `q_proj, k_proj, v_proj, o_proj`) trained jointly with `checkpoints/projector_7b_joint.pt` on top of the frozen `PH-STGNN` encoder (`checkpoints/best_ph_stgnn_ieee39.pt`).

## Pairing Requirement

This adapter expects **8 projected soft graph tokens** (`[K=8, d_llm=3584]`) spliced between the system/prefix embeddings and structured telemetry prompt, produced by:
1. `checkpoints/best_ph_stgnn_ieee39.pt` (`PH-STGNN`, `d_g=128`, `H=4`, `L=2`, `K=8`)
2. `checkpoints/projector_7b_joint.pt` (`SwiGLU` projector with topological asset embeddings and `s_emb` scaling)

## Training Summary (`full_paper` Run)
- **Base Model:** `Qwen/Qwen2.5-7B-Instruct` loaded in 4-bit NF4 with double quantization and `bfloat16` compute
- **Optimizer:** `PagedAdamW8bit`, cosine decay, 10% linear warmup, effective batch size `8` (`2 x 4` gradient accumulation), `2` epochs on `660` stratified IEEE 39-bus training windows
- **Learning Rates:** `2.0e-4` (LoRA adapters), `5.0e-4` (SwiGLU projector)
- **Objective:** Entity-weighted causal cross-entropy (`w_l = 2.0` on factual grid/cyber entities, `w_l = 1.0` otherwise)
- **Hardware:** Single NVIDIA L4 GPU (24 GB VRAM)

## Verified Test Performance (`N_eval = 44`, IEEE 39-Bus)
- **RCA Alert Det-F1:** `100.00%` (`0.00%` FAR)
- **Closed-Loop AC-OPF Physics-Consistency Score (PCS):** `95.43%` (`I_topo = 99.03%`, `I_law = 90.45%`, `I_safe = 97.05%`)
- **Entity-Grounded Hallucination Rate (EG-HR):** `1.31%` (`-95.7%` relative reduction vs. independently fine-tuned `Text-Only QLoRA (7B)`, paired Wilcoxon $p = 3.88 \times 10^{-5}$)
- **ROUGE-L / BERTScore-F1:** `72.99%` / `95.24%`
- **NVIDIA L4 Profiling:** `9.56 GB` peak VRAM, `306.6 ms` TTFT, `56.5 W` average GPU power

## Framework Versions
- PEFT `0.22.0` (compatible with `peft>=0.13.0`, `transformers>=4.45.0`, `bitsandbytes>=0.44.0`)
