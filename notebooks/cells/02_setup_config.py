# ==============================================================================
# CELL 1: Environment Setup, L4 GPU Verification & Master Configuration
# ==============================================================================
!pip install -q --upgrade pip
!pip install -q pandapower simpy scipy scikit-learn matplotlib seaborn rouge-score bert-score networkx numba pynvml tabulate "transformers>=4.45.0" "peft>=0.13.0" "bitsandbytes>=0.44.0" "accelerate>=0.34.0"

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import re
import gc
import json
import math
import time
import zlib
import threading
import copy
import struct
import random
import shutil
import zipfile
import warnings
from collections import deque, defaultdict

import numpy as np
import pandas as pd
import simpy
import pandapower as pp
import pandapower.networks as pn
from pandapower.pypower.makeYbus import makeYbus
from scipy.stats import chi2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
)
from rouge_score import rouge_scorer
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

try:
    from bert_score import score as bert_score_fn
    HAS_BERTSCORE = True
except Exception:
    HAS_BERTSCORE = False

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    HAS_NVML = True
except Exception:
    HAS_NVML = False
    NVML_HANDLE = None

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# USER-EDITABLE RUN PRESET
#   "quick_verify" -> ~10-12 min on L4 (IEEE 39-bus, 1 seed, Qwen2.5-7B)
#   "full_paper"   -> ~45-65 min on L4 (IEEE 39 + 118-bus, 3 seeds, Qwen2.5-7B + 3B)
# ------------------------------------------------------------------------------
MODE = "full_paper"          # Ready for final publication numbers (~60-75 min on L4; set "quick_verify" for ~15 min smoke test)
USE_GOOGLE_DRIVE = False     # Set True to persist outputs & checkpoints to Google Drive
DRIVE_DIR = "/content/drive/MyDrive/EdgePhyGraph_SLM_Outputs"

if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_DIR, exist_ok=True)
    print(f"[Drive] Backups will be saved to: {DRIVE_DIR}")

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

BASE_SEED = 42
seed_everything(BASE_SEED)

OUT_ROOT = f"outputs_{MODE}"
for sub in ["figures", "checkpoints", "tables", "logs"]:
    os.makedirs(os.path.join(OUT_ROOT, sub), exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Select Runtime -> Change runtime type -> L4 GPU.")

device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
bf16_ok = torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if bf16_ok else torch.float16
print(f"[Hardware] GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16: {bf16_ok} | NVML: {HAS_NVML}")
if vram_gb < 15.0:
    print("[Warning] Less than 16 GB VRAM detected; reduce slm_batch_size or use Qwen2.5-3B-Instruct.")

if MODE == "full_paper":
    CONFIG = {
        "mode": "full_paper",
        "cases": ["ieee39", "ieee118"],
        "n_repeats": 8,            # 5 train, 1 val, 2 test (strictly chronological, all 11 scenarios/split)
        "train_reps": 5,
        "val_reps": 1,
        "test_reps": 2,
        "steps_per_ep": 100,       # 3.33s at 30 Hz per episode
        "zeroday_repeats": 2,
        "window_len": 15,          # 0.5s sliding window (15 PMU frames)
        "window_stride": 2,        # ~43 windows/ep -> ~3,784 windows/grid (~7,568 total)
        "snr_db": 35.0,
        "seeds": [42, 123, 2026],
        "gnn_hidden": 128,
        "gnn_heads": 4,
        "gnn_layers": 2,
        "gnn_dropout": 0.20,
        "top_k_nodes": 8,
        "topk_sweep": [4, 8, 12, 16],
        "gnn_epochs": 36,
        "proj_align_epochs": 15,
        "gnn_batch_size": 64,
        "gnn_lr": 1.2e-3,
        "lambda_align": 0.25,
        "beta_node": 1.50,
        "node_focal_alpha": 0.88,
        "snr_sweep": [40.0, 35.0, 30.0, 25.0, 20.0],
        "obs_sweep": [1.0, 0.7, 0.5],
        "slm_models": ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
        "slm_epochs": 2,
        "slm_batch_size": 2,
        "slm_grad_accum": 4,       # Effective batch size = 8 (~165 optimizer steps on 660 samples; 2x quick_verify_v2)
        "slm_lr": 2.0e-4,
        "proj_lr": 5.0e-4,         # Higher projector LR (LLaVA-1.5 recipe)
        "slm_max_train": 660,
        "slm_eval_n": 44,          # 4 stratified samples per scenario
        "slm_max_new_tokens": 180,
        "entity_token_weight": 2.0,
        "run_bertscore": True,
        "bdd_eval_cap": 350,
    }
else:
    CONFIG = {
        "mode": "quick_verify",
        "cases": ["ieee39"],
        "n_repeats": 5,            # 3 train, 1 val, 1 test (all 11 scenarios in every split!)
        "train_reps": 3,
        "val_reps": 1,
        "test_reps": 1,
        "steps_per_ep": 75,        # 2.5s at 30 Hz per episode
        "zeroday_repeats": 1,
        "window_len": 15,
        "window_stride": 4,        # 15 windows/ep -> 825 windows total
        "snr_db": 35.0,
        "seeds": [42],
        "gnn_hidden": 128,
        "gnn_heads": 4,
        "gnn_layers": 2,
        "gnn_dropout": 0.20,
        "top_k_nodes": 8,
        "topk_sweep": [4, 8, 12],
        "gnn_epochs": 26,
        "proj_align_epochs": 12,
        "gnn_batch_size": 32,
        "gnn_lr": 1.5e-3,
        "lambda_align": 0.25,
        "beta_node": 1.50,
        "node_focal_alpha": 0.88,
        "snr_sweep": [40.0, 35.0, 30.0, 25.0],
        "obs_sweep": [1.0, 0.7, 0.5],
        "slm_models": ["Qwen/Qwen2.5-7B-Instruct"],
        "slm_epochs": 2,
        "slm_batch_size": 2,
        "slm_grad_accum": 4,       # Effective batch size = 8 (~82 optimizer steps on 330 samples)
        "slm_lr": 2.5e-4,
        "proj_lr": 6.0e-4,
        "slm_max_train": 330,
        "slm_eval_n": 22,          # 2 stratified samples per scenario
        "slm_max_new_tokens": 180,
        "entity_token_weight": 2.0,
        "run_bertscore": True,
        "bdd_eval_cap": 180,
    }

with open(os.path.join(OUT_ROOT, "config.json"), "w", encoding="utf-8") as f:
    json.dump(CONFIG, f, indent=2)

print("[Config Loaded]", json.dumps(CONFIG, indent=2))
