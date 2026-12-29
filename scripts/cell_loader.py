"""
Import the notebook cells as a normal Python module, on CPU, with no side effects.

`notebooks/cells/*.py` stay the single source of truth: this loader parses each cell
and executes only imports, function/class definitions and constant tables, skipping
the top-level statements that install packages, require a GPU, or start training.

    from cell_loader import load_cells
    epg = load_cells()
    sim = epg.CyberPhysicalGridSimulator("ieee39", seed=42)
"""
import ast
import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CELLS = ("03_cosim_simulator.py", "04_dataset_builder.py", "05_models_and_losses.py",
                 "06_train_gnn_baselines.py", "08_pcs_audit_and_profiling.py")
# Module-level names that are plain data and safe to evaluate outside the notebook.
CONSTANT_NAMES = {
    "ATTACK_SCENARIOS", "SCENARIO_LIST", "MODEL_ORDER", "METRIC_KEYS", "BUS_LIST_RE", "CUTSET_RE",
    "SINGLE_BUS_RE", "LINE_RE", "GW_RE", "_OPF_CACHE", "ENTITY_TOKEN_RE", "SLM_SYSTEM_PROMPT",
    "BIAS_RE", "UNSAFE_ACTION_RE",
}

PRELUDE = """
import copy, gc, json, math, os, random, re, struct, threading, time, warnings, zlib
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
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             average_precision_score, confusion_matrix, roc_curve)
HAS_NVML, NVML_HANDLE = False, None

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
"""


def _is_definition(node) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
        return True
    if isinstance(node, ast.Assign):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        return bool(names) and all(n in CONSTANT_NAMES or n.startswith("AMI_") for n in names)
    return False


def load_cells(cells_dir: str = None, cells=None, device: str = None) -> types.ModuleType:
    """Return a module exposing every definition in the requested notebook cells."""
    cells_dir = cells_dir or os.path.join(REPO_ROOT, "notebooks", "cells")
    if cells is None:
        cells = sorted(f for f in os.listdir(cells_dir)
                       if f in DEFAULT_CELLS or f.startswith("05b_"))
    mod = types.ModuleType("edgephygraph_cells")
    mod.__dict__["__file__"] = cells_dir
    exec(compile(PRELUDE, "<cell_loader prelude>", "exec"), mod.__dict__)
    torch = mod.torch
    mod.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    for name in cells:
        path = os.path.join(cells_dir, name)
        with open(path, encoding="utf-8") as f:
            src = "\n".join("" if ln.lstrip().startswith(("!", "%")) else ln for ln in f.read().splitlines())
        tree = ast.parse(src, filename=path)
        tree.body = [n for n in tree.body if _is_definition(n)]
        exec(compile(tree, path, "exec"), mod.__dict__)
    # torch.cuda.synchronize() is called unconditionally by the latency code; make it a no-op on CPU.
    if not torch.cuda.is_available():
        torch.cuda.synchronize = lambda *a, **k: None
    sys.modules.setdefault("edgephygraph_cells", mod)
    return mod


def load_defs(names, device=None, cells_dir: str = None) -> types.ModuleType:
    """
    Only the named functions, classes and constants of the notebook cells, for programs that run
    where the simulator is not installed (the GPU stage of the RCA rerun needs torch and numpy only).
    """
    cells_dir = cells_dir or os.path.join(REPO_ROOT, "notebooks", "cells")
    mod, missing = types.ModuleType("edgephygraph_defs"), set(names)
    exec(compile("import math, random, re, threading, time\nimport numpy as np\nimport torch\nimport torch.nn as nn\n"
                 "import torch.nn.functional as F\nHAS_NVML, NVML_HANDLE = False, None\n"
                 "try:\n    import pynvml\n    pynvml.nvmlInit()\n    NVML_HANDLE, HAS_NVML = pynvml.nvmlDeviceGetHandleByIndex(0), True\n"
                 "except Exception:\n    pass\n", "<load_defs prelude>", "exec"), mod.__dict__)
    mod.device = mod.torch.device(device or ("cuda" if mod.torch.cuda.is_available() else "cpu"))
    for file in sorted(f for f in os.listdir(cells_dir) if f.endswith(".py")):
        with open(os.path.join(cells_dir, file), encoding="utf-8") as f:
            src = "\n".join("" if ln.lstrip().startswith(("!", "%")) else ln for ln in f.read().splitlines())
        tree = ast.parse(src, filename=file)
        name = lambda n: n.name if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else (
            n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else None)
        tree.body = [n for n in tree.body if name(n) in missing]
        missing -= {name(n) for n in tree.body}
        exec(compile(tree, file, "exec"), mod.__dict__)
    if missing:
        raise KeyError(f"not defined in the notebook cells: {sorted(missing)}")
    return mod
