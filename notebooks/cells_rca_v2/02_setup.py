# ==============================================================================
# CELL 1: Setup. USE_DRIVE keeps finished jobs in your Google Drive across sessions.
# ==============================================================================
USE_DRIVE = True
MODEL = "7B"                       # "3B" runs the edge-sized model (Qwen research license)
REPO = "https://github.com/mazharulmd/EdgePhyGraph.git"
BRANCH = "claude/zealous-hawking-s0uzbf"

import os
import subprocess
import sys


def sh(*cmd, check=True, env=None):
    """Run a command and show its output while it runs."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env={**os.environ, **(env or {})})
    for line in p.stdout:
        print(line, end="")
    if p.wait() and check:
        raise RuntimeError(f"failed: {' '.join(cmd)}")
    return p.returncode


if sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv", check=False):
    raise RuntimeError("No GPU. Runtime -> Change runtime type -> L4 GPU, then run this cell again.")

WORK = "/content/EdgePhyGraph"
if not os.path.isdir(WORK):
    no_lfs = {"GIT_LFS_SKIP_SMUDGE": "1"}          # the stored checkpoints are not needed here
    if sh("git", "clone", "-q", "--depth", "1", "--branch", BRANCH, REPO, WORK, check=False, env=no_lfs):
        sh("git", "clone", "-q", "--depth", "1", REPO, WORK, env=no_lfs)      # branch already merged
os.chdir(WORK)
sh("git", "log", "-1", "--format=repository at %H")
sh(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-rca.txt")

RUNS = os.path.join(WORK, "experiments", "rca_v2", "runs")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RUNS = "/content/drive/MyDrive/EdgePhyGraph_rca_v2/runs"
os.makedirs(RUNS, exist_ok=True)
print("results go to", RUNS)
