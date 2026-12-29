# EdgePhyGraph

**Detecting, localizing and undoing stealthy false data injection attacks on power-grid telemetry, with optional on-device root-cause reports.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Read this first.** The repository holds two generations of results.
> **Benchmark v1** (`results/full_paper/`) is the run behind the current manuscript. An audit found that it leaks the attack label and tests on the training attacks, so its near-perfect scores do not show generalization ([details](docs/benchmark_v2_and_ami.md#1-defects-of-v1)).
> **Benchmark v2** (`experiments/v2/`) fixes this and is the one to use for new work. Its language-model stage ([`experiments/rca_v2/`](experiments/rca_v2/README.md)) shows a small gain from graph tokens and a fixed template that beats the language model.

## Contents

[Overview](#overview) · [Architecture](#architecture) · [Install](#install) · [Quick start](#quick-start) · [Reproduce the results](#reproduce-the-results) · [Results](#results) · [Templates for the runs still to do](#templates-for-the-runs-still-to-do) · [Benchmark v2](#benchmark-v2) · [Layout](#layout) · [Limitations](#limitations) · [Citation](#citation)

## Overview

An attacker who knows the grid model can forge measurements that satisfy the AC power-flow equations, so residual tests see nothing. EdgePhyGraph screens every 0.5 s window of PMU data (15 frames at 30 Hz) together with traffic features of the substation gateways, and answers three questions:

| Question | Output |
|---|---|
| Is this window forged? | Alarm probability |
| Which buses were forged? | Cut-set of affected buses |
| What were the true values? | State bias ĉ, forged injections â, cleaned state |

The central component is **Attack-Manifold Inversion (AMI)**. It does not classify buses. It solves for the state bias that explains the telemetry, on the AC Jacobian of the live grid, under the constraint that injections the operator already knows cannot change.

## Architecture

```text
 PMU window  N×15×6 ─► TCN ─┐
 gateway traffic   ×8 ─► TCN ─┴► 2 × hetero-GATv2 on the live topology ─► per bus:
                                                                          expected P,Q ŝ
                                                                          uncertainty Σ
                                                                          prior odds g
                                                                              │
 received V,θ + live Y_bus ─► AC Jacobian J ─► zero-injection reduction S ────┤
                                                                              ▼
                              ĉ = ΓSᵀ(SΓSᵀ+Σ)⁻¹(s_rx − ŝ),  Γ = diag(s₀²eᵍ),  3 unrolled updates of g
                                                                              │
             â = h(x_rx) − h(x_rx − ĉ) ◄──────────────────────────────────────┤
                                                                              ▼
                      alarm probability · cut-set (footprint of forged buses) · cleaned state
                                                                              │ on alarm only
                                                                              ▼
                      Top-K embeddings ─► projector ─► 4-bit Qwen2.5 ─► root-cause report ─► AC-OPF audit
```

| Stage | Code |
|---|---|
| Grid and network simulation | [`03_cosim_simulator.py`](notebooks/cells/03_cosim_simulator.py) |
| Windows, splits, scaling | [`04_dataset_builder.py`](notebooks/cells/04_dataset_builder.py) |
| PH-STGNN encoder and baselines | [`05_models_and_losses.py`](notebooks/cells/05_models_and_losses.py) |
| **AMI layer, network, loss, training** | [`05b_attack_manifold_inversion.py`](notebooks/cells/05b_attack_manifold_inversion.py) |
| QLoRA report generation | [`07_train_slm_qlora.py`](notebooks/cells/07_train_slm_qlora.py) |
| Report audit (published and strict) | [`08_pcs_audit_and_profiling.py`](notebooks/cells/08_pcs_audit_and_profiling.py) |

Derivations: [methodology](docs/methodology.md) and [benchmark v2 and AMI](docs/benchmark_v2_and_ami.md#2-method).

## Install

Detection, localization, audit and profiling need no GPU.

```bash
git clone https://github.com/mazharulmd/EdgePhyGraph.git
```

```bash
cd EdgePhyGraph && python -m venv .venv && . .venv/bin/activate
```

```bash
pip install -r requirements-cpu.txt
```

The language-model stage needs an NVIDIA GPU with 24 GB (tested on a Colab L4) and `requirements.txt` or `environment.yml`. Published weights are in Git LFS (`git lfs pull`).

## Quick start

Generate one dataset (a few minutes on 4 cores):

```bash
python scripts/make_dataset.py --case ieee39 --seed 42 --out data/ieee39_s42.pkl
```

Train and evaluate the main model and its closest control:

```bash
python scripts/train_eval.py --data data/ieee39_s42.pkl --models AMI "AMI w/o inversion" --out experiments/mine --save-weights
```

Run the tests:

```bash
python -m pytest
```

## Reproduce the results

| Step | Command |
|---|---|
| 1. Datasets (seeds 42, 43, 44) | `python scripts/make_dataset.py --case ieee39 --seed 42 --out data/ieee39_s42.pkl` |
| 2. All models and ablations | `python scripts/train_eval.py --data data/ieee39_s42.pkl --out experiments/v2 --save-weights` |
| 3. Tables, confidence intervals, tests | `python scripts/summarize.py --runs experiments/v2 --out experiments/v2/summary` |
| 4. Cost on this device | `python scripts/profile_edge.py --data data/ieee39_s42.pkl --weights experiments/v2 --out experiments/v2/profile_ieee39` |
| 5. Audit of the published run | `python scripts/audit_published_run.py --out experiments/audit_v1/audit.json` |
| 6. Colab notebooks from their cells | `python scripts/build_notebook.py` |
| 7. RCA rerun on v2 (GPU) | [`notebooks/RCA_Rerun_v2_Colab_L4.ipynb`](notebooks/RCA_Rerun_v2_Colab_L4.ipynb), see [`experiments/rca_v2/`](experiments/rca_v2/README.md) |
| 8. Published RCA statistics | `python scripts/compute_rca_stats.py --log results/full_paper/logs/rca_detailed_generations.json` |

Repeat steps 1, 2 and 4 with `--case ieee118` data. The reported 118-bus runs used `--epochs 10` and the models in the table below. On one CPU thread a 39-bus model trains in 4 to 6 minutes and AMI on 118 buses in about 14.

For the full pipeline with language models, open `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb` on a Colab L4 and run all cells. `CONFIG["benchmark"]` selects `"v1"` (default, reproduces the manuscript) or `"v2"`.

**Protocol.** Thresholds and checkpoints are chosen on validation data only. Scaling uses clean training windows only. Seeds change the dataset (attack targets, outages, load paths, noise) *and* the initialization. Tables show mean ± sample standard deviation. Significance tests resample episodes, not overlapping windows.

## Results

**Benchmark v2**, three dataset seeds, mean ± sample standard deviation. Full tables with all ablations, confidence intervals and tests: [`experiments/v2/summary.md`](experiments/v2/summary.md).

| Grid | Model | Det-F1 test | Loc-F1 test | Det-F1 zero-day | Loc-F1 zero-day | Forged P/Q error test (p.u.) |
|---|---|---:|---:|---:|---:|---:|
| 39 | AMI | **93.7 ± 1.9** | **77.7 ± 2.2** | **95.1 ± 1.1** | **68.9 ± 4.7** | **0.139 ± 0.014** |
| 39 | AMI w/o inversion | 89.7 ± 3.5 | 74.1 ± 1.5 | 92.2 ± 2.8 | 66.2 ± 3.1 | 0.384 ± 0.059 |
| 39 | PH-STGNN | 92.7 ± 1.9 | 75.0 ± 4.0 | 93.3 ± 0.5 | 64.7 ± 1.6 | – |
| 39 | ARMA-GNN | 85.3 ± 2.4 | 65.9 ± 2.1 | 88.5 ± 3.4 | 65.4 ± 3.5 | – |
| 39 | WLS-LNR | 22.3 ± 1.5 | 10.9 ± 3.3 | 23.3 ± 3.6 | 13.3 ± 1.6 | – |
| 39 | 1-NN | 45.1 ± 2.1 | 32.9 ± 1.3 | 44.1 ± 9.9 | 17.7 ± 3.1 | – |
| 118 | AMI | **85.8 ± 2.0** | **67.8 ± 4.4** | **91.3 ± 1.2** | **68.7 ± 4.0** | **0.035 ± 0.008** |
| 118 | AMI w/o inversion | 81.5 ± 1.4 | 57.2 ± 2.0 | 85.7 ± 2.9 | 60.4 ± 0.9 | 0.071 ± 0.007 |
| 118 | PH-STGNN | 78.2 ± 0.2 | 58.5 ± 3.8 | 83.7 ± 3.9 | 60.9 ± 3.5 | – |
| 118 | ARMA-GNN | 78.3 ± 2.6 | 56.2 ± 4.4 | 83.0 ± 1.7 | 59.7 ± 4.0 | – |
| 118 | WLS-LNR | 19.9 ± 5.8 | 7.4 ± 1.7 | 21.8 ± 4.2 | 9.4 ± 2.8 | – |
| 118 | 1-NN | 38.6 ± 3.8 | 10.1 ± 3.2 | 30.0 ± 4.0 | 3.2 ± 1.3 | – |

*Forged P/Q error*: RMSE on forged buses after correction; the received telemetry is at 0.386 (39 buses) and 0.080 p.u. (118 buses).

What the ablations say (paired differences over the pooled episodes, so they differ slightly from subtracting the means above):

- Removing only the inversion costs 2.7 to 10.4 points of Loc-F1. It is the component that matters.
- Detection on the 39-bus grid is **not** significantly better than PH-STGNN on the test split.
- Live topology and traffic features did **not** improve localization on the 39-bus grid. On its zero-day split AMI scored 1.3 and 2.2 points higher without them.
- If the attacker misses a gateway, the forgery is inconsistent and AMI can overcorrect single buses.

Details: [results and failures](docs/benchmark_v2_and_ami.md#4-results).

**Cost**, one thread of a 2.1 GHz Xeon, one window at a time (`experiments/v2/profile_*.md`). Not an embedded device.

| Model | Parameters | MFLOPs 39 / 118 | p50 / p99 ms, 39 | p50 / p99 ms, 118 | Working memory 118 (MB) |
|---|---:|---:|---:|---:|---:|
| AMI | 193,021 | 28.5 / 143.5 | 5.1 / 5.7 | 9.1 / 10.6 | 3.4 |
| AMI w/o inversion | 211,037 | 29.3 / 82.8 | 3.4 / 5.2 | 5.6 / 6.2 | 4.3 |
| PH-STGNN | 186,771 | 27.4 / 77.1 | 2.8 / 3.1 | 5.0 / 5.6 | 2.1 |
| ARMA-GNN | 71,938 | 30.6 / 121.3 | 1.5 / 1.7 | 2.9 / 4.2 | 2.1 |

FLOPs exclude the linear solves of AMI.

### Root-cause reports on v2

Qwen2.5-7B, 39-bus grid, three dataset seeds, mean (sample standard deviation) in %. The metric, the tests and the conclusion rules were [fixed before the run](experiments/rca_v2/PLAN.md). Full tables: [`summary_7B.md`](experiments/rca_v2/summary_7B.md).

| System | Accuracy, test | Target F1, test | PCS strict, test | Accuracy, zero-day | Target F1, zero-day |
|---|---:|---:|---:|---:|---:|
| Detector + fixed template, no language model | **73.2 (3.5)** | **57.7** | **24.5** | **73.0 (1.2)** | **52.0** |
| QLoRA with detector text and graph tokens (full) | 68.3 (4.3) | 56.1 | 13.6 | 60.7 (3.2) | 8.2 |
| QLoRA with detector text | 66.1 (4.5) | 52.2 | 7.3 | 59.9 (1.2) | 6.0 |
| QLoRA with graph tokens | 63.4 (1.6) | 42.2 | 11.8 | 54.5 (0.5) | 1.2 |
| QLoRA with telemetry text only | 33.6 (0.6) | 0.0 | 7.9 | 32.8 (1.4) | 0.0 |
| Nearest training report | 44.3 (1.4) | 17.8 | 17.9 | 37.9 (1.8) | 0.0 |
| Zero-shot | 12.0 (0.5) | 0.0 | 0.0 | 12.4 (0.1) | 0.0 |

- Graph tokens add 2.2 points to the detector text on the test split (95% CI 0.7 to 3.6, Holm p = 0.003, positive in all seeds). On the zero-day split the gain is 0.7 points and not significant (p = 0.25).
- The template is 4.9 points (test) and 12.3 points (zero-day) more accurate than the full model, both p < 0.001. **Use the template, not the language model, if accuracy is what you need.**
- The telemetry-only model reports normal operation in all 660 windows, so the large margin over it says little about graph tokens.

### Published v1 run (kept for the record)

Unmodified in [`results/full_paper/tables`](results/full_paper/tables). Not comparable with v2 and not evidence of generalization.

| Grid | Model | Det-F1 | Loc-F1 | Zero-day Loc-F1 | L4 latency (ms) |
|---|---|---:|---:|---:|---:|
| 39 | EdgePhyGraph-SLM (PH-STGNN) | 99.08 ± 0.40 | 94.76 ± 0.15 | 88.26 ± 4.15 | 7.00 |
| 39 | ST-GATv2 (physical only) | **99.70 ± 0.09** | **95.91 ± 0.14** | **95.23 ± 1.31** | 5.61 |
| 39 | Nearest training window, no learning | 97.61 | – | – | – |
| 118 | EdgePhyGraph-SLM (PH-STGNN) | **98.55 ± 0.15** | **94.78 ± 0.19** | **92.44 ± 1.53** | 7.06 |
| 118 | ST-GATv2 (physical only) | 98.31 ± 0.16 | 94.14 ± 0.28 | 87.68 ± 1.44 | 5.68 |

## Templates for the runs still to do

Fill these only from files written by the scripts. "–" means not run.

**Embedded device** (`scripts/profile_edge.py`, unchanged, on the target)

| Device | Model | p50 / p95 / p99 (ms) | Misses 33 ms (%) | Peak memory (MB) | Power (W) | Energy per window (mJ) |
|---|---|---|---|---|---|---|
| Jetson Orin Nano | AMI | – | – | – | – | – |
| Jetson Orin Nano | PH-STGNN | – | – | – | – | – |

## Benchmark v2

| | v1 (published) | v2 |
|---|---|---|
| Attack targets | One fixed set per mode, same in all splits | Drawn per episode; held-out pool for `zeroday` |
| Outaged lines | Zero-day line also in validation | Disjoint pools, no islanding |
| Traffic on attacked gateways | Extra padding, no housekeeping, more retransmissions | Only the delay of the man in the middle |
| Attack size | Up to 91 p.u. at one bus | 15–50% of a bus's own apparent power |
| Known injections | Changed by the attack | Zero-injection and generator buses preserved |
| Label of a window | Attacked for ≥ 60% of the steps | State at the end; ambiguous windows dropped |
| 118-bus shunts | Counted twice | Mismatch 1.1e-10 p.u. |

Per seed and grid: 605 episodes (330 train, 55 validation, 110 test, 110 zero-day) from 11 scenarios (5 benign, 6 attacks); `test` has unseen operating points, `zeroday` also has unseen target buses and unseen line outages.

## Layout

```text
notebooks/cells*/    sources of the two notebooks (edit here, then run scripts/build_notebook.py)
scripts/             command-line tools listed above
tests/               physics, leakage, model, audit and tooling tests, each with a failing control
experiments/         new results (v2 benchmark, audit of v1, RCA rerun with its plan and inputs)
results/             published v1 outputs, never modified
checkpoints/         published v1 weights (Git LFS)
docs/                benchmark v2 and AMI, methodology, earlier audit
paper/               manuscript sources
```

## Limitations

- Simulated grids and traffic only. No field data and no hardware in the loop.
- The attacker of v2 keeps known injections intact and stays below 50% of a bus's load. Other attackers are not covered.
- AMI needs correct breaker status and `Y_bus`, and PMU angles at every bus.
- The language-model stage was evaluated on one grid with one base model (Qwen2.5-7B) and three training runs per condition. A fixed template was more accurate.
- Costs were measured on a server CPU. Nothing has been measured on an embedded device.

## Citation

See [`CITATION.cff`](CITATION.cff). The manuscript is in preparation, so there is no DOI yet.

## License

[MIT](LICENSE). Qwen2.5 weights are downloaded from Hugging Face under their own licenses.
