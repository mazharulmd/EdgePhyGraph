# EdgePhyGraph

**Detecting and locating stealthy false data injection attacks on power-grid telemetry by inverting the power-flow map.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Two generations of results.**
> **Benchmark v2** (`experiments/v2/`) is behind the current manuscript and is the one to use for new work.
> **Benchmark v1** (`results/full_paper/`) is an earlier run, kept unchanged. An audit found that it leaks the attack label and tests on the training attacks, so its near-perfect scores do not show generalization ([details](docs/benchmark_v2_and_ami.md#1-defects-of-v1)).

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
| 1. Datasets (seeds 42 to 46) | `python scripts/make_dataset.py --case ieee39 --seed 42 --out data/ieee39_s42.pkl` |
| 2. AMI and its ablations | `python scripts/train_eval.py --data data/ieee39_s42.pkl --models AMI "AMI w/o inversion" --out experiments/v2 --save-weights` |
| 2b. Baselines with their tuned settings | `python scripts/train_eval.py --data data/ieee39_s42.pkl --models CNN-BiLSTM Transformer ChebNet ARMA-GNN TCN-GCN PH-STGNN --out experiments/v2/baselines --save-weights` |
| 2c. Learning-free controls | `python scripts/train_eval.py --data data/ieee39_s42.pkl --models 1-NN WLS-LNR "Change rule" "Delay rule" --out experiments/v2` |
| 3. Tables, confidence intervals, tests | `python scripts/summarize.py --runs experiments/v2 experiments/v2/baselines --out experiments/v2/summary` |
| 3b. The same without the development dataset | add `--seeds 43 44 45 46` and use `--out experiments/v2/summary_later_seeds` |
| 3c. Stress tests, controls for correction, alarms per episode | `python scripts/stress_v2.py --data data/ieee39_s42.pkl --out experiments/v2/stress`, then `python scripts/stress_v2.py --summarize experiments/v2/stress` |
| 3d. Facts about the datasets | `python scripts/dataset_facts.py --data data/*.pkl --out experiments/v2/dataset_facts.json` |
| 3e. Attacks during benign events, attacker who queries the detector | `python scripts/adaptive_attack.py --data data/ieee39_s42.pkl`, then `python scripts/adaptive_attack.py --summarize experiments/v2/adaptive` |
| 3f. Calibration of the forecast | `python scripts/calibration.py --data data/*.pkl --out experiments/v2/calibration.json` |
| 3g. The example window of Fig. 2 | `python scripts/example_window.py --data data/ieee39_s43.pkl --out experiments/v2/example_window.json` |
| 3h. Figures of the paper | `python scripts/generate_fig1_architecture.py`, `python scripts/plot_results.py`, `python scripts/plot_stress.py` |
| 3i. Check every number in the manuscript against the result files | `python scripts/paper_numbers.py` |
| 4. Cost on this device | `python scripts/profile_edge.py --data data/ieee39_s42.pkl --weights experiments/v2 experiments/v2/baselines --out experiments/v2/profile_ieee39` |
| 5. Audit of the published run | `python scripts/audit_published_run.py --out experiments/audit_v1/audit.json` |
| 6. Colab notebooks from their cells | `python scripts/build_notebook.py` |
| 7. RCA rerun on v2 (GPU) | [`notebooks/RCA_Rerun_v2_Colab_L4.ipynb`](notebooks/RCA_Rerun_v2_Colab_L4.ipynb), see [`experiments/rca_v2/`](experiments/rca_v2/README.md) |
| 8. Published RCA statistics | `python scripts/compute_rca_stats.py --log results/full_paper/logs/rca_detailed_generations.json` |

Repeat steps 1, 2 and 4 with `--case ieee118` data. The reported 118-bus runs used `--epochs 10` and the models in the table below. On one CPU thread a 39-bus model trains in 4 to 6 minutes and AMI on 118 buses in about 14.

For the full pipeline with language models, open `notebooks/EdgePhyGraph_SLM_Colab_L4.ipynb` on a Colab L4 and run all cells. `CONFIG["benchmark"]` selects `"v1"` (default, the earlier published run) or `"v2"`.

**Protocol.** Thresholds and checkpoints are chosen on validation data only. Scaling uses clean training windows only. Seeds change the dataset (attack targets, outages, load paths, noise) *and* the initialization. Tables show mean ± sample standard deviation. Significance tests resample episodes, not overlapping windows.

## Results

**Benchmark v2**, five dataset seeds, mean ± sample standard deviation in %. All ablations, confidence intervals and tests: [`experiments/v2/summary.md`](experiments/v2/summary.md). Baselines are re-implementations with learning rate and width tuned on validation data.

| Grid | Method | Det-F1 test | False alarms test | Loc-F1 test | Det-F1 unseen targets | Loc-F1 unseen targets |
|---|---|---:|---:|---:|---:|---:|
| 39 | **AMI (EdgePhyGraph)** | 93.3 ± 2.7 | 2.7 ± 2.3 | 77.9 ± 1.7 | 94.6 ± 1.2 | 67.6 ± 4.6 |
| 39 | AMI w/o inversion | 90.0 ± 3.5 | 2.0 ± 0.9 | 74.7 ± 1.7 | 91.3 ± 3.2 | 64.2 ± 5.1 |
| 39 | PH-STGNN | 91.2 ± 1.0 | 3.3 ± 1.6 | 77.2 ± 2.9 | 93.0 ± 1.5 | 63.4 ± 3.1 |
| 39 | TCN-GCN | 87.1 ± 4.5 | 3.6 ± 1.0 | 66.7 ± 3.6 | 90.0 ± 2.4 | 50.7 ± 3.0 |
| 39 | ARMA-GNN | 86.5 ± 2.0 | 2.6 ± 0.8 | 71.5 ± 2.3 | 89.1 ± 3.0 | 65.2 ± 6.2 |
| 39 | ChebNet | 87.9 ± 2.1 | 3.2 ± 2.6 | 71.6 ± 1.7 | 88.5 ± 3.5 | 63.8 ± 5.5 |
| 39 | Transformer | 90.9 ± 1.3 | 2.3 ± 0.9 | 56.8 ± 4.4 | 91.0 ± 2.4 | 40.0 ± 6.8 |
| 39 | CNN-BiLSTM | 69.9 ± 6.8 | 15.3 ± 2.6 | 50.2 ± 7.7 | 64.6 ± 6.6 | 26.6 ± 6.6 |
| 39 | Slowest gateway | 56.2 ± 2.3 | 39.7 ± 12.0 | 22.2 ± 1.9 | 59.0 ± 1.1 | 25.5 ± 1.8 |
| 39 | Largest change in the window | 59.8 ± 2.3 | 16.4 ± 8.4 | 25.9 ± 1.0 | 62.8 ± 2.2 | 30.2 ± 2.6 |
| 39 | Nearest training window | 45.9 ± 1.8 | 15.7 ± 4.1 | 30.4 ± 3.5 | 40.1 ± 8.9 | 15.1 ± 4.2 |
| 39 | Residual test (WLS-LNR) | 22.8 ± 1.5 | 6.8 ± 0.8 | 12.0 ± 2.9 | 23.5 ± 3.7 | 13.4 ± 2.2 |
| 118 | **AMI (EdgePhyGraph)** | 85.6 ± 2.8 | 4.8 ± 2.6 | 67.7 ± 3.2 | 89.7 ± 2.4 | 65.8 ± 6.4 |
| 118 | AMI w/o inversion | 83.1 ± 3.6 | 4.9 ± 1.4 | 59.1 ± 3.6 | 86.0 ± 2.4 | 59.0 ± 2.1 |
| 118 | PH-STGNN | 79.2 ± 5.2 | 10.2 ± 8.6 | 58.8 ± 4.9 | 82.8 ± 3.9 | 60.3 ± 4.5 |
| 118 | TCN-GCN | 77.4 ± 4.7 | 7.4 ± 4.4 | 36.5 ± 3.7 | 80.8 ± 1.5 | 37.2 ± 4.6 |
| 118 | ARMA-GNN | 78.7 ± 4.0 | 5.5 ± 4.3 | 58.5 ± 6.0 | 83.1 ± 1.3 | 60.0 ± 4.4 |
| 118 | ChebNet | 77.8 ± 4.7 | 7.2 ± 5.6 | 54.1 ± 6.0 | 82.3 ± 2.1 | 55.6 ± 3.5 |
| 118 | Transformer | 81.4 ± 3.3 | 6.1 ± 4.5 | 37.4 ± 3.8 | 81.7 ± 3.0 | 32.8 ± 3.1 |
| 118 | CNN-BiLSTM | 53.9 ± 4.2 | 50.7 ± 20.9 | 8.7 ± 1.1 | 51.0 ± 2.1 | 4.6 ± 1.3 |
| 118 | Slowest gateway | 60.0 ± 0.3 | 48.6 ± 4.5 | 5.6 ± 0.2 | 59.7 ± 1.2 | 5.8 ± 0.9 |
| 118 | Largest change in the window | 56.7 ± 2.4 | 25.5 ± 17.1 | 29.0 ± 1.2 | 57.8 ± 2.9 | 28.9 ± 3.2 |
| 118 | Nearest training window | 37.8 ± 3.4 | 16.2 ± 4.3 | 11.0 ± 4.2 | 32.6 ± 4.6 | 4.4 ± 2.7 |
| 118 | Residual test (WLS-LNR) | 19.1 ± 4.4 | 10.4 ± 1.9 | 7.8 ± 1.7 | 22.5 ± 3.1 | 9.2 ± 2.1 |

What the tests say (Loc-F1 differences are means of the per-seed differences, 95% CI over episodes):

- **118-bus grid:** AMI is better than the best baseline by 9.0 points on the test split and 5.5 points for unseen targets. Both intervals exclude zero.
- **39-bus grid:** AMI is better by 2.3 points for unseen targets. For known targets, the tuned PH-STGNN is **as good** (difference 0.8 points, the interval includes zero).
- Removing only the inversion costs 3.2 to 8.6 points in the four settings.
- **Attacker who queries the detector:** if the least visible of 100 random attacks of 25% size is chosen, AMI still catches 90.0% on 39 buses (other networks at most 20.8%). On 118 buses this attacker **evades every detector**, AMI included (0.8% caught). At 50% size AMI catches 74.4% there, the others at most 32.4%. [Table](experiments/v2/adaptive/summary.md)
- The **zero-injection reduction** gains 3.1 points for unseen targets on 39 buses and costs 2.7 on 118, so its effect on accuracy is not consistent.
- The learned **sparse prior** is essential on 118 buses: a ridge penalty instead costs 18.4 and 16.6 points.
- **Live topology** does **not** improve Loc-F1 on either grid, and **traffic features** add only 1.4 and 1.3 points on 118 buses and nothing on 39.
- **Lost gateways:** With one of the gateways silent, AMI keeps 72.1% Loc-F1 on 39 buses and 63.7% on 118 (PH-STGNN 66.4% and 56.0%). With one or two silent, its false-alarm rate stays at or below 7.6% on every dataset, while that of PH-STGNN reaches 91.0% on one.
- **Noise:** at 25 dB instead of 35 dB the inversion no longer improves localization.
- **False alarms rise when loads change:** from 1.7% to 21.9% if the random load shift per episode has a spread of 12% instead of 8% (39 buses). PH-STGNN fails in the same way.
- **Correction:** the injection error on forged buses falls from 0.353 to 0.138 p.u. (39 buses). Keeping the last clean reading reaches 0.028, if such a trusted reading exists.

**Cost**, one thread of a 2.1 GHz Xeon, one window at a time (`experiments/v2/profile_*.md`). Not an embedded device.

| Model | Parameters | MFLOPs 39 / 118 | p50 / p99 ms, 39 | p50 / p99 ms, 118 |
|---|---:|---:|---:|---:|
| AMI | 193,021 | 28.5 / 143.5 | 4.5 / 6.4 | 10.3 / 13.2 |
| AMI w/o inversion | 211,037 | 29.3 / 82.8 | 2.5 / 2.9 | 5.1 / 6.6 |
| PH-STGNN | 733,971 | 104.8 / 292.0 | 3.1 / 3.3 | 10.1 / 11.4 |
| ARMA-GNN | 283,138 | 110.5 / 391.5 | 2.0 / 2.0 | 4.6 / 5.0 |

FLOPs exclude the linear solves of AMI.

### Root-cause reports on v2

Qwen2.5-7B, 39-bus grid, three dataset seeds, mean (sample standard deviation) in %. The metric, the tests and the conclusion rules were [fixed before the run](experiments/rca_v2/PLAN.md). Full tables: [`summary_7B.md`](experiments/rca_v2/summary_7B.md).

| System | Accuracy, test | Target F1, test | PCS strict, test | Accuracy, unseen | Target F1, unseen |
|---|---:|---:|---:|---:|---:|
| Detector + fixed template, no language model | **73.2 (3.5)** | **57.7** | **24.5** | **73.0 (1.2)** | **52.0** |
| QLoRA with detector text and graph tokens (full) | 68.3 (4.3) | 56.1 | 13.6 | 60.7 (3.2) | 8.2 |
| QLoRA with detector text | 66.1 (4.5) | 52.2 | 7.3 | 59.9 (1.2) | 6.0 |
| QLoRA with graph tokens | 63.4 (1.6) | 42.2 | 11.8 | 54.5 (0.5) | 1.2 |
| QLoRA with telemetry text only | 33.6 (0.6) | 0.0 | 7.9 | 32.8 (1.4) | 0.0 |
| Nearest training report | 44.3 (1.4) | 17.8 | 17.9 | 37.9 (1.8) | 0.0 |
| Zero-shot | 12.0 (0.5) | 0.0 | 0.0 | 12.4 (0.1) | 0.0 |

- Graph tokens add 2.2 points to the detector text on the test split (95% CI 0.7 to 3.6, Holm p = 0.003, positive in all seeds). On the unseen split the gain is 0.7 points and not significant (p = 0.25).
- The template is 4.9 points (test) and 12.3 points (unseen) more accurate than the full model, both p < 0.001. **Use the template, not the language model, if accuracy is what you need.**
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

Per seed and grid: 605 episodes (330 train, 55 validation, 110 test, 110 unseen) from 11 scenarios (5 benign, 6 attacks); `test` has unseen operating points, `zeroday` also has unseen target buses and unseen line outages.

## Layout

```text
notebooks/cells*/    sources of the two notebooks (edit here, then run scripts/build_notebook.py)
scripts/             command-line tools listed above
tests/               physics, leakage, model, audit and tooling tests, each with a failing control
experiments/         new results (v2 benchmark with trained weights in Git LFS, audit of v1, RCA rerun with its plan and inputs)
results/             published v1 outputs, never modified
checkpoints/         published v1 weights (Git LFS)
docs/                benchmark v2 and AMI, methodology, earlier audit
paper/               manuscript sources
```

## Limitations

- Simulated grids and traffic only. No field data and no hardware in the loop.
- The attacker of v2 keeps known injections intact and stays below 50% of a bus's load. Other attackers are not covered.
- AMI needs correct breaker status and `Y_bus`, and PMU angles at every bus.
- The detector learns what is normal from its training loads. If loads behave differently, it raises many false alarms and has to be recalibrated.
- The query-based attacker chooses among random attacks. An attacker who optimizes the bias with gradients was not tested.
- The predicted uncertainty is not calibrated ([`calibration.json`](experiments/v2/calibration.json)).
- The language-model stage was evaluated on one grid with one base model (Qwen2.5-7B) and three training runs per condition. A fixed template was more accurate.
- Costs were measured on a server CPU. Nothing has been measured on an embedded device.

## Citation

See [`CITATION.cff`](CITATION.cff). The manuscript is in preparation, so there is no DOI yet.

## License

[MIT](LICENSE). Qwen2.5 weights are downloaded from Hugging Face under their own licenses.
