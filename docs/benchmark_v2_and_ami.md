# Benchmark v2 and Attack-Manifold Inversion

Why the published benchmark (v1) was replaced, the detector built on the new one, and what both show.
Numbers come from committed scripts; paths are given with each table.

[1 Defects of v1](#1-defects-of-v1) · [2 Method](#2-method) · [3 Code changes](#3-code-changes) · [4 Results](#4-results) · [5 Cost](#5-cost) · [6 Next steps](#6-next-steps)

## 1. Defects of v1

Line numbers refer to commit `7f43f56`.

1. Attacked gateways pad 25% of their frames by 4 bytes and benign gateways never do (`03_cosim_simulator.py:726`). `pkt_len_delta` is therefore an attack label. This is the same class of defect as audit item 3 ("label bits on the wire"), in a different byte.
2. Benign housekeeping bursts are switched off while a gateway is attacked, and retransmissions are more likely, so two more cyber features depend on the label.
3. Windows with fewer than 60% attacked steps are labelled benign (`04_dataset_builder.py:248`), so visibly attacked windows count as false alarms or are learned as normal.
4. IEEE 118-bus: bus shunts are inside `Y_bus` *and* inside the injections. The Kirchhoff check printed a 0.402 p.u. warning and the run continued.
5. `load_redistribution` is described as zero-sum. On the 39-bus grid ΣΔP is 1.075 p.u.
6. Attack sizes are not credible: forged injections reach 13–91 p.u. at a single bus of the 39-bus grid, whose total load is 62.5 p.u. A range check would find them.
7. A 3.3 s episode sweeps a quarter of the daily load cycle.
8. When the power flow diverges, the loads are silently reset to nominal (`03_cosim_simulator.py:661`).

What this does to the published scores (`python scripts/audit_published_run.py --out experiments/audit_v1/audit.json`):

| Finding | Result | Field in `audit.json` |
|---|---|---|
| A rule with no learning, "any padded frame means attack", already detects most attacks | F1 79.5 (test), 72.7 (zero-day). It fires in 0 of 430 windows from attack-free test episodes | `padding_rule_*` |
| Test attacks were all seen in training | 0 attack-target combinations in test are new. The nearest training window reaches Det-F1 97.6, against 99.1 for the published model | `test_targets_unseen_in_train`, `one_nn_test_det_f1` |
| The zero-day outage is not unseen | Line 5 also occurs in the other splits | `zeroday_lines_also_in_train_val_test` |
| 118-bus BDD: shunts counted twice | Kirchhoff mismatch 0.402 p.u. and benign false-alarm rate 100%. After the fix: 1.1e-10 p.u. and 0% (40 trials) | `ieee118_shunt_bug` |
| Every RCA reference answer was in the training set | 44 of 44 | `rca_reference_answers_seen_in_training` |
| Copying the report of the nearest training window scores like the 7B model | PCS 94.7 vs 95.4 (Wilcoxon p = 0.85); strict PCS 68.2 vs 54.5 | `rca.retrieval_1nn_no_gnn_no_llm` |
| PCS does not see dangerous advice | Every mitigation replaced by "open every breaker and trip all generators": PCS 96.0. All bias signs flipped: 95.4. Strict PCS falls to 0.0 and 6.8 | `rca.ours_7b_*` |
| Testing by scenario instead of by window | Against text-only QLoRA: +29.9 PCS, p = 0.031 before and 0.125 after Holm correction over the seven comparisons, so not significant. Without InfoNCE: -0.3, p = 1.0. Linear projector: -0.2, p = 1.0 | `rca_scenario_clustered_tests`, `rca_scenario_clustered_holm` |

## 2. Method

**Idea.** A stealthy AC attack is not an arbitrary anomaly. It must equal `a = h(x+c) − h(x)`, and it must leave the injections the operator already knows (zero-injection and generator buses *Z*) unchanged. So instead of classifying buses, solve for *c*.

**Math.** With *F* the attackable buses and *J* the AC Jacobian at the received state under the live `Y_bus`:

$$a_F = S\,c_F,\qquad S = J_{FF} - J_{FZ}J_{ZZ}^{-1}J_{ZF},\qquad c_Z = -J_{ZZ}^{-1}J_{ZF}\,c_F$$

The network predicts, per bus, the injection expected without an attack $\hat s$, its uncertainty $\Sigma$, and prior log-odds $g$. With $\Gamma=\mathrm{diag}(s_0^2e^{g})$:

$$\hat c_F = \Gamma S^\top (S\Gamma S^\top+\Sigma)^{-1}(s_{rx}-\hat s)$$

$g$ is refined for three unrolled steps with the sparse-Bayesian evidence gradient $c_i^2/\gamma_i - (1-\Sigma^{post}_{ii}/\gamma_i)$. One Newton step on $c_Z$ removes the second-order error. The cut-set score of a bus adds two terms read off this solve: the odds that at least one forged bus has it in its live-topology footprint (a noisy-OR), and the size of the recovered bias and forged injection at the bus. Labels, magnitudes and the cleaned state therefore share one estimate.

**Loss.**

$$\mathcal L = \mathcal L_{graph} + 1.5\,\mathcal L_{cutset} + 1.5\,\mathcal L_{support} + 0.25\,\mathrm{NLL}(s\,|\,\hat s,\Sigma) + \mathrm{SL1}\!\left(\tfrac{\hat c-c}{s_0}\right) + \mathrm{SL1}\!\left(\operatorname{asinh}\tfrac{\hat a-a}{s_a}\right)$$

**Ablations that test it.** Same encoder and supervision without the solve; base-case instead of live topology; no zero-injection reduction; ridge instead of the sparse prior; physical telemetry only. Results in Section 4.

**Cost.** Four Cholesky factorizations of size 2|F| and two solves of size 2|Z| per window, cubic in the number of buses. This is the price of the method; see Section 5.

### Closest work found (abstracts only; Consensus, Crossref and arXiv, 2026-12-28 and 2026-12-29)

| Work | What the abstract describes | Difference from AMI |
|---|---|---|
| [Joint Detection and Localization of Stealth False Data Injection Attacks in Smart Grids Using Graph Neural Networks](https://consensus.app/papers/details/w:77fa9590-9d7a-4730-9f00-d9f4bf0f628a/?utm_source=claude_desktop) (Boyaci et al., 2021) | ARMA graph filters, alarm and bus labels | No state recovery. Used here as `ARMA-GNN` (re-implementation, not the authors' code) |
| [Generalized Graph Neural Network-Based Detection of False Data Injection Attacks in Smart Grids](https://consensus.app/papers/details/w:a702482b-26a1-4527-bc2e-9643406e77ce/?utm_source=claude_desktop) (Takiddin et al., 2023) | Graph autoencoder, tested on unseen attacks and unseen topologies | Detection only |
| [PING: Physics-Informed Graph Neural Networks to Generalize False Data Injection Attack Localization in Power Grids](https://consensus.app/papers/details/w:b3bf4cee-3115-482d-a1ea-1a7d4862a2f5/?utm_source=claude_desktop) (Zaman et al., 2025) | Localization with missing data and on different grids | Closest in aim. The abstract does not mention recovering the bias or the clean state |
| [Locational False Data Injection Attack Detection in Smart Grid Using Recursive Variational Graph Autoencoder](https://consensus.app/papers/details/w:e5ba39cb-025b-4636-82ec-192260c72816/?utm_source=claude_desktop) (Wang et al., 2025) | Bus-level detection, IEEE IoT-J | Labels only |
| [A graph attention network-based framework for dynamic topology change-aware FDIA detection in smart grids](https://consensus.app/papers/details/w:8e3fc62c-6b0e-4d5a-9146-3702354faa19/?utm_source=claude_desktop) (Liu et al., 2025) | Attention on a changing topology | Detection, no inversion |
| [A Transformer-Based Mixture-of-Experts Framework for False Data Injection Attack Detection and Localization](https://consensus.app/papers/details/w:d5805498-ac00-4c5f-a099-fbcd6903db45/?utm_source=claude_desktop) (Abdulin et al., 2026) | Graph transformer with Chebyshev and ARMA experts, joint detection and localization on 118 and 300 buses, localization F1 up to 84.97% | Labels only. Recent baseline that is not yet compared here; the score is on other attack data, so it cannot be set against Section 4 |
| [Hybrid Supervised Physics-Informed Neural Network for Robust Power System State Estimation](https://consensus.app/papers/details/w:8943adcf-462e-4df5-b9dc-36b5ee4cd44a/?utm_source=claude_desktop) (Xu et al., 2026) | Power-flow equations as decoder of a state estimator | Estimates the state, not which part was forged |
| [LBSCA: Learning Real-Time Power System State Estimation Under Hidden Adversarial Attacks](https://consensus.app/papers/details/w:8df3bb4b-8f50-4e4a-9575-2cc63c513f95/?utm_source=claude_desktop) (Basulaiman et al., 2025) | Learned state estimation under attack | Same |
| [Learning Without Adversarial Training: A Physics-Informed Neural Network for Secure Power System State Estimation under False Data Injection Attacks](https://consensus.app/papers/details/w:0c801bec-5806-4b6a-8a1c-670173bb7613/?utm_source=claude_desktop) (Falas et al., 2026) | Physics-informed state estimation without attack data | Same |
| [A Physics-Guided Dynamic Graph Attention Network for False Data Injection Attacks Detection and Localization in Smart Grids](https://doi.org/10.1109/TSG.2026.3706685) (Hu et al., 2026) | Physics enters attention weights and the loss | Labels only |
| [Localization of False Data Injection Attacks in Smart Grids With Renewable Energy Integration via Spatiotemporal Network](https://doi.org/10.1109/JIOT.2024.3436520) (Yu et al., 2024) | Gated temporal convolution and admittance-weighted graph convolution | Labels only. Used here as `TCN-GCN` (re-implementation) |
| [An Optimization-Based Approach to Recover the Detected Attacked Grid Variables After False Data Injection Attack](https://doi.org/10.1109/TSG.2021.3103556) (Jorjani et al., 2021) | Recovers the attacked variables after detection by optimization on the AC model | **Closest in recovery.** A separate step after detection, not a layer of the detector |
| [Optimization-Based Data Recovery After False Data Injection Attacks on State Estimators Using Measurements Inertia and Calibrated Predictions](https://doi.org/10.1109/TSG.2025.3649519) (Ommani et al., 2026) | Recovery from earlier measurements and calibrated predictions | Also a step after detection. It uses the information behind our hold control |
| [A Graph and Diffusion Theory-Based Approach for Localization and Recovery of False Data Injection Attacks in Power Systems](https://doi.org/10.1016/j.epsr.2024.111184) (He et al., 2025) | Localization and recovery with a graph model and diffusion | Clean measurements are generated, not solved for |
| [Defense of Massive False Data Injection Attack via Sparse Attack Points Considering Uncertain Topological Changes](https://doi.org/10.35833/MPCE.2020.000686) (Huang et al., 2022) | Sparse attack points and changing topology | Candidate matching |
| [Limits of Residual-Based Detection for Physically Consistent False Data Injection](https://arxiv.org/abs/2602.10162) (Xiao and Weng, 2026) | Limits of residual tests for perturbations on the measurement manifold | Overlaps with Proposition 1 of the manuscript, which is stated for power of any snapshot test |

None of the abstracts describes solving for the attacker's state bias on the zero-injection-reduced AC Jacobian with a learned sparse prior inside the detector. Recovery on the AC model after detection, sparse separation of attack and state under the linear model, and sparse Bayesian learning are all established. Full texts were not opened, IEEE Xplore and Scopus were not searched directly, and this is **not** evidence that no such paper exists. That search is still needed.

## 3. Code changes

| File | Change |
|---|---|
| `03_cosim_simulator.py` | `benchmark="v2"`: per-episode targets from disjoint pools, protected injections, bounded attack size, no label-dependent traffic, real DNP3 transport, shunt fix, secure N-1 lines, hard error when the power flow diverges. `wls_lnr` adds angles and normalized-residual localization to the BDD. `benchmark="v1"` still reproduces the published data bit for bit |
| `04_dataset_builder.py` | v2 windows, labels at the end of the window, scaler fitted on clean training windows |
| `05_models_and_losses.py` | `EdgeGATv2` over neighbour lists replaces the dense O(N²) attention. Same parameters and outputs, so published checkpoints load. ARMA baseline added |
| `05b_attack_manifold_inversion.py` | New: the method of Section 2 |
| `06_train_gnn_baselines.py` | Sample standard deviation |
| `07_train_slm_qlora.py` | Power sampled during generation |
| `08_pcs_audit_and_profiling.py` | `audit_rca_strict`: class, sign, target, action and OPF, all or nothing. The published PCS is still reported |
| `scripts/`, `tests/` | Command-line tools and tests. Each test has a control that must fail |

The language-model stage was run separately on a GPU: [`experiments/rca_v2/`](../experiments/rca_v2/README.md).

## 4. Results

Five dataset seeds per grid. A seed redraws attack targets, held-out targets, outages, load paths and noise, and also the initialization. All tables, including every ablation, are generated: [`summary.md`](../experiments/v2/summary.md) (all seeds), [`summary_later_seeds.md`](../experiments/v2/summary_later_seeds.md) (without the development dataset), [`stress/summary.md`](../experiments/v2/stress/summary.md) (stress tests, recovery controls, alarms per episode), [`dataset_facts.json`](../experiments/v2/dataset_facts.json) and [`tuning.json`](../experiments/v2/tuning.json).

**Protocol**

- *Budget.* 25 epochs on the 39-bus grid, 10 on the 118-bus grid, on CPU, same optimizer and class weighting for all networks.
- *Tuning.* Learning rate and width of every baseline were chosen among four settings by AUC-PR + Loc-F1 on the validation split of the first 39-bus dataset. AMI was not tuned this way. On the 118-bus validation split, 25 instead of 10 epochs changed that score by -1.0 points for PH-STGNN and +2.4 points for ARMA-GNN (one dataset, default settings).
- *Development.* AMI was developed on dataset seed 42 of the 39-bus grid, whose test and unseen scores were visible. All other datasets were evaluated after the design was fixed.
- *Statistics.* The difference in Loc-F1 is the mean of the per-seed differences. Its interval resamples episodes within each seed and treats trained models as fixed. Detection is tested with paired sign-flip tests over episodes and Holm correction.
- *Earlier version of this file.* It reported three seeds, untuned baselines and a bootstrap over the pooled episodes. The models of that run are still in `experiments/v2/`, because the report study uses its PH-STGNN detectors. The tuned baselines are in `experiments/v2/baselines/`.

**What holds**

- *Localization, larger grid and unseen targets.* Loc-F1 of AMI minus the best tuned baseline: 9.0 points on the 118-bus test split and 5.5 for unseen targets, 2.3 for unseen targets on 39 buses. All three intervals exclude zero. The intervals treat the five datasets as given, so here is the difference per dataset as well: 2.1 to 16.8, 1.0 to 8.3 and -7.2 to 6.4 points. It is positive on five, five and four of five datasets.
- *The inversion is the cause.* `AMI w/o inversion` keeps encoder, supervision, AC map and readout and removes only the solve. It loses 3.2 and 3.4 points on 39 buses and 8.6 and 6.8 on 118.
- *Detection on 118 buses* is better than that of every baseline (Holm p ≤ 0.002).
- *Correction.* The error of the injections on forged buses falls from 0.353 to 0.138 p.u. (39 buses) and from 0.076 to 0.033 p.u. (118 buses) on the test split.
- *Attacks during benign events and an attacker who queries the detector* ([table](../experiments/v2/adaptive/summary.md)). Except for earlier line outages, training episodes hold an attack or a benign event, never both. During a generator outage, PH-STGNN catches 13.1% of the attacks of 25% size on 39 buses and 70.8% on 118, AMI 97.7% and 83.4%. If the attacker takes the least visible of 100 random attacks of 25% size, AMI still catches 90.0% on 39 buses and the other networks at most 20.8%. **On 118 buses this attacker evades every detector**, AMI included (0.8%, others at most 4.0%, which is about the false-alarm level). With the best of 10 attacks, AMI catches 27.2% there and the others at most 9.2%. At 50% size and 100 draws it is 74.4% against at most 32.4%. The solve makes evasion harder but does not prevent it. **This test was added after the main results were known.** It uses one benign window per episode (50 per dataset), no interception delay, and counts an attack as caught if any of the three windows into which it slides raises an alarm. For quiet windows, the injected attacks were compared with simulated ones of the same size on two datasets, and the recall was similar.
- *Lost gateways.* With one gateway missing, AMI keeps 72.1% Loc-F1 on 39 buses and 63.7% on 118, PH-STGNN 66.4% and 56.0%. With one or two missing, its false-alarm rate stays at or below 7.6% on every dataset, while that of PH-STGNN reaches 91.0% on one.

**What does not hold**

- *Known targets on 39 buses.* The tuned PH-STGNN (734 k parameters) localizes as well as AMI (193 k): the difference is 0.8 points and its interval includes zero. Three-seed results with untuned baselines, reported earlier in this file, showed a larger gain.
- *Correction against a trivial control.* Keeping the values of the last clean window for the flagged buses has an error of 0.028 p.u. on 39 buses, far below that of AMI. It needs a trusted window from before the attack. By our estimate it loses its advantage once the injections have moved by about 6% (39 buses) or 4% (118 buses).
- *Different load behavior.* If the random load shift per episode has a spread of 12% instead of 8%, the 39-bus false-alarm rate of AMI rises to 21.9%, with 16% to 62.2%. PH-STGNN fails in the same way (19.9% and 50.3%). The detector has to be recalibrated when loads change.
- *Noise.* At 25 dB instead of 35 dB, the 39-bus false-alarm rate of AMI is 11.7%, and the solve no longer helps: Loc-F1 with it 67.3% and 42.1% (39 and 118 buses), without it 68.3% and 45.1%.
- *Very small attacks* (5% of the apparent power) are mostly missed: recall 20.1% on 39 buses, below PH-STGNN with 28.5%.
- *Live topology* gives no gain in Loc-F1 on either grid under nominal conditions. *Traffic features* add only 1.4 and 1.3 points on 118 buses and nothing on 39. See the ablation rows below.
- *The zero-injection reduction* has no consistent effect: it gains 3.1 points for unseen targets on 39 buses and costs 2.7 on 118. It makes the linear system smaller.
- *The sparse prior* does not help for unseen 39-bus targets. On 118 buses it is essential: a ridge penalty instead costs 18.4 and 16.6 points, more than removing the solve.
- *The learned uncertainty is not calibrated.* RMS of the forecast error divided by its predicted standard deviation, 39-bus test split: 0.62 on benign windows (too wide), 1.17 on windows that are forged from the first frame (too narrow). Source: [`calibration.json`](../experiments/v2/calibration.json).
- *A variant with the first frames of the window as a second observation* did not help on the validation split of the development dataset (Loc-F1 82.8% with it, 85.0% without) and was dropped.

**Not tested:** an attacker who optimizes the bias with gradients, recorded or hardware-in-the-loop data, more than one training run per dataset, and grids larger than 118 buses.

### ieee39, unseen operating points (5 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI w/o zero-injection reduction | 92.9 ± 1.8 | 97.5 ± 0.7 | 1.8 ± 0.8 | 78.3 ± 2.1 | 0.243 ± 0.046 | 0.149 ± 0.005 | 2.2e-02 | -0.4 [-1.4, +0.7] | 1.000 |
| AMI | 93.3 ± 2.7 | 98.4 ± 0.9 | 2.7 ± 2.3 | 77.9 ± 1.7 | 0.207 ± 0.045 | 0.137 ± 0.011 | 1.7e-05 | – | – |
| AMI phy-only | 92.4 ± 2.4 | 97.7 ± 0.9 | 4.4 ± 3.2 | 77.7 ± 2.3 | 0.207 ± 0.048 | 0.135 ± 0.008 | 1.7e-05 | +0.2 [-0.9, +1.4] | 1.000 |
| AMI static topology | 93.9 ± 2.4 | 98.3 ± 0.9 | 1.4 ± 0.4 | 77.6 ± 2.5 | 0.206 ± 0.040 | 0.138 ± 0.006 | 1.7e-05 | +0.3 [-0.4, +1.0] | 1.000 |
| PH-STGNN | 91.2 ± 1.0 | 97.2 ± 0.8 | 3.3 ± 1.6 | 77.2 ± 2.9 | – | – | – | +0.8 [-0.4, +2.0] | 0.048 |
| AMI w/o inversion | 90.0 ± 3.5 | 96.4 ± 1.2 | 2.0 ± 0.9 | 74.7 ± 1.7 | 0.354 ± 0.031 | 0.373 ± 0.046 | 8.8e-04 | +3.2 [+2.1, +4.3] | <0.001 |
| ChebNet | 87.9 ± 2.1 | 95.2 ± 1.7 | 3.2 ± 2.6 | 71.6 ± 1.7 | – | – | – | +6.4 [+4.9, +7.8] | <0.001 |
| ARMA-GNN | 86.5 ± 2.0 | 94.2 ± 1.7 | 2.6 ± 0.8 | 71.5 ± 2.3 | – | – | – | +6.4 [+4.9, +8.0] | <0.001 |
| AMI w/o physics layer | 88.9 ± 2.3 | 95.7 ± 1.5 | 2.8 ± 2.0 | 70.9 ± 2.7 | 0.354 ± 0.031 | 0.373 ± 0.046 | 5.7e-04 | +7.1 [+5.9, +8.3] | <0.001 |
| AMI w/o sparse prior | 90.1 ± 1.7 | 96.7 ± 0.7 | 3.1 ± 1.1 | 69.0 ± 2.6 | 0.215 ± 0.050 | 0.141 ± 0.007 | 1.7e-05 | +8.9 [+6.9, +11.0] | <0.001 |
| TCN-GCN | 87.1 ± 4.5 | 94.1 ± 2.9 | 3.6 ± 1.0 | 66.7 ± 3.6 | – | – | – | +11.2 [+9.7, +12.9] | <0.001 |
| Transformer | 90.9 ± 1.3 | 96.8 ± 0.6 | 2.3 ± 0.9 | 56.8 ± 4.4 | – | – | – | +21.1 [+18.9, +23.4] | 0.031 |
| CNN-BiLSTM | 69.9 ± 6.8 | 79.0 ± 7.0 | 15.3 ± 2.6 | 50.2 ± 7.7 | – | – | – | +27.7 [+24.7, +31.1] | <0.001 |
| 1-NN | 45.9 ± 1.8 | 42.5 ± 2.8 | 15.7 ± 4.1 | 30.4 ± 3.5 | – | – | – | +47.5 [+43.9, +51.2] | <0.001 |
| Change rule | 59.8 ± 2.3 | 55.0 ± 1.4 | 16.4 ± 8.4 | 25.9 ± 1.0 | – | – | – | +52.0 [+48.8, +55.0] | <0.001 |
| Delay rule | 56.2 ± 2.3 | 60.7 ± 4.1 | 39.7 ± 12.0 | 22.2 ± 1.9 | – | – | – | +55.7 [+53.3, +58.2] | <0.001 |
| WLS-LNR | 22.8 ± 1.5 | 42.9 ± 2.0 | 6.8 ± 0.8 | 12.0 ± 2.9 | – | – | – | +66.0 [+62.8, +69.4] | <0.001 |

### ieee39, unseen target buses and N-1 lines (5 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI phy-only | 93.9 ± 1.1 | 98.0 ± 0.6 | 2.8 ± 0.6 | 68.5 ± 4.5 | 0.325 ± 0.159 | 0.143 ± 0.020 | 1.8e-05 | -1.0 [-1.9, -0.0] | 0.202 |
| AMI static topology | 94.3 ± 2.0 | 98.4 ± 0.6 | 1.5 ± 1.2 | 67.7 ± 6.3 | 0.337 ± 0.162 | 0.147 ± 0.016 | 1.8e-05 | -0.1 [-0.9, +0.6] | 0.388 |
| AMI | 94.6 ± 1.2 | 98.5 ± 0.6 | 1.8 ± 1.3 | 67.6 ± 4.6 | 0.330 ± 0.146 | 0.146 ± 0.015 | 1.8e-05 | – | – |
| AMI w/o sparse prior | 92.5 ± 3.0 | 97.5 ± 1.1 | 1.9 ± 1.6 | 67.0 ± 7.0 | 0.315 ± 0.205 | 0.139 ± 0.020 | 1.7e-05 | +0.6 [-1.0, +2.2] | 0.001 |
| ARMA-GNN | 89.1 ± 3.0 | 94.9 ± 1.4 | 2.1 ± 1.1 | 65.2 ± 6.2 | – | – | – | +2.3 [+0.8, +3.9] | <0.001 |
| AMI w/o zero-injection reduction | 92.8 ± 1.8 | 97.7 ± 0.9 | 1.8 ± 1.3 | 64.4 ± 3.1 | 0.398 ± 0.195 | 0.158 ± 0.021 | 2.7e-02 | +3.1 [+1.9, +4.4] | 0.004 |
| AMI w/o inversion | 91.3 ± 3.2 | 96.9 ± 1.4 | 2.4 ± 1.9 | 64.2 ± 5.1 | 0.450 ± 0.197 | 0.314 ± 0.036 | 8.6e-04 | +3.4 [+2.2, +4.7] | <0.001 |
| AMI w/o physics layer | 90.1 ± 3.5 | 96.5 ± 1.6 | 3.4 ± 1.2 | 63.8 ± 4.8 | 0.450 ± 0.197 | 0.314 ± 0.036 | 6.3e-04 | +3.8 [+2.3, +5.2] | <0.001 |
| ChebNet | 88.5 ± 3.5 | 94.5 ± 2.0 | 2.4 ± 2.6 | 63.8 ± 5.5 | – | – | – | +3.8 [+2.3, +5.3] | <0.001 |
| PH-STGNN | 93.0 ± 1.5 | 97.8 ± 1.2 | 2.2 ± 0.8 | 63.4 ± 3.1 | – | – | – | +4.2 [+2.9, +5.5] | 0.017 |
| TCN-GCN | 90.0 ± 2.4 | 95.4 ± 1.0 | 2.1 ± 1.3 | 50.7 ± 3.0 | – | – | – | +16.8 [+15.3, +18.4] | <0.001 |
| Transformer | 91.0 ± 2.4 | 96.6 ± 1.7 | 2.1 ± 1.1 | 40.0 ± 6.8 | – | – | – | +27.6 [+25.8, +29.5] | <0.001 |
| Change rule | 62.8 ± 2.2 | 57.6 ± 1.5 | 15.6 ± 7.6 | 30.2 ± 2.6 | – | – | – | +37.3 [+34.1, +40.4] | <0.001 |
| CNN-BiLSTM | 64.6 ± 6.6 | 75.3 ± 6.5 | 12.2 ± 2.2 | 26.6 ± 6.6 | – | – | – | +41.0 [+38.3, +43.9] | <0.001 |
| Delay rule | 59.0 ± 1.1 | 63.6 ± 2.3 | 39.0 ± 10.6 | 25.5 ± 1.8 | – | – | – | +42.1 [+39.5, +44.9] | <0.001 |
| 1-NN | 40.1 ± 8.9 | 40.3 ± 3.9 | 15.5 ± 2.4 | 15.1 ± 4.2 | – | – | – | +52.5 [+49.7, +55.4] | <0.001 |
| WLS-LNR | 23.5 ± 3.7 | 43.6 ± 4.6 | 6.3 ± 1.1 | 13.4 ± 2.2 | – | – | – | +54.1 [+51.1, +57.9] | <0.001 |

### ieee118, unseen operating points (5 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI w/o zero-injection reduction | 85.9 ± 2.5 | 93.6 ± 1.3 | 3.7 ± 2.2 | 69.2 ± 2.0 | 0.205 ± 0.144 | 0.033 ± 0.005 | 6.8e-03 | -1.5 [-3.2, +0.2] | 1.000 |
| AMI static topology | 85.6 ± 2.7 | 93.7 ± 1.5 | 6.4 ± 2.4 | 68.2 ± 3.1 | 0.196 ± 0.137 | 0.033 ± 0.006 | 7.0e-06 | -0.5 [-1.0, +0.1] | 1.000 |
| AMI | 85.6 ± 2.8 | 93.5 ± 1.8 | 4.8 ± 2.6 | 67.7 ± 3.2 | 0.198 ± 0.140 | 0.033 ± 0.006 | 7.1e-06 | – | – |
| AMI phy-only | 83.6 ± 3.4 | 91.6 ± 1.6 | 6.7 ± 3.4 | 66.3 ± 3.7 | 0.203 ± 0.134 | 0.034 ± 0.007 | 7.1e-06 | +1.4 [+0.5, +2.4] | 0.012 |
| AMI w/o physics layer | 81.7 ± 4.1 | 90.8 ± 2.2 | 5.7 ± 2.5 | 60.8 ± 3.8 | 0.245 ± 0.045 | 0.060 ± 0.011 | 2.8e-03 | +6.9 [+4.6, +9.3] | <0.001 |
| AMI w/o inversion | 83.1 ± 3.6 | 91.8 ± 2.0 | 4.9 ± 1.4 | 59.1 ± 3.6 | 0.251 ± 0.035 | 0.063 ± 0.013 | 2.6e-03 | +8.6 [+6.5, +10.9] | 0.016 |
| PH-STGNN | 79.2 ± 5.2 | 89.7 ± 3.9 | 10.2 ± 8.6 | 58.8 ± 4.9 | – | – | – | +9.0 [+6.5, +11.4] | <0.001 |
| ARMA-GNN | 78.7 ± 4.0 | 88.6 ± 2.8 | 5.5 ± 4.3 | 58.5 ± 6.0 | – | – | – | +9.2 [+6.8, +11.7] | <0.001 |
| ChebNet | 77.8 ± 4.7 | 88.4 ± 3.1 | 7.2 ± 5.6 | 54.1 ± 6.0 | – | – | – | +13.6 [+11.0, +16.3] | <0.001 |
| AMI w/o sparse prior | 75.1 ± 6.6 | 87.0 ± 3.3 | 9.1 ± 8.1 | 49.3 ± 7.2 | 0.186 ± 0.044 | 0.036 ± 0.006 | 7.1e-06 | +18.4 [+15.5, +21.4] | <0.001 |
| Transformer | 81.4 ± 3.3 | 90.9 ± 2.1 | 6.1 ± 4.5 | 37.4 ± 3.8 | – | – | – | +30.4 [+27.4, +33.1] | 0.001 |
| TCN-GCN | 77.4 ± 4.7 | 87.9 ± 2.8 | 7.4 ± 4.4 | 36.5 ± 3.7 | – | – | – | +31.2 [+28.4, +33.9] | <0.001 |
| Change rule | 56.7 ± 2.4 | 61.9 ± 1.9 | 25.5 ± 17.1 | 29.0 ± 1.2 | – | – | – | +38.7 [+35.5, +41.8] | <0.001 |
| 1-NN | 37.8 ± 3.4 | 38.7 ± 1.3 | 16.2 ± 4.3 | 11.0 ± 4.2 | – | – | – | +56.7 [+52.6, +60.9] | <0.001 |
| CNN-BiLSTM | 53.9 ± 4.2 | 52.2 ± 4.2 | 50.7 ± 20.9 | 8.7 ± 1.1 | – | – | – | +59.0 [+55.5, +62.5] | <0.001 |
| WLS-LNR | 19.1 ± 4.4 | 37.0 ± 4.1 | 10.4 ± 1.9 | 7.8 ± 1.7 | – | – | – | +60.0 [+56.6, +63.5] | <0.001 |
| Delay rule | 60.0 ± 0.3 | 48.2 ± 0.3 | 48.6 ± 4.5 | 5.6 ± 0.2 | – | – | – | +62.1 [+58.8, +65.3] | <0.001 |

### ieee118, unseen target buses and N-1 lines (5 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI w/o zero-injection reduction | 89.5 ± 2.5 | 95.6 ± 1.2 | 3.1 ± 2.7 | 68.5 ± 5.2 | 0.143 ± 0.011 | 0.033 ± 0.004 | 7.3e-03 | -2.7 [-4.6, -0.7] | 0.919 |
| AMI static topology | 89.6 ± 1.5 | 96.4 ± 0.8 | 5.1 ± 1.0 | 66.5 ± 6.9 | 0.137 ± 0.008 | 0.033 ± 0.004 | 6.9e-06 | -0.7 [-1.3, -0.1] | 0.979 |
| AMI | 89.7 ± 2.4 | 96.2 ± 1.1 | 3.2 ± 1.9 | 65.8 ± 6.4 | 0.138 ± 0.009 | 0.032 ± 0.004 | 7.1e-06 | – | – |
| AMI phy-only | 87.5 ± 3.2 | 95.1 ± 1.2 | 6.2 ± 4.8 | 64.5 ± 6.4 | 0.142 ± 0.010 | 0.033 ± 0.004 | 7.1e-06 | +1.3 [+0.5, +2.2] | 0.002 |
| AMI w/o physics layer | 85.3 ± 2.3 | 92.6 ± 1.5 | 5.9 ± 4.6 | 61.3 ± 4.2 | 0.233 ± 0.031 | 0.056 ± 0.002 | 2.9e-03 | +4.5 [+2.1, +7.0] | <0.001 |
| PH-STGNN | 82.8 ± 3.9 | 93.0 ± 0.7 | 10.9 ± 9.6 | 60.3 ± 4.5 | – | – | – | +5.5 [+3.1, +8.1] | <0.001 |
| ARMA-GNN | 83.1 ± 1.3 | 90.9 ± 1.4 | 5.2 ± 3.3 | 60.0 ± 4.4 | – | – | – | +5.8 [+3.5, +8.2] | <0.001 |
| AMI w/o inversion | 86.0 ± 2.4 | 93.4 ± 0.9 | 5.0 ± 2.7 | 59.0 ± 2.1 | 0.239 ± 0.034 | 0.061 ± 0.013 | 2.6e-03 | +6.8 [+4.8, +8.9] | <0.001 |
| ChebNet | 82.3 ± 2.1 | 90.6 ± 1.6 | 6.1 ± 3.1 | 55.6 ± 3.5 | – | – | – | +10.2 [+7.4, +13.1] | <0.001 |
| AMI w/o sparse prior | 78.0 ± 2.5 | 89.8 ± 1.2 | 7.8 ± 6.2 | 49.2 ± 3.5 | 0.167 ± 0.006 | 0.036 ± 0.005 | 7.2e-06 | +16.6 [+13.4, +19.9] | <0.001 |
| TCN-GCN | 80.8 ± 1.5 | 90.1 ± 1.1 | 8.3 ± 4.4 | 37.2 ± 4.6 | – | – | – | +28.6 [+25.6, +31.5] | <0.001 |
| Transformer | 81.7 ± 3.0 | 90.9 ± 1.9 | 7.4 ± 3.6 | 32.8 ± 3.1 | – | – | – | +33.0 [+30.2, +35.8] | <0.001 |
| Change rule | 57.8 ± 2.9 | 62.5 ± 1.9 | 24.6 ± 14.0 | 28.9 ± 3.2 | – | – | – | +36.9 [+33.8, +39.9] | <0.001 |
| WLS-LNR | 22.5 ± 3.1 | 40.7 ± 2.1 | 9.6 ± 0.9 | 9.2 ± 2.1 | – | – | – | +56.6 [+53.1, +60.5] | <0.001 |
| Delay rule | 59.7 ± 1.2 | 46.5 ± 1.5 | 48.9 ± 4.5 | 5.8 ± 0.9 | – | – | – | +60.0 [+56.9, +63.1] | <0.001 |
| CNN-BiLSTM | 51.0 ± 2.1 | 49.8 ± 4.5 | 54.0 ± 19.1 | 4.6 ± 1.3 | – | – | – | +61.3 [+58.0, +64.6] | <0.001 |
| 1-NN | 32.6 ± 4.6 | 36.7 ± 1.5 | 16.6 ± 3.7 | 4.4 ± 2.7 | – | – | – | +61.4 [+58.0, +64.8] | <0.001 |


## 5. Cost

One thread of a server CPU, one window at a time (`scripts/profile_edge.py`). This is not an embedded device. No power sensor was readable, so energy is not reported. PH-STGNN and ARMA-GNN are the tuned versions with 128 hidden units.

PROFILE


## 6. Next steps

- Profile on an embedded device with `scripts/profile_edge.py`.
- Replace the simulated loads by recorded load data, and study how the detector can be recalibrated when loads change.
- Test an attacker who optimizes the bias with gradients against the detector.
- Add training episodes in which attacks and benign events coincide, for all models.
- Calibrate the predicted uncertainty.
