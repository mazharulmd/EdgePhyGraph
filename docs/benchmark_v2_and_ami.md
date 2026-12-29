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

### Closest work found (abstracts only, Consensus search, 2026-12-28)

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

Four searches were made. None of the abstracts returned describes solving for the attacker's state bias on the zero-injection-reduced AC Jacobian with a learned sparse prior. Full texts were not opened, IEEE Xplore was not searched directly, and this is **not** evidence that no such paper exists. An Xplore/Scopus search is still needed.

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

Mean over three dataset seeds; each seed redraws attack targets, outages, load paths and noise. Files: `experiments/v2/summary.json` and one JSON per run. The 39-bus models were trained for 25 epochs and the 118-bus models for 10, on CPU, all with hidden size 64 and the same optimizer and budget. Baselines were not tuned separately, so better-tuned versions may close part of the gap.

**What holds**

- *Localization.* AMI has a higher Loc-F1 than every baseline on both grids and both splits. Over PH-STGNN the gain is +2.8 and +4.2 points on 39 buses and +9.1 and +7.6 on 118 buses, and all four confidence intervals exclude zero.
- *The inversion is the cause.* `AMI w/o inversion` keeps the encoder, the supervision, the AC map and the readout and removes only the solve. It loses 3.6 and 2.7 points on 39 buses and 10.4 and 7.8 on 118.
- *State recovery.* The error of the injections on forged buses falls from 0.386 to 0.139 p.u. (39 buses) and from 0.080 to 0.035 p.u. (118 buses) on the test split. The same network without the solve recovers almost nothing on 39 buses.
- *Detection.* Clearly better than all baselines on 118 buses.

**What does not hold**

- *Detection on 39 buses* is not significantly better than PH-STGNN on the test split (p = 0.93), and only marginally on the zero-day split (p = 0.040).
- *Live topology does not help* on 39 buses. With the base-case graph AMI scores 0.8 points lower on the test split (interval includes zero) and 1.3 points *higher* on the zero-day split (interval excludes zero).
- *Traffic features do not improve localization.* Without them AMI is 0.7 points lower on the test split (interval includes zero) and 2.2 points *higher* on zero-day (interval excludes zero). They may lower false alarms (2.1% against 5.8% on the test split, 1.0% against 2.7% on zero-day), but the difference in detection is not significant. So v2 gives no evidence that fusing traffic features helps localization.
- *The sparse prior helps on known targets only* (+9.2 points on the test split, 0.0 on zero-day). On zero-day the angles are recovered better without it (0.184° against 0.235°).
- *Angles on the 118-bus test split* improve little on average (0.259° to 0.239°). For seed 43 the error grows from 0.28° to 0.45°. In a one-off inspection, three windows of a single `partial_knowledge` episode caused 75% of that squared error. There the attacker misses a gateway, so the telemetry is not a consistent forgery and the inversion overcorrects. The median error in that run still falls, from 0.138° to 0.059°.
- Cut-set localization is far from solved: Loc-F1 is about 68 to 78.

Differences between models are paired and pool the episodes of all seeds, so they can differ by a few tenths from subtracting the seed means in the tables. The confidence intervals resample episodes and treat the trained models as fixed; they are not corrected for multiple comparisons. With three seeds, the spread over seeds is itself uncertain.

### ieee39, unseen operating points (3 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI | 93.7 ± 1.9 | 98.4 ± 0.8 | 2.1 ± 1.3 | 77.7 ± 2.2 | 0.227 ± 0.047 | 0.139 ± 0.014 | 1.7e-05 | – | – |
| AMI w/o zero-injection reduction | 93.2 ± 0.3 | 97.6 ± 0.1 | 1.4 ± 0.5 | 77.6 ± 2.5 | 0.270 ± 0.036 | 0.152 ± 0.002 | 2.5e-02 | +0.1 [-1.3, +1.6] | 0.931 |
| AMI phy-only | 91.9 ± 2.7 | 97.7 ± 0.2 | 5.8 ± 3.5 | 76.9 ± 2.8 | 0.229 ± 0.051 | 0.134 ± 0.008 | 1.7e-05 | +0.7 [-0.9, +2.4] | 0.931 |
| AMI static topology | 94.2 ± 1.9 | 98.4 ± 0.7 | 1.6 ± 0.3 | 76.9 ± 3.2 | 0.225 ± 0.040 | 0.139 ± 0.008 | 1.7e-05 | +0.8 [-0.2, +1.7] | 0.931 |
| PH-STGNN | 92.7 ± 1.9 | 97.7 ± 0.4 | 1.9 ± 0.1 | 75.0 ± 4.0 | – | – | – | +2.8 [+1.1, +4.5] | 0.931 |
| AMI w/o inversion | 89.7 ± 3.5 | 96.3 ± 1.0 | 1.6 ± 0.4 | 74.1 ± 1.5 | 0.365 ± 0.019 | 0.384 ± 0.059 | 8.9e-04 | +3.6 [+2.2, +5.1] | <0.001 |
| AMI w/o physics layer | 88.4 ± 2.2 | 96.0 ± 0.7 | 3.6 ± 2.3 | 69.7 ± 2.9 | 0.365 ± 0.019 | 0.384 ± 0.059 | 7.0e-04 | +8.1 [+6.4, +9.9] | <0.001 |
| AMI w/o sparse prior | 90.8 ± 0.5 | 96.8 ± 0.2 | 2.8 ± 0.1 | 68.7 ± 3.5 | 0.248 ± 0.028 | 0.144 ± 0.006 | 1.7e-05 | +9.2 [+6.4, +12.0] | 0.007 |
| ChebNet | 86.8 ± 3.4 | 93.2 ± 2.5 | 3.3 ± 1.5 | 67.4 ± 2.6 | – | – | – | +10.4 [+8.3, +12.5] | <0.001 |
| ARMA-GNN | 85.3 ± 2.4 | 93.3 ± 1.9 | 3.6 ± 3.6 | 65.9 ± 2.1 | – | – | – | +12.0 [+10.1, +14.1] | <0.001 |
| CNN-BiLSTM | 67.1 ± 7.8 | 76.7 ± 5.6 | 19.3 ± 5.4 | 47.3 ± 7.5 | – | – | – | +30.5 [+26.3, +34.8] | <0.001 |
| 1-NN | 45.1 ± 2.1 | 41.3 ± 2.8 | 17.4 ± 4.1 | 32.9 ± 1.3 | – | – | – | +44.9 [+40.2, +49.9] | <0.001 |
| WLS-LNR | 22.3 ± 1.5 | 41.8 ± 1.9 | 7.4 ± 0.4 | 10.9 ± 3.3 | – | – | – | +66.7 [+62.6, +71.2] | <0.001 |

### ieee39, unseen target buses and N-1 lines (3 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI phy-only | 93.8 ± 1.4 | 97.8 ± 0.8 | 2.7 ± 0.2 | 71.1 ± 2.7 | 0.223 ± 0.042 | 0.135 ± 0.015 | 1.7e-05 | -2.2 [-3.6, -0.7] | 0.091 |
| AMI static topology | 95.1 ± 0.7 | 98.5 ± 0.7 | 1.0 ± 0.6 | 70.0 ± 6.6 | 0.234 ± 0.018 | 0.140 ± 0.010 | 1.8e-05 | -1.3 [-2.5, -0.1] | 0.915 |
| AMI | 95.1 ± 1.1 | 98.6 ± 0.6 | 1.0 ± 0.4 | 68.9 ± 4.7 | 0.235 ± 0.033 | 0.140 ± 0.011 | 1.8e-05 | – | – |
| AMI w/o sparse prior | 92.5 ± 2.9 | 97.4 ± 0.9 | 1.5 ± 1.8 | 68.8 ± 7.2 | 0.184 ± 0.028 | 0.129 ± 0.008 | 1.8e-05 | -0.0 [-2.5, +2.5] | <0.001 |
| AMI w/o inversion | 92.2 ± 2.8 | 97.4 ± 1.1 | 1.1 ± 0.7 | 66.2 ± 3.1 | 0.339 ± 0.076 | 0.306 ± 0.018 | 9.1e-04 | +2.7 [+1.0, +4.5] | <0.001 |
| AMI w/o physics layer | 90.0 ± 4.3 | 96.4 ± 1.8 | 3.2 ± 1.0 | 65.9 ± 2.7 | 0.339 ± 0.077 | 0.306 ± 0.018 | 8.3e-04 | +3.0 [+1.0, +5.0] | <0.001 |
| ChebNet | 87.8 ± 0.7 | 94.1 ± 1.0 | 2.2 ± 1.4 | 65.6 ± 2.3 | – | – | – | +3.3 [+1.3, +5.5] | <0.001 |
| ARMA-GNN | 88.5 ± 3.4 | 94.9 ± 1.2 | 3.1 ± 3.3 | 65.4 ± 3.5 | – | – | – | +3.4 [+1.2, +5.6] | <0.001 |
| AMI w/o zero-injection reduction | 93.1 ± 1.3 | 97.9 ± 0.5 | 1.2 ± 0.8 | 65.0 ± 2.8 | 0.284 ± 0.078 | 0.150 ± 0.008 | 3.0e-02 | +3.9 [+2.2, +5.7] | 0.004 |
| PH-STGNN | 93.3 ± 0.5 | 98.0 ± 0.8 | 1.9 ± 0.7 | 64.7 ± 1.6 | – | – | – | +4.2 [+2.3, +6.2] | 0.040 |
| CNN-BiLSTM | 64.4 ± 4.9 | 76.2 ± 4.5 | 15.8 ± 4.7 | 28.3 ± 5.1 | – | – | – | +40.8 [+37.4, +44.5] | <0.001 |
| 1-NN | 44.1 ± 9.9 | 42.4 ± 3.6 | 14.9 ± 2.2 | 17.7 ± 3.1 | – | – | – | +51.2 [+47.5, +55.0] | <0.001 |
| WLS-LNR | 23.3 ± 3.6 | 44.0 ± 4.9 | 6.4 ± 0.5 | 13.3 ± 1.6 | – | – | – | +55.6 [+50.8, +60.3] | <0.001 |

### ieee118, unseen operating points (3 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI | 85.8 ± 2.0 | 93.4 ± 1.4 | 5.2 ± 1.3 | 67.8 ± 4.4 | 0.239 ± 0.181 | 0.035 ± 0.008 | 7.2e-06 | – | – |
| PH-STGNN | 78.2 ± 0.2 | 89.5 ± 0.4 | 10.7 ± 3.5 | 58.5 ± 3.8 | – | – | – | +9.1 [+5.5, +12.6] | <0.001 |
| AMI w/o inversion | 81.5 ± 1.4 | 90.8 ± 0.8 | 5.4 ± 1.7 | 57.2 ± 2.0 | 0.243 ± 0.009 | 0.071 ± 0.007 | 2.1e-03 | +10.4 [+7.0, +14.0] | <0.001 |
| ARMA-GNN | 78.3 ± 2.6 | 87.1 ± 1.2 | 6.0 ± 1.3 | 56.2 ± 4.4 | – | – | – | +11.3 [+7.6, +14.9] | <0.001 |
| 1-NN | 38.6 ± 3.8 | 39.3 ± 1.5 | 14.2 ± 2.5 | 10.1 ± 3.2 | – | – | – | +57.7 [+51.6, +63.4] | <0.001 |
| WLS-LNR | 19.9 ± 5.8 | 37.5 ± 5.0 | 10.0 ± 2.6 | 7.4 ± 1.7 | – | – | – | +60.3 [+55.5, +65.0] | <0.001 |

### ieee118, unseen target buses and N-1 lines (3 dataset seeds, mean ± sample std)

| Model | Det-F1 ↑ | AUC-PR ↑ | FAR ↓ | Loc-F1 ↑ | θ RMSE deg ↓ | PQ RMSE p.u. ↓ | Phys. residual p.u. ↓ | AMI − model, Loc-F1 [95% CI] | p (det., Holm) |
|---|---|---|---|---|---|---|---|---|---|
| AMI | 91.3 ± 1.2 | 96.9 ± 0.6 | 3.3 ± 1.1 | 68.7 ± 4.0 | 0.139 ± 0.012 | 0.035 ± 0.001 | 7.0e-06 | – | – |
| PH-STGNN | 83.7 ± 3.9 | 93.8 ± 0.4 | 10.8 ± 7.6 | 60.9 ± 3.5 | – | – | – | +7.6 [+3.8, +11.4] | <0.001 |
| AMI w/o inversion | 85.7 ± 2.9 | 93.4 ± 0.9 | 5.5 ± 3.7 | 60.4 ± 0.9 | 0.242 ± 0.047 | 0.066 ± 0.015 | 2.2e-03 | +7.8 [+4.7, +11.1] | <0.001 |
| ARMA-GNN | 83.0 ± 1.7 | 90.8 ± 0.7 | 5.6 ± 2.7 | 59.7 ± 4.0 | – | – | – | +8.7 [+4.8, +12.7] | <0.001 |
| WLS-LNR | 21.8 ± 4.2 | 40.9 ± 2.5 | 9.9 ± 0.6 | 9.4 ± 2.8 | – | – | – | +58.8 [+53.8, +64.0] | <0.001 |
| 1-NN | 30.0 ± 4.0 | 36.2 ± 0.8 | 15.7 ± 3.8 | 3.2 ± 1.3 | – | – | – | +64.9 [+60.6, +69.2] | <0.001 |

How the design was chosen: AMI was developed on dataset seed 42 of the 39-bus grid. Its test and zero-day scores for that seed were visible during development, so seed 42 is not fully independent evidence. The final choice (combined cut-set readout) was made on a split carved from the *training* data with held-out target buses. Seeds 43 and 44 and the whole 118-bus grid were first evaluated after the design was frozen. One idea, a prior that cannot see which bus it is judging, was tested in the same way, generalized worse and was dropped.

## 5. Cost

One thread of a server CPU, one window at a time (`scripts/profile_edge.py`). This is not an embedded device. AMI costs about twice the time of PH-STGNN and stays below the 33.3 ms PMU period in every run. No power sensor was readable, so energy is not reported.

Device: Intel(R) Xeon(R) Processor @ 2.10GHz (cpu, 1 thread(s)), ieee39, batch 1, 300 runs, power: n/m. FLOPs: matmul and convolution only, linear solves are not counted.

| Model | Det-F1 | Loc-F1 | θ RMSE (deg) | Phys. residual (p.u.) | Params | FLOPs | p50 ms | p95 ms | p99 ms | Miss 33 ms (%) | Working mem (MB) | Energy (mJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WLS-LNR | 21.9 | 14.0 | – | – | 0 | n/m | 1.95 | 2.25 | 2.60 | 0.0 | n/m | n/m |
| ARMA-GNN | 83.0 | 65.6 | – | – | 71,938 | 30,626,176 | 1.48 | 1.58 | 1.65 | 0.0 | 0.7 | n/m |
| PH-STGNN | 92.5 | 77.7 | – | – | 186,771 | 27,445,760 | 2.76 | 2.92 | 3.12 | 0.0 | 0.5 | n/m |
| AMI w/o inversion | 85.7 | 75.5 | 0.385 | 7.9e-04 | 211,037 | 29,316,322 | 3.38 | 3.70 | 5.23 | 0.0 | 1.1 | n/m |
| AMI | 94.5 | 80.1 | 0.242 | 1.7e-05 | 193,021 | 28,548,258 | 5.09 | 5.26 | 5.69 | 0.0 | 1.1 | n/m |

Device: Intel(R) Xeon(R) Processor @ 2.10GHz (cpu, 1 thread(s)), ieee118, batch 1, 300 runs, power: n/m. FLOPs: matmul and convolution only, linear solves are not counted.

| Model | Det-F1 | Loc-F1 | θ RMSE (deg) | Phys. residual (p.u.) | Params | FLOPs | p50 ms | p95 ms | p99 ms | Miss 33 ms (%) | Working mem (MB) | Energy (mJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WLS-LNR | 13.6 | 5.9 | – | – | 0 | n/m | 13.15 | 17.75 | 18.69 | 0.0 | n/m | n/m |
| ARMA-GNN | 76.4 | 53.4 | – | – | 71,938 | 121,300,480 | 2.86 | 3.17 | 4.19 | 0.0 | 2.1 | n/m |
| PH-STGNN | 78.2 | 55.6 | – | – | 186,771 | 77,113,984 | 5.02 | 5.45 | 5.64 | 0.0 | 2.1 | n/m |
| AMI w/o inversion | 81.5 | 56.5 | 0.238 | 9.5e-04 | 211,037 | 82,791,240 | 5.63 | 5.86 | 6.17 | 0.0 | 4.3 | n/m |
| AMI | 83.9 | 69.2 | 0.131 | 7.3e-06 | 193,021 | 143,515,512 | 9.10 | 10.13 | 10.63 | 0.0 | 3.4 | n/m |

## 6. Next steps

- Find out whether a language model adds anything beyond a fixed template: in the [RCA rerun on v2](../experiments/rca_v2/README.md) the template was more accurate.
- Profile on an embedded device with `scripts/profile_edge.py`.
- Compare detectors with a KL-based detectability floor: sweep the bias size and `mitm_delay_scale`.
