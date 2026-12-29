# RCA rerun on benchmark v2

**Status: finished** (Qwen2.5-7B, 15 of 15 jobs, one Colab L4). Results: [`summary_7B.md`](summary_7B.md).

- [`PLAN.md`](PLAN.md): conditions, metric, the six tests and what will be concluded from them, fixed before the run
- `packs/ieee39_s{42,43,44}.npz`: 660 training and 220 evaluation windows per dataset seed, with telemetry text, reference reports and the frozen detector's outputs
- `runs/`: every generated report, with settings, package versions, training log and timing, as written by the notebook at commit `b40ad3e`
- `summary_7B.{md,json}`: all scores and tests, computed from `runs/` with `requirements-cpu.txt`. The summary printed by Colab agrees in every accuracy and test. It differs by up to 0.1 points in the zero-day PCS and by 0.3 in the PCS strict of `reference`, which corresponds to one AC-OPF per system that converges on one machine and not on the other
- `colab_run.ipynb`: the executed notebook with its outputs

## Result

By the rules of [`PLAN.md`](PLAN.md):

1. **Graph tokens improve the reports by 2.2 points** when the detector's text is already there (95% CI 0.7 to 3.6, Holm p = 0.003; +2.3, +2.3 and +2.0 in the three seeds). About three quarters of the gain comes from naming benign events. On the zero-day split (secondary) no improvement is shown: 0.7 points, CI -0.5 to 2.1.
2. **The language model was not shown to be more accurate than a template.** It is less accurate: 4.9 points on `test` and 12.3 on `zeroday`, both p < 0.001.
3. The model uses the content of the tokens on `test`: tokens of another window cost 2.2 points (Holm p = 0.002).

Seen in the reports afterwards, not planned:

- `text` answers `[NORMAL: ...]` in all 660 windows. Its 33.6% come from the benign windows alone, and `full - text` and `tokens - text` mostly measure this collapse. Whether a better text prompt or longer training avoids it was not tested.
- `full` names `line_overload` for 316 of the 329 attacks it detects.
- With held-out targets, 85% of the buses `full` names as targets were targets in training, and 8% are correct.
- All 660 `zero_shot` reports were cut at the limit of 288 tokens. No other report was cut.

## Run it

On Colab: open [`notebooks/RCA_Rerun_v2_Colab_L4.ipynb`](../../notebooks/RCA_Rerun_v2_Colab_L4.ipynb), choose an L4 GPU and run the cells in order. On any other CUDA machine:

```bash
pip install -r requirements-rca.txt
```

```bash
python scripts/rca_v2_run.py --smoke
```

```bash
python scripts/rca_v2_run.py
```

The smoke test takes the real 4-bit path with two tiny jobs and prints a time forecast for the whole queue. The full command runs 15 jobs, writes one JSON per job to `runs/` and skips finished jobs when started again. It refuses to mix results made with different settings.

## Score it

No GPU, versions from `requirements-cpu.txt`:

```bash
python scripts/rca_v2_report.py
```

This writes `summary_7B.md` and `summary_7B.json`, and marks them as incomplete while jobs are missing.

## Rebuild the inputs

Steps 1 and 2 of the main README, then for each seed:

```bash
python scripts/rca_v2_pack.py --data data/ieee39_s42.pkl --weights experiments/v2 --out experiments/rca_v2/packs
```

The script stops if the detector weights do not reproduce the scores recorded in `experiments/v2/`.
