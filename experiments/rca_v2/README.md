# RCA rerun on benchmark v2

**Status: prepared, not run.** This folder holds the plan and the inputs. There are no language-model results here yet.

- [`PLAN.md`](PLAN.md): conditions, metric, the six tests and what will be concluded from them, fixed before the run
- `packs/ieee39_s{42,43,44}.npz`: 660 training and 220 evaluation windows per dataset seed, with telemetry text, reference reports and the frozen detector's outputs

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
