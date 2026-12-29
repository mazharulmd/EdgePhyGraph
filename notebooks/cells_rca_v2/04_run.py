# ==============================================================================
# CELL 3: Full run (15 jobs). Safe to interrupt and start again: finished jobs are skipped.
# Out of memory? Add "--gen-batch", "8". This affects generation speed, not training.
# ==============================================================================
sh(sys.executable, "scripts/rca_v2_run.py", "--model", MODEL, "--out", RUNS)
