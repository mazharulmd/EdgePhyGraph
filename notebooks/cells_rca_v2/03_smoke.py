# ==============================================================================
# CELL 2: Smoke test. Trains and evaluates two tiny jobs with the real 4-bit model
# and prints a time forecast for the full queue. Its scores mean nothing.
# ==============================================================================
sh(sys.executable, "scripts/rca_v2_run.py", "--model", MODEL, "--out", RUNS, "--smoke")
