# ==============================================================================
# CELL 4: Scores and the tests fixed in PLAN.md (CPU). Works on a partial run too, and says so.
# ==============================================================================
sh(sys.executable, "-m", "pip", "install", "-q", "pandapower==3.5.6", "simpy", "scikit-learn", "numba")
sh(sys.executable, "scripts/rca_v2_report.py", "--model", MODEL, "--runs", RUNS)
