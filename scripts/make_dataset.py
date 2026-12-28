"""
Generate a hardened (benchmark v2) dataset in parallel and cache it as a pickle.

    python scripts/make_dataset.py --case ieee39 --seed 42 --out data/ieee39_s42.pkl
"""
import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from cell_loader import load_cells  # noqa: E402

DEFAULT_CFG = {"n_repeats": 45, "train_reps": 30, "val_reps": 5, "test_reps": 10, "zeroday_repeats": 10,
               "steps_per_ep": 60, "window_len": 15, "window_stride": 5, "snr_db": 35.0}
_CTX = {}


def _init(case, snr_db, seed):
    epg = load_cells()
    _CTX["epg"] = epg
    _CTX["sim"] = epg.CyberPhysicalGridSimulator(case, snr_db, seed, benchmark="v2")


def _run(args):
    job, cfg, kw = args
    return _CTX["epg"].run_episode_job_v2(_CTX["sim"], job, cfg, **kw)


def simulate(case, jobs, cfg, seed, workers=None, **kw):
    """Run planned v2 episodes in parallel; order (and so the dataset) does not depend on worker count."""
    workers = workers or os.cpu_count() or 1
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(case, cfg["snr_db"], seed)) as ex:
        return [w for ws in ex.map(_run, [(j, cfg, kw) for j in jobs], chunksize=2) for w in ws]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="ieee39", choices=["ieee39", "ieee118"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=None)
    for k in ("train_reps", "val_reps", "test_reps", "zeroday_repeats", "steps_per_ep", "window_stride"):
        ap.add_argument(f"--{k}", type=int, default=DEFAULT_CFG[k])
    a = ap.parse_args()
    cfg = dict(DEFAULT_CFG, **{k: getattr(a, k) for k in ("train_reps", "val_reps", "test_reps", "zeroday_repeats",
                                                         "steps_per_ep", "window_stride")})
    cfg["n_repeats"] = cfg["train_reps"] + cfg["val_reps"] + cfg["test_reps"]
    t0 = time.time()
    epg = load_cells()
    windows = simulate(a.case, epg.episode_plan_v2(cfg, a.seed), cfg, a.seed, a.workers)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump({"case": a.case, "seed": a.seed, "cfg": cfg, "windows": windows}, f)
    by = {}
    for w in windows:
        by.setdefault(w["split"], []).append(w["y_graph"])
    print(f"[{a.case} s{a.seed}] {time.time() - t0:.0f}s ->", {k: (len(v), int(sum(v))) for k, v in by.items()})


if __name__ == "__main__":
    main()
