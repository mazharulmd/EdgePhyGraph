import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                             # before numpy loads its BLAS

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from cell_loader import load_cells  # noqa: E402


@pytest.fixture(scope="session")
def epg():
    m = load_cells(device="cpu")
    m.torch.set_num_threads(1)
    return m


@pytest.fixture(scope="session")
def sims(epg):
    return {(c, b): epg.CyberPhysicalGridSimulator(c, 35.0, 42, benchmark=b)
            for c, b in (("ieee39", "v1"), ("ieee39", "v2"), ("ieee118", "v1"), ("ieee118", "v2"))}


@pytest.fixture(scope="session")
def sim39(sims):
    return sims[("ieee39", "v2")]


@pytest.fixture(scope="session")
def bank39(epg, sim39):
    return epg.build_topology_bank(sim39, sim39.train_n1_lines[:2] + sim39.heldout_n1_lines[:2])


@pytest.fixture(scope="session")
def windows39(epg, sim39):
    """A tiny v2 dataset: 1 train / 1 val / 1 test / 1 zero-day repeat of five scenarios."""
    cfg = dict(train_reps=1, val_reps=1, test_reps=1, zeroday_repeats=1, steps_per_ep=45, window_len=15,
               window_stride=6, snr_db=35.0)
    keep = {"nominal", "n1_line_trip", "wan_congestion", "sparse_ac", "line_overload"}
    jobs = [j for j in epg.episode_plan_v2(cfg, 7) if j["scenario"] in keep]
    return cfg, jobs, [w for j in jobs for w in epg.run_episode_job_v2(sim39, j, cfg)]


@pytest.fixture(scope="session")
def data39(epg, windows39, sim39):
    splits = {k: [dict(w) for w in windows39[2] if w["split"] == k] for k in ("train", "val", "test", "zeroday")}
    return splits, epg.fit_and_apply_scaler(splits)


def base_state(sim):
    net = sim.net
    return net.res_bus["vm_pu"].to_numpy(), np.deg2rad(net.res_bus["va_degree"].to_numpy())
