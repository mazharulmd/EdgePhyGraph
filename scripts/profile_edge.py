"""
Standard benchmark for one device: accuracy, state RMSE, physics residual, parameters,
FLOPs, latency percentiles, memory and energy, for every detector on the same windows.

    python scripts/profile_edge.py --data data/ieee39_s42.pkl --weights experiments/v2 experiments/v2/baselines --out experiments/v2/profile_ieee39

Run it unchanged on the target (Jetson, Raspberry Pi, x86 gateway). Every quantity is
measured on the machine that runs the script; anything the machine cannot measure is
written as null and printed as "n/m" (not measured), never estimated.
"""
import argparse
import ctypes
import gc
import glob
import json
import os
import platform
import sys
import threading
import time

import numpy as np

PMU_PERIOD_MS = 1000.0 / 30.0


# ---------------------------------------------------------------------- energy sources
def _read(path):
    with open(path) as f:
        return f.read().strip()


def power_source():
    """Returns (name, fn -> watts) for the first readable sensor, or (None, None)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        pynvml.nvmlDeviceGetPowerUsage(h)
        return "NVML board power", lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
    except Exception:
        pass
    # Jetson INA3221: module input rail, mV * mA
    for d in glob.glob("/sys/bus/i2c/drivers/ina3221*/*/hwmon/hwmon*"):
        try:
            for lab in glob.glob(d + "/in*_label"):
                if _read(lab) in ("VDD_IN", "POM_5V_IN"):
                    n = lab.split("/in")[-1].split("_")[0]
                    v, i = f"{d}/in{n}_input", f"{d}/curr{n}_input"
                    _read(v), _read(i)
                    return "INA3221 module input", lambda: float(_read(v)) * float(_read(i)) / 1e6
        except Exception:
            continue
    rapl = "/sys/class/powercap/intel-rapl:0/energy_uj"
    try:
        last = [float(_read(rapl)), time.perf_counter()]

        def watts():
            e, t = float(_read(rapl)), time.perf_counter()
            w = (e - last[0]) / 1e6 / max(t - last[1], 1e-6)
            last[0], last[1] = e, t
            return w if w >= 0 else float("nan")    # counter wrap-around
        return "RAPL package-0", watts
    except Exception:
        return None, None


class Energy:
    def __init__(self, fn, period=0.02):
        self.fn, self.period, self.w = fn, period, []

    def __enter__(self):
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)
        if self.fn:
            self.th.start()
        return self

    def _loop(self):
        self.fn()
        while not self.stop.wait(self.period):
            self.w.append(self.fn())

    def __exit__(self, *a):
        self.stop.set()
        if self.fn:
            self.th.join()

    @property
    def watts(self):
        return float(np.nanmean(self.w)) if self.w else None


# ---------------------------------------------------------------------- measurements
def latency(fn, sync, runs, warmup, power_fn):
    """Per-call wall time of fn(i), with synchronisation inside the timed region."""
    for i in range(warmup):
        fn(i)
    sync()
    ts = np.empty(runs)
    with Energy(power_fn) as en:
        for i in range(runs):
            t0 = time.perf_counter()
            fn(i)
            sync()
            ts[i] = (time.perf_counter() - t0) * 1e3
    out = {"lat_ms_mean": float(ts.mean()), "lat_ms_p50": float(np.percentile(ts, 50)),
           "lat_ms_p95": float(np.percentile(ts, 95)), "lat_ms_p99": float(np.percentile(ts, 99)),
           "deadline_miss_pct": float((ts > PMU_PERIOD_MS).mean() * 100), "runs": int(runs),
           "power_w": en.watts, "energy_mj_per_window": None if en.watts is None else float(en.watts * ts.mean())}
    return out


def count_flops(model, batch, call):
    """Matmul/convolution FLOPs of one window (multiply and add counted separately)."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        call(model, batch)
    return int(fc.get_total_flops())


def _proc_status_mb(key):
    with open("/proc/self/status") as f:
        return next(int(l.split()[1]) / 1024 for l in f if l.startswith(key + ":"))


def peak_working_memory(run):
    """
    Resident memory (MB) that run() adds on top of the idle process. The kernel's peak counter
    is reset first; otherwise the peak of loading the dataset would hide inference completely.
    Returns None where /proc/self/clear_refs is not available (non-Linux, some containers).
    """
    try:
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)        # give freed heap pages back, so reuse is counted
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        idle = _proc_status_mb("VmRSS")
        run()
        return max(_proc_status_mb("VmHWM") - idle, 0.0)
    except (OSError, StopIteration):
        return None


def hardware():
    import torch
    cpu = platform.processor() or platform.machine()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith(("model name", "Model")))
    except Exception:
        pass
    if os.path.exists("/proc/device-tree/model"):
        cpu = _read("/proc/device-tree/model").strip("\x00")
    return {"cpu": cpu, "cores": os.cpu_count(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "python": platform.python_version()}


DEFAULT_MODELS = ["WLS-LNR", "ARMA-GNN", "PH-STGNN", "AMI w/o inversion", "AMI"]


def record_path(weights, case, seed, name, ext):
    """File of a training run, named as in train_eval.py. If several directories hold it, the last one counts (tuned baselines)."""
    paths = [os.path.join(d, f"{case}_s{seed}_{name.replace(' ', '_').replace('/', '')}{ext}") for d in weights]
    return next((p for p in reversed(paths) if os.path.exists(p)), paths[-1])


def select_models(requested, weights, case, seed):
    """Models to profile and models left out. A model asked for by name is never left out silently."""
    has = lambda m: m == "WLS-LNR" or not weights or os.path.exists(record_path(weights, case, seed, m, ".pt"))
    missing = [m for m in requested or DEFAULT_MODELS if not has(m)]
    if missing and requested:
        raise FileNotFoundError(f"no weights in {weights} for {case} seed {seed}: {', '.join(missing)}. "
                                "Train them with train_eval.py --save-weights")
    return [m for m in requested or DEFAULT_MODELS if m not in missing], missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", nargs="+", help="directories written by train_eval.py --save-weights; without it only cost is reported")
    ap.add_argument("--models", nargs="+", help="default: " + ", ".join(DEFAULT_MODELS) + " (those with saved weights)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=None, help="default: width in the training record, else the tuned value")
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()
    import torch
    import train_eval as T
    from threadpoolctl import threadpool_limits    # installed with scikit-learn
    torch.set_num_threads(a.threads)
    threadpool_limits(a.threads)                   # numpy/scipy BLAS is already loaded, so env variables are too late
    if a.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda requested but no CUDA device is available")
    ws = T.Workspace(a.data)
    ws.epg.device = dev = torch.device(a.device)
    sync = torch.cuda.synchronize if a.device == "cuda" else (lambda: None)
    test = ws.tensors["test"]
    singles = [{k: v[i:i + 1].to(dev) for k, v in test.items()} for i in range(0, len(test["y_graph"]), 7)]

    src, pfn = power_source()
    rows = []
    try:
        models, missing = select_models(a.models, a.weights, ws.case, ws.seed)
    except FileNotFoundError as e:
        ap.error(str(e))
    if missing:
        print(f"skipped, no weights in {a.weights}: {', '.join(missing)}", file=sys.stderr)
    for name in models:
        row = {"model": name}
        if name == "WLS-LNR":
            w = ws.splits["test"]
            fr = [x["x_phy"][:, -1].astype(np.float64) for x in w[::7]]
            Y = [ws.bank["Y"][ws.bank["index"][x["topo_line"]]] for x in w[::7]]
            fn = lambda i: ws.sim.wls_lnr(*fr[i % len(fr)][:, :4].T, Ybus=Y[i % len(fr)])
            row.update(params=0, flops=None, size_mb=0.0, **latency(fn, lambda: None, a.runs, a.warmup, pfn))
        else:
            hidden = a.hidden or T.TUNED.get(name, T.DEFAULT_HP)[0]
            if a.weights and not a.hidden:
                with open(record_path(a.weights, ws.case, ws.seed, name, ".json")) as f:
                    hidden = json.load(f)["hidden"]
            model = ws.build(name, hidden=hidden).to(dev).eval()
            row["hidden"] = hidden
            if a.weights:
                pt = record_path(a.weights, ws.case, ws.seed, name, ".pt")
                model.load_state_dict(torch.load(pt, map_location=dev, weights_only=True))
            n = sum(p.numel() for p in model.parameters())
            row.update(params=n, size_mb=n * 4 / 2 ** 20)
            if a.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                row["flops"] = count_flops(model, singles[0], ws.epg.call_detector)
                row.update(latency(lambda i: ws.epg.call_detector(model, singles[i % len(singles)]), sync, a.runs, a.warmup, pfn))
            if a.device == "cuda":
                row["peak_mem_mb"], row["mem_kind"] = torch.cuda.max_memory_allocated() / 2 ** 20, "CUDA allocated"
            else:
                def some_windows():
                    with torch.inference_mode():
                        for b in singles[:20]:
                            ws.epg.call_detector(model, b)
                row["peak_mem_mb"], row["mem_kind"] = peak_working_memory(some_windows), "resident memory added by inference"
        rec = record_path(a.weights, ws.case, ws.seed, name, ".json") if a.weights else ""
        if os.path.exists(rec):
            with open(rec) as f:
                m = json.load(f)
            for s in T.EVAL_SPLITS:
                row.update({f"{s}_{k}": m[s].get(k) for k in ("det_f1", "far", "loc_f1", "theta_rmse_deg_recovered",
                                                              "pq_rmse_pu_recovered", "physics_residual_pu")})
        rows.append(row)

    result = {"hardware": hardware(), "device": a.device, "threads": a.threads, "case": ws.case, "seed": ws.seed,
              "batch": 1, "power_source": src, "flops_note": "matmul and convolution only; linear solves are not counted",
              "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(result, f, indent=1)
    cols = [("model", "Model", "{}"), ("test_det_f1", "Det-F1", "{:.1f}"), ("test_loc_f1", "Loc-F1", "{:.1f}"),
            ("test_theta_rmse_deg_recovered", "θ RMSE (deg)", "{:.3f}"), ("test_physics_residual_pu", "Phys. residual (p.u.)", "{:.1e}"),
            ("params", "Params", "{:,}"), ("flops", "FLOPs", "{:,}"), ("lat_ms_p50", "p50 ms", "{:.2f}"), ("lat_ms_p95", "p95 ms", "{:.2f}"),
            ("lat_ms_p99", "p99 ms", "{:.2f}"), ("deadline_miss_pct", "Miss 33 ms (%)", "{:.1f}"), ("peak_mem_mb", "Working mem (MB)", "{:.1f}"),
            ("energy_mj_per_window", "Energy (mJ)", "{:.1f}")]
    # "–": the model has no such output; "n/m": not measured on this machine.
    fmt = lambda r, k, f: f.format(r[k]) if r.get(k) is not None else ("–" if k.startswith("test_") else "n/m")
    hw = result["hardware"]
    lines = [f"Device: {hw['gpu'] if a.device == 'cuda' else hw['cpu']} ({a.device}, {a.threads} thread(s)), {ws.case}, batch 1, "
             f"{a.runs} runs, power: {src or 'n/m'}. FLOPs: matmul and convolution only, linear solves are not counted.", "",
             "| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r, k, f) for k, _, f in cols) + " |" for r in rows]
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
