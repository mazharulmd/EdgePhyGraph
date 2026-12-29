"""
Is the injection forecast of AMI as certain as it claims to be?

    python scripts/calibration.py --data data/ieee39_s4?.pkl --weights experiments/v2 --out experiments/v2/calibration.json

For the attackable buses, the error of the forecast is divided by the predicted standard deviation. The RMS of
this ratio is 1 if the uncertainty is right, below 1 if it is too wide and above 1 if it is too narrow. "onset"
windows still contain genuine frames of the attacked buses, "ongoing" windows are forged from the first frame.
"""
import argparse
import json
import os

import numpy as np

from stress_v2 import Workspace, load_models, onset_inside


def ratio_rms(ws, split, net):
    p, windows, free = ws.epg.predict_windows(net, ws.tensors[split]), ws.splits[split], ws.bank["free"]
    truth = ws.tensors[split]["clean_last"].numpy()[..., 2:4]
    z = ((p["clean_pq"] - truth) / p["clean_pq_std"])[:, free]
    kind = np.array(["benign" if not w["y_graph"] else "onset" if onset_inside(w) else "ongoing" for w in windows])
    return {k: float(np.sqrt(np.mean(z[kind == k] ** 2))) for k in ("benign", "onset", "ongoing")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", default=["experiments/v2"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = []
    for path in a.data:
        ws = Workspace(path)
        net = load_models(ws, a.weights, ["AMI"])["AMI"][0]
        runs.append({"case": ws.case, "seed": ws.seed, **{s: ratio_rms(ws, s, net) for s in ("test", "zeroday")}})
        print(runs[-1], flush=True)
    if os.path.exists(a.out):                                        # one call per grid
        with open(a.out) as f:
            done = {(r["case"], r["seed"]) for r in runs}
            runs += [r for r in json.load(f)["runs"] if (r["case"], r["seed"]) not in done]
    runs.sort(key=lambda r: (r["case"], r["seed"]))
    mean = {c: {s: {k: float(np.mean([r[s][k] for r in runs if r["case"] == c])) for k in ("benign", "onset", "ongoing")}
                for s in ("test", "zeroday")} for c in sorted({r["case"] for r in runs})}
    with open(a.out, "w") as f:
        json.dump({"mean": mean, "runs": runs}, f, indent=1)
    print(json.dumps(mean, indent=1))


if __name__ == "__main__":
    main()
