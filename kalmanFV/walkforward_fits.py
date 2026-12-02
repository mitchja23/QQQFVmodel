"""Per-day fits with the frozen 2022 shapes, for the 2023 walk-forward. The final model's fits start from these.

Fit days: 2022-12-30 and every 2023 test day but the last; the fit of a day forecasts the next test day. Each day is
fitted by combined_model_run.run_day with the frozen shapes shape_u15_{g4,g2,one}_2_9.v2.npz (importing this module
installs them for every day), and nothing from the next day is used. It fits five model sizes (RUNGS); the final
model (walkforward_fits_qown.py) starts from rung "four".
Usage: walkforward_fits.py <i0> <i1>     fit days i0..i1-1 (indices into fit_days()); days already on disk are skipped
Output: derived/wp8/fits/day_<date>.json
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import fit_tools as FT, combined_model as W, combined_model_run as R
import inputs_10ms as DA                                                   # (adds model/ to the path)
from day_loader import Ref

OUT = r"G:\580Project\derived\wp8\fits"
RUNGS = {k: R.VAR[k] for k in ("four", "two", "K1", "one", "old")}


def frozen_shape(univ, d, conf):
    """The frozen 2022 shape of configuration conf (regime 2, all its days, refined) and the noise speeds; the same for every day d."""
    z = np.load(os.path.join(W.OUT, f"shape_{univ}_{conf}_2_9.v2.npz")); return z["u"], W.grid_rn(len(z["u"]))


R.get_shape = frozen_shape                                          # the only change: every day uses the frozen R3 shapes


def fit_days():
    """2022-12-30, then every 2023 test day but the last."""
    ds = Ref(DA.ROOT, DA.CRSP, "2023").dates; return ["2022-12-30"] + list(ds[:-1])


if __name__ == "__main__":
    FT.pin_to_cpus(); os.makedirs(OUT, exist_ok=True); ds = fit_days(); i0, i1 = int(sys.argv[1]), int(sys.argv[2])
    for d in ds[i0:i1]:
        out = os.path.join(OUT, f"day_{d}.json")
        if os.path.exists(out): continue
        t = time.time(); r = R.run_day("u15", d, None, RUNGS, None, 8); json.dump(r, open(out, "w"))
        print(d, {k: round(v["chi2"], 2) for k, v in r.items() if isinstance(v, dict) and "chi2" in v}, f"{(time.time() - t) / 60:.1f} min", flush=True)
