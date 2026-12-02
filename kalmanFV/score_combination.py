r"""Scores the final model on each 2023 test day, stored as sums for pool_combination.py.

For test day d: take the previous fit day's QQQ-news fit, raise s2q to at least F = 10% of QQQ's lag-0 return
variance, filter the day, and at each horizon (100 ms, 1 s, 5 s, 10 s) form
  X = [model full forecast, model news-only forecast (news + white), news part only, microprice - mid]
and the actual change a in QQQ's mid. It stores X'X, X'a, a'a and n per horizon, so the combination weights can be
fitted on one day and scored on the next. 2022-12-30 is scored with its own fit, only to supply 2023-01-03's weights.
Usage: score_combination.py <outdir> <date> ...   (the results used outdir = derived/wp8c/eval; days done are skipped)
The original run, as combo_test.py, used 8 processes, each with one BLAS thread and every 8th day.
"""
import json, os, sys, time
import numpy as np
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "..", "model"))
import inputs_10ms as DA, forecast_tools as E, walkforward_fits_qown as FQ

F = 0.1; H = E.H


def run(d, fds, ds, out):
    """Score day d and write <out>/day_<d>.npz."""
    t0 = time.time(); i = 0 if d == fds[0] else ds.index(d)   # 2022-12-30: in-sample with its own fit, only supplies weights for 2023-01-03
    Y, mask, w, names, grid = DA.levels(E.ref(d[:4]), d); T = len(Y); sets = E.valid_sets(mask, T)
    z = json.load(open(os.path.join(FQ.OUT, f"day_{fds[i]}.json"))); assert E.good_q(z["fourq"])
    ss, fl = E.ss_floor(z, w, F); res, white, fv, inf = E.pieces(ss, Y, mask)
    mp = np.nan_to_num(E.micro(d, grid) - Y[:, 0])
    XX = np.zeros((len(H), 4, 4)); Xa = np.zeros((len(H), 4)); aa = np.zeros(len(H)); n = np.zeros(len(H))
    for j, h in enumerate(H):
        t = sets[h]; a = Y[t + h, 0] - Y[t, 0]; news, noise = res[h][0][t], res[h][1][t]; wt = white[t]
        X = np.column_stack([news + noise + wt, news + wt, news, mp[t]])
        XX[j] = X.T @ X; Xa[j] = X.T @ a; aa[j] = a @ a; n[j] = len(a)
    np.savez(os.path.join(out, f"day_{d}.npz"), XX=XX, Xa=Xa, aa=aa, n=n)
    print(d, "fit", fds[i], f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); fds, ds = E.days(); ds = list(ds)
    for d in sys.argv[2:]:
        if not os.path.exists(os.path.join(out, f"day_{d}.npz")):
            try: run(d, fds, ds, out)
            except Exception as e: print(d, "FAILED", repr(e), flush=True)
