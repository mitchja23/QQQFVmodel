"""The final results: the model combined with QQQ's microprice, against the microprice alone, over the 198 test days.

Reads derived/wp8c/eval/day_<date>.npz . Walk-forward: each 2023 day is scored with no-intercept
least-squares weights fitted on the previous day (2022-12-30 supplies 2023-01-03's). Pooled R2 = 1 - (sum of squared
errors) / (sum of squared changes) over all days; 95% intervals from a day bootstrap (2,000 draws, seed 580).
Writes derived/wp8c/summary.json: pooled R2 and its interval for each set, the difference from the microprice with its
interval, and the number of days better than the microprice. (First run as pool_json.py; its note keeps that name.)
"""
import glob, json, os
import numpy as np
D = r"G:\580Project\derived\wp8c"; EV = os.path.join(D, "eval"); H_MS = [100, 1000, 5000, 10000]
SETS = {"micro": [3], "model": [0], "combo": [0, 3], "combo_nw": [1, 3], "combo_news": [2, 3]}
days = sorted(os.path.basename(p)[4:14] for p in glob.glob(os.path.join(EV, "day_*.npz")))
assert days[0] == "2022-12-30" and len(days) == 199, (days[0], len(days))
L = {d: np.load(os.path.join(EV, f"day_{d}.npz")) for d in days}
sse = {k: [] for k in SETS}; tot = []
for prev, d in zip(days[:-1], days[1:]):
    p, z = L[prev], L[d]
    for k, ix in SETS.items():
        r = []
        for j in range(4):
            c = np.linalg.solve(p["XX"][j][np.ix_(ix, ix)], p["Xa"][j][ix])
            r.append(z["aa"][j] - 2 * c @ z["Xa"][j][ix] + c @ z["XX"][j][np.ix_(ix, ix)] @ c)
        sse[k].append(r)
    tot.append(z["aa"])
sse = {k: np.array(v) for k, v in sse.items()}; tot = np.array(tot); n = len(tot)
B = np.random.default_rng(580).integers(0, n, (2000, n))
r2 = lambda k, i=slice(None): 1 - sse[k][i].sum(0) / tot[i].sum(0)
out = {"note": "POST HOC combination test; see code/pool_json.py", "H_ms": H_MS, "days": n, "first": days[1], "last": days[-1],
       "n_boot": 2000, "seed": 580, "pooled_r2": {}, "ci95": {}, "diff_vs_micro": {}, "ci95_diff_vs_micro": {}, "days_better_than_micro": {}}
for k in SETS:
    bs = np.array([r2(k, b) for b in B])
    out["pooled_r2"][k] = r2(k).tolist(); out["ci95"][k] = np.percentile(bs, [2.5, 97.5], 0).T.tolist()
    if k != "micro":
        bd = np.array([r2(k, b) - r2("micro", b) for b in B])
        out["diff_vs_micro"][k] = (r2(k) - r2("micro")).tolist(); out["ci95_diff_vs_micro"][k] = np.percentile(bd, [2.5, 97.5], 0).T.tolist()
        out["days_better_than_micro"][k] = ((sse["micro"] - sse[k]) > 0).sum(0).tolist()
json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("pooled_r2", "diff_vs_micro", "days_better_than_micro")}, indent=0)[:1500])
