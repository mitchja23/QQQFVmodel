r"""Runs the 2022 fit of combined_model: the delay shapes (stage 1) and the per-day fits (stage 2).

The fit uses 64 days of 2022 (fit_tools.dates), which fall into three regimes (combined_model.REG). Within a regime the
days are split into five folds. Stage 1 fits shapes for every regime, every fold left out, and every configuration in
CONF, plus fold 9 = all days of the regime. The final model uses regime 2 (July to December 2022), fold 9,
configuration g4 (a jump plus four exponentials), after combined_model_refine.py.
Stage 2 (run_day) fits one day with each variant in VAR and stores the fit with diagnostics (fit quality by block of
moments, the implied QQQ-basket relation). walkforward_fits.py reuses run_day for the 2023 walk-forward.

Usage: combined_model_run.py shapes <u5|u15> [regime]               stage 1 (files already on disk are skipped)
       combined_model_run.py days <u5|u15> <dev|main|all> <i0> <i1>  stage 2 on days i0..i1-1 of the 2022 fit days
Output: derived/wp7/comb/shape_<univ>_<conf>_<regime>_<fold>.npz and day_<univ>_<set>_<date>.json
"""
import glob, json, os, sys, time
import numpy as np
import fit_tools as FT, combined_model as W
DEV = FT.DEV
CONF = {"g4": ("g", "four"), "d4": ("delta", "four"), "g2": ("g", "two"), "one": ("g", "one")}
VAR = {"four": dict(conf="g4", kind="four"), "four_delta": dict(conf="d4", kind="four", own="delta"), "two": dict(conf="g2", kind="two"), "K1": dict(conf="g4", kind="four", K=1),
       "white": dict(conf="g4", kind="four", noise=1), "one": dict(conf="one", kind="one"), "old": dict(conf="one", kind="one", K=1, noise=1)}


def used():
    """The 2022 fit days."""
    return FT.dates()


def reg_days(r):
    """The fit days in regime r."""
    return [d for d in used() if W.regime(d) == r]


def fold(d):
    """Cross-validation fold (0-4) of day d within its regime."""
    return reg_days(W.regime(d)).index(d) % 5


def sfile(univ, conf, r, f):
    """Path of the stage-1 shape file for a universe, configuration, regime and fold."""
    return os.path.join(W.OUT, f"shape_{univ}_{conf}_{r}_{f}.npz")


def shapes(univ, part=None):
    """Stage 1: fit the shapes of every regime (or only regime `part`), fold and configuration not yet on disk."""
    FT.pin_to_cpus(); os.makedirs(W.OUT, exist_ok=True)
    for r in range(3):
        if part is not None and r != part: continue
        ds = reg_days(r); D = [W.Day(d, univ) for d in ds]; print("regime", r, len(ds), flush=True)
        for f in list(range(5)) + [9]:                                                        # fold 9: all the used days of the regime (for the final days)
            tr = [x for x, d in zip(D, ds) if f == 9 or fold(d) != f]
            for conf, (own, kind) in CONF.items():
                out = sfile(univ, conf, r, f)
                if os.path.exists(out): continue
                t = time.time(); sh = W.Shape(tr, kind=kind, own=own); u, cost = sh.fit(5, seed=f); np.savez(out, u=u, cost=cost, nres=sh.y.size, n=len(tr)); print(r, f, conf, f"cost {cost:.0f} of {sh.y.size} residuals, {time.time() - t:.0f}s", flush=True)


def get_shape(univ, d, conf):
    """Shape (refined .v2 if it exists) and noise speeds that day d uses: its regime, with its own fold left out."""
    p = sfile(univ, conf, W.regime(d), fold(d)); p2 = p[:-4] + ".v2.npz"; z = np.load(p2 if os.path.exists(p2) else p); return z["u"], W.grid_rn(len(z["u"]))


def run_day(univ, d, nxt, variants, own, starts):
    """Stage 2 on day d for each variant in `variants`. Returns the day's record: fits, costs and diagnostics."""
    day = W.Day(d, univ); nd = W.Day(nxt, univ) if nxt else None; m = W.pairs(day.n); S = W.weights(day, m); Li, jit = W.whiten(S); y = W.binned(day.G, m); fl = W.floor(day, m, Li); res = {"d": d, "floor": fl, "jit": jit, "M": len(m), "names": day.names}
    bb = lambda A: (A[0, 1:] @ day.w) / (day.w @ A[1:, 1:] @ day.w); free = W.r2_next(day.G, nd.G, day.n).mean(0).tolist() if nd is not None else None; res["free_r2"] = free
    dat = {H: (W.agg(day.G, H)) for H in (10, 100, 500, 1000, 6000)}; res["basket_data"] = {H: bb(a) for H, a in dat.items()}; res["beta60_data"] = (dat[6000][0, 1:] / dat[6000][0, 0]).tolist()
    res["cov_resid"] = None; blocks = {}
    for nm, kw in variants.items():
        if True:
            u, rn = get_shape(univ, d, kw["conf"]); K = kw.get("K", 2); t = time.time()
            MM, fits = W.stage2(day, u, rn, Li, K, kw.get("own", "g"), kw.get("noise", 99), kw["kind"], starts=starts if nm in ("four",) else 3); c0, th = fits[0][0], fits[0][1]
            Cf = W.full(MM, th, 6000); mo = {H: W.agg(Cf, H) for H in (10, 100, 500, 1000, 6000)}; B, s2, na = (np.asarray(z) for z in MM.split(th)); e = Li @ (np.asarray(MM.f(th)) - y)
            # chi2 of each block of moments taken alone (marginal covariance)
            a, b, s, lo, hi = m.T; bl = {}
            for lab, sel in (("QQQ-QQQ", (a == 0) & (b == 0)), ("QQQ-stock lag0", (a == 0) & (b > 0) & (lo == 0)), ("QQQ-stock lags", (a == 0) & (b > 0) & (lo > 0)), ("stock own", (a == b) & (a > 0)), ("stock-stock lag0", (a > 0) & (b > a) & (lo == 0)), ("stock-stock lags", (a > 0) & (b > a) & (lo > 0))):
                j = np.flatnonzero(sel); Sj = S[np.ix_(j, j)]; rj = (np.asarray(MM.f(th)) - y)[j]; Lj = np.linalg.cholesky(Sj + 1e-10 * np.mean(np.diag(Sj)) * np.eye(len(j))); z = np.linalg.solve(Lj, rj); bl[lab] = float(z @ z / len(j))
            rec = dict(cost=c0, chi2=2 * c0 / len(m), P=MM.P, starts=[f[0] for f in fits], sec=time.time() - t, blocks=bl, basket={H: bb(x) for H, x in mo.items()}, beta60=(mo[6000][0, 1:] / mo[6000][0, 0]).tolist(), B=B.tolist(), s2=s2.tolist(), na=na.tolist())
            if nd is not None: rec["r2"] = W.r2_next(Cf, nd.G, day.n).mean(0).tolist()
            res[nm] = rec
    return res


def days(univ, which, i0, i1, own):
    """Stage 2 on fit days i0..i1-1, one JSON file per day (days already on disk are skipped)."""
    FT.pin_to_cpus(); ds = used()
    for k in range(i0, min(i1, len(ds))):
        d = ds[k]; out = os.path.join(W.OUT, f"day_{univ}_{which}_{d}.json")
        if os.path.exists(out): continue
        nx = ds[k + 1] if k + 1 < len(ds) else None
        if which == "dev" and d not in DEV: continue
        va = VAR if which != "main" else {k_: VAR[k_] for k_ in ("four", "two", "K1", "old")}
        r = run_day(univ, d, nx, va, own, 8); json.dump(r, open(out, "w")); print(d, {k_: round(v["chi2"], 2) for k_, v in r.items() if isinstance(v, dict) and "chi2" in v}, "floor", round(r["floor"], 2), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "shapes": shapes(a[2], int(a[3]) if len(a) > 3 else None)
    elif a[1] == "days": days(a[2], a[3], int(a[4]), int(a[5]), a[6] if len(a) > 6 and a[6] != "both" else None)
