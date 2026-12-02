"""Per-day fits of the final model (with QQQ's own news) for the 2023 walk-forward.

For each fit day d, fits combined_model_qown with stage2_q: three starts from
day d's frozen-shape fit (rung "four", with s2q at 1e-6, 5% and 20% of QQQ's lag-0 variance) plus two random starts.
The models are nested, so the cost is never above that fit's. Nothing from day d+1 is used.
It also records the out-of-sample fit cost of the previous fit day's parameters on day d's moments, when that fit is
already on disk; the `oos` mode fills in the rest.
Usage: walkforward_fits_qown.py <i0> <i1>   fit days i0..i1-1 (indices into walkforward_fits.fit_days())
       walkforward_fits_qown.py oos         fill in the missing out-of-sample costs
Output: derived/wp8q/fits/day_<date>.json (read by score_combination.py) and derived/wp8q/oos/day_<date>.json
"""
import json, os, sys, time
import numpy as np, jax.numpy as jnp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import fit_tools as FT, combined_model as W, combined_model_qown as Q, kalman_filter as KF
import walkforward_fits as FD                                         # frozen R3 shapes, fit_days()
import forecast_tools as E

OUT = r"G:\580Project\derived\wp8q\fits"; OOS = r"G:\580Project\derived\wp8q\oos"


def blocks(M, m, S, y, th):
    """Chi2 per moment of the fit within each block of moments taken alone (QQQ-QQQ, QQQ-stock, stock own, stock-stock)."""
    a, b, s, lo, hi = m.T; bl = {}; r = np.asarray(M.f(th)) - y
    for lab, sel in (("QQQ-QQQ", (a == 0) & (b == 0)), ("QQQ-stock lag0", (a == 0) & (b > 0) & (lo == 0)), ("QQQ-stock lags", (a == 0) & (b > 0) & (lo > 0)),
                     ("stock own", (a == b) & (a > 0)), ("stock-stock lag0", (a > 0) & (b > a) & (lo == 0)), ("stock-stock lags", (a > 0) & (b > a) & (lo > 0))):
        j = np.flatnonzero(sel); Sj = S[np.ix_(j, j)]; Lj = np.linalg.cholesky(Sj + 1e-10 * np.mean(np.diag(Sj)) * np.eye(len(j))); zz = np.linalg.solve(Lj, r[j]); bl[lab] = float(zz @ zz / len(j))
    return bl


def moments(d):
    """Day d's moments, moment list, weighting matrix and its whitening."""
    day = W.Day(d); m = W.pairs(day.n); S = W.weights(day, m); Li, jit = W.whiten(S); y = W.binned(day.G, m); return day, m, S, Li, jit, y


def oos_cost(prev, day, m, Li, y):
    """Out-of-sample chi2 per moment of fit day prev's amended and frozen records on this day's moments (with this day's index weights)."""
    zq = json.load(open(os.path.join(OUT, f"day_{prev}.json"))); z4 = json.load(open(os.path.join(FD.OUT, f"day_{prev}.json"))); u, rn = FD.frozen_shape("u15", None, "g4")
    MQ = Q.ModelQ(u, rn, day.w, kind="four"); th4 = KF.from_json(z4, "four", u, rn, day.w); thq = np.r_[KF.from_json(zq, "fourq", u, rn, day.w), .5 * np.log(max(zq["fourq"]["s2q"], 1e-52))]
    M0 = W.Model(u, rn, day.w, kind="four"); e4 = Li @ (np.asarray(M0.f(th4)) - y); eq = Li @ (np.asarray(MQ.f(thq)) - y)
    return dict(fit_day=prev, fourq=float(eq @ eq / len(m)), four=float(e4 @ e4 / len(m)))


def fit_day(d, fds):
    """Fit one day. Returns its record: the parameters (B, s2, na, s2q), the cost and diagnostics."""
    t = time.time(); day, m, S, Li, jit, y = moments(d); u, rn = FD.frozen_shape("u15", None, "g4")
    z4 = json.load(open(os.path.join(FD.OUT, f"day_{d}.json"))); th4 = KF.from_json(z4, "four", u, rn, day.w)
    M, fits = Q.stage2_q(day, u, rn, Li, th4, random_starts=2, seed=0); c0, th = fits[0][0], fits[0][1]; B, s2, na, s2q = (np.asarray(x) for x in M.split_q(jnp.asarray(th)))
    j0 = np.flatnonzero((M.m[:, 0] == 0) & (M.m[:, 1] == 0) & (M.m[:, 3] == 0))[0]
    rec = dict(cost=float(c0), chi2=2 * float(c0) / len(m), cost_four=z4["four"]["cost"], chi2_four=z4["four"]["chi2"], P=M.P, best_start=fits[0][4],
               starts=[(float(f[0]), f[4], int(f[2]), bool(f[3])) for f in fits], sec=time.time() - t, blocks=blocks(M, m, S, y, th), blocks_four=z4["four"]["blocks"],
               s2q=float(s2q), s2q_share_lag0=float(s2q * M.kQ0[j0] / Q.qqq_lag0(M, y)), B=B.tolist(), s2=s2.tolist(), na=na.tolist())
    assert c0 <= z4["four"]["cost"] * (1 + 1e-6) + 1e-6, (d, c0, z4["four"]["cost"])                # nested: never worse than the frozen fit
    res = {"d": d, "floor": z4["floor"], "M": len(m), "names": day.names, "fourq": rec}
    i = fds.index(d)
    if i > 0 and os.path.exists(os.path.join(OUT, f"day_{fds[i - 1]}.json")):
        json.dump(oos_cost(fds[i - 1], day, m, Li, y), open(os.path.join(OOS, f"day_{d}.json"), "w"))
    return res


def fill_oos(fds):
    """Compute the out-of-sample costs not yet on disk."""
    ds = list(E.days()[1])
    for i, d in enumerate(ds):
        p = os.path.join(OOS, f"day_{d}.json")
        if os.path.exists(p) or not os.path.exists(os.path.join(OUT, f"day_{fds[i]}.json")): continue
        day, m, S, Li, jit, y = moments(d); json.dump(oos_cost(fds[i], day, m, Li, y), open(p, "w")); print("oos", d, flush=True)


if __name__ == "__main__":
    FT.pin_to_cpus(); os.makedirs(OUT, exist_ok=True); os.makedirs(OOS, exist_ok=True); fds = FD.fit_days()
    if sys.argv[1] == "oos": fill_oos(fds); sys.exit()
    i0, i1 = int(sys.argv[1]), int(sys.argv[2])
    for d in fds[i0:i1]:
        out = os.path.join(OUT, f"day_{d}.json")
        if os.path.exists(out): continue
        t = time.time(); r = fit_day(d, fds); json.dump(r, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
        q = r["fourq"]; print(d, f"chi2 {q['chi2']:.2f} (frozen {q['chi2_four']:.2f}), s2q share {q['s2q_share_lag0']:.3f}, best {q['best_start']}, {(time.time() - t) / 60:.1f} min", flush=True)
