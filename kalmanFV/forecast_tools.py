"""Helpers for the final model's forecasts: the walk-forward days, QQQ's microprice, the scored steps, splitting a
forecast into its parts, and the 10% floor on QQQ's own news.

H: the forecast horizons in 10 ms steps (100 ms, 1 s, 5 s, 10 s).
Importing this module imports walkforward_fits, which makes every day use the frozen 2022 shapes.
"""
import os, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import kalman_filter as KF, combined_model as W, combined_model_qown as Q
import inputs_10ms as DA, walkforward_fits as FD                                     # walkforward_fits installs the frozen R3 shapes
from day_loader import Ref

H = [10, 100, 500, 1000]; KEY = "fourq"
REFS = {}; _V0 = {}


def ref(y):
    """Holdings reference of year y (loaded once)."""
    if y not in REFS: REFS[y] = Ref(DA.ROOT, DA.CRSP, y)
    return REFS[y]


def good(rec):
    """True if a stored day fit has finite parameters and cost."""
    return all(np.isfinite(np.asarray(rec[k], float)).all() for k in ("B", "s2", "na")) and np.isfinite(rec["cost"])


def micro(d, grid):
    """QQQ's microprice (log, bp) on the grid: bid and ask weighted by the size at the other side, previous tick, quotes in trading
    state T with both sides; NaN before the first."""
    pf = pq.ParquetFile(os.path.join(DA.ROOT, "bbo", DA.stem(d) + ".bbo.parquet")); parts = []
    for g in range(pf.metadata.num_row_groups):
        st_ = pf.metadata.row_group(g).column(1).statistics
        if st_ is not None and st_.has_min_max and not (st_.min <= "QQQ" <= st_.max): continue
        t = pf.read_row_group(g, columns=["symbol", "ts_ns", "bid_px", "bid_sz", "ask_px", "ask_sz", "trading_state"])
        sy = np.asarray(t.column("symbol").to_pylist(), dtype=object); k = sy == "QQQ"
        if not k.any(): continue
        parts.append([t.column(c).to_numpy(zero_copy_only=False)[k] for c in ("ts_ns", "bid_px", "bid_sz", "ask_px", "ask_sz")] + [np.asarray(t.column("trading_state").to_pylist(), dtype=object)[k] == "T"])
    ts, bp, bs, ap, as_, st = (np.concatenate(z) for z in zip(*parts)); o = np.argsort(ts, kind="stable"); ts, bp, bs, ap, as_, st = ts[o], bp[o].astype(float), bs[o].astype(float), ap[o].astype(float), as_[o].astype(float), st[o]
    ok = st & np.isfinite(bp) & np.isfinite(ap) & (bp > 0) & (ap > 0) & (bs > 0) & (as_ > 0)
    m = (bp[ok] * as_[ok] + ap[ok] * bs[ok]) / (bs[ok] + as_[ok]) / 1e4; i = np.searchsorted(ts[ok], grid, side="right") - 1
    out = np.full(len(grid), np.nan); out[i >= 0] = 1e4 * np.log(m[i[i >= 0]]); return out


def valid_sets(mask, T):
    """For each horizon h, the steps t from 09:35 at which QQQ trades throughout [t, t + h]."""
    bad = np.r_[0, np.cumsum(~mask[:, 0])]; out = {}
    for h in H:
        t = np.arange(DA.I0, T - h); out[h] = t[bad[t + h + 1] - bad[t] == 0]
    return out


def days():
    """Walk-forward days: fit days (2022-12-30, then every 2023 test day but the last) and test days. Fit day i predicts test day i."""
    fds = FD.fit_days(); ds = list(ref("2023").dates); assert len(fds) == len(ds); return fds, ds


def good_q(rec):
    """good(), plus a finite s2q (QQQ's own-news variance)."""
    return good(rec) and np.isfinite(rec["s2q"])


def pieces(ss, Y, mask):
    """Filter one day and split QQQ's forecast at each horizon into its parts.
    Returns (res, white, fv, info): res[h] = (news part, noise part) of the forecast of the h-step change; white = the
    filtered minus the observed QQQ price (the white-noise part, the same at every horizon); fv = forecast-error variances;
    info = filter details."""
    b = ss.blocks[0]; ix = [b["P"]] + b["u"] + b["e"]; nu = len(b["u"]); out, tv, beta = KF.run(ss, Y, mask, np.eye(ss.ns)[ix]); assert np.isfinite(out).all(), KEY
    rows = ss.rows(H); fv, _ = ss.fvar(H); white = out @ ss.C[0][ix] - Y[:, 0]; res = {}
    for h in H:
        g = (rows[h] - ss.C[0])[ix]; assert abs(g[0]) < 1e-12; res[h] = (out[:, 1:1 + nu] @ g[1:1 + nu], out[:, 1 + nu:] @ g[1 + nu:])
    return res, white, fv, dict(tv=int(tv.sum()), constants=int(ss.D.shape[1]), ns=int(ss.ns), noise_states=len(b["e"]), s2q=ss.s2q)


def qqq_v0(d, w):
    """QQQ lag-0 return-variance moment of day d and kQ0 (the moment's response to a unit s2q)."""
    if d not in _V0:
        day = W.Day(d); m = W.pairs(day.n); y = W.binned(day.G, m); u, rn = FD.frozen_shape("u15", None, "g4")
        M = Q.ModelQ(u, rn, day.w, kind="four"); j0 = np.flatnonzero((M.m[:, 0] == 0) & (M.m[:, 1] == 0) & (M.m[:, 3] == 0))[0]
        _V0[d] = (float(y[j0]), float(M.kQ0[j0]))
    return _V0[d]


def ss_floor(z, w, f):
    """State space of a stored QQQ-news fit z, with s2q raised to at least f times QQQ's lag-0 return variance
    (f = 0.1 in the final model). Returns (SS, details of the floor)."""
    rec = z["fourq"]; v0, k0 = qqq_v0(z["d"], w); s2q = max(rec["s2q"], f * v0 / k0); u, rn = FD.frozen_shape("u15", None, "g4")
    ss = KF.SS(u, rn, KF.from_json(z, "fourq", u, rn, w), w, K=2, own="g", noise=99, kind="four", s2q=s2q)
    return ss, dict(s2q_fit=rec["s2q"], s2q=s2q, floored=bool(s2q > rec["s2q"]), v0=v0)
