r"""Builds each day's 10 ms return moments: the data the model is fitted to.

Series: QQQ, the 15 named series and REST (log dollar value of the remaining holdings), from the event-level best bid
and offer (derived/bbo, from book/). A series' mid at each 10 ms step is its latest quote with trading state T and
both sides; before a holding's first valid quote of the day it is valued at its prior CRSP close, else its first mid.
Window: 09:35 to 5 minutes before the close.
Per day it writes derived/wp7/fine/<date>.npz:
  G[a, b, k]   (1/T) sum_t r_a,t r_b,t+k for k = 0..6000 (to 60 s), returns demeaned
  GO, GE       the same over odd or even 1-minute blocks only (k = 0..200), for the weighting check
  v, w, names, T   per-minute variance of each series, the day's index weights, series names, number of steps
Usage: moments_10ms.py acc <i0> <i1>               days i0..i1-1 of the 2022 fit days (fit_tools.dates)
       moments_10ms.py year <YYYY> <i0> <i1>       days i0..i1-1 of that year's holdings (e.g. the 2023 walk-forward)
"""
import json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import fit_tools as FT
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from day_loader import Ref
ROOT = r"G:\580Project\derived"; CRSP = r"D:\580Project\crspData.csv"; OUT = r"G:\580Project\derived\wp7\fine"; NS = 10**9
STEP = 10_000_000; KM = 6000; KB = 200; BLK = 6000                      # 6000 steps of 10 ms = 1 minute
UNIV = r"G:\580Project\derived\series\universes.csv"


def returns(ref, d):
    """T x 17 array of 10 ms returns in bp (QQQ, 15 named series, REST), weights, names."""
    stem = f"S{d[5:7]}{d[8:10]}{d[2:4]}-v50"
    close = json.load(open(os.path.join(ROOT, "book", stem + ".book.json"))).get("session_close_ns") or 57_600 * NS
    grid = np.arange(34_500 * NS, close - 300 * NS + 1, STEP, dtype=np.int64); n = len(grid)
    h = ref.H[ref.H.date == d].reset_index(drop=True); w = ref.W[ref.W.date == d].set_index("symbol").weight
    pf = pq.ParquetFile(os.path.join(ROOT, "bbo", stem + ".bbo.parquet")); want = set(["QQQ"] + h.symbol.tolist()); mids, parts = {}, {}
    for g in range(pf.metadata.num_row_groups):                             # a symbol may span several row groups
        st_ = pf.metadata.row_group(g).column(1).statistics
        if st_ is not None and st_.has_min_max and st_.min == st_.max and st_.min not in want: continue
        t = pf.read_row_group(g, columns=["symbol", "ts_ns", "bid_px", "ask_px", "trading_state"]); sy = np.asarray(t.column("symbol").to_pylist(), dtype=object)
        cut = np.flatnonzero(np.r_[True, sy[1:] != sy[:-1], True]); T_ = t.column("ts_ns").to_numpy(); st = np.asarray(t.column("trading_state").to_pylist(), dtype=object) == "T"
        bd, ak = (t.column(c).to_numpy(zero_copy_only=False).astype(float) for c in ("bid_px", "ask_px"))
        for a, b in zip(cut[:-1], cut[1:]):
            if sy[a] in want: parts.setdefault(sy[a], []).append((T_[a:b], bd[a:b], ak[a:b], st[a:b]))
    for s in want:
        assert s in parts, (d, s); ts, bid, ask, st = (np.concatenate(z) for z in zip(*parts[s])); ok = st & np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > 0)
        ts, mid = ts[ok], (bid[ok] + ask[ok]) / 2e4; assert (np.diff(ts) >= 0).all(), (d, s)
        i = np.searchsorted(ts, grid, side="right") - 1
        m = np.full(n, np.nan); good = i >= 0; m[good] = mid[i[good]]
        if not good.all():                                              # before the first valid quote
            v = np.nan if s == "QQQ" else ref.prev.get((d, int(h.permno[h.symbol == s].iloc[0])), np.nan)
            m[~good] = v if np.isfinite(v) else mid[0]
        mids[s] = m
    assert want == set(mids), (d, sorted(want - set(mids)))
    X = np.column_stack([mids[s] for s in h.symbol]) * h.shares.values
    uu = pd.read_csv(UNIV); uu = uu[uu.universe == "u15"]; perm = h.permno.values.astype(int); used = np.zeros(len(perm), bool)
    cols, names, ws = [np.log(mids["QQQ"])], [], []
    for _, r in uu.iterrows():
        m = np.isin(perm, [int(p) for p in str(r.permnos).split()]); assert m.any() and not (m & used).any(); used |= m
        cols.append(np.log(X[:, m].sum(1))); names.append(r.series); ws.append(w.reindex(h.symbol).values[m].sum())
    cols.append(np.log(X[:, ~used].sum(1))); names.append("REST"); ws.append(w.reindex(h.symbol).values[~used].sum()); ws = np.array(ws); assert abs(ws.sum() - 1) < 1e-9
    y = np.column_stack(cols); assert np.isfinite(y).all()
    return np.diff(y, axis=0) * 1e4, ws / ws.sum(), names


def ccov(x, y, KM, NF=1 << 16):
    """(1/T) sum_t x_t y_{t+k}, k = 0..KM, all pairs (a, b); x, y: T x n. Segments of x against y segments that reach KM steps further (no wrap-around)."""
    T, n = x.shape; H = NF - KM; acc_ = np.zeros((NF // 2 + 1, n, n), complex)
    for t in range(0, T, H):
        X = np.fft.rfft(x[t:t + H], NF, axis=0); Y = np.fft.rfft(y[t:t + H + KM], NF, axis=0)
        acc_ += np.conj(X)[:, :, None] * Y[:, None, :]
    return np.fft.irfft(acc_, NF, axis=0)[:KM + 1].transpose(1, 2, 0) / T


def acc(i0, i1, year=None):
    """Write the moments file of each day in the range, skipping days already on disk."""
    FT.pin_to_cpus(); os.makedirs(OUT, exist_ok=True); ref = Ref(ROOT, CRSP, year or "2022")
    for d in (FT.dates() if year is None else ref.dates)[i0:i1]:
        out = os.path.join(OUT, d + ".npz")
        if os.path.exists(out): continue
        r, w, names = returns(ref, d); r = r - r.mean(0); T = len(r)
        blk = (np.arange(T) // BLK) % 2; nb = T // BLK
        Gd = ccov(r, r, KM); odd = r * (blk == 1)[:, None]; ev = r * (blk == 0)[:, None]
        GO, GE = (ccov(z, r, KB) for z in (odd, ev)); nO, nE = (blk == 1).mean(), (blk == 0).mean()
        np.savez(out, G=Gd.astype(np.float32), GO=(GO / nO).astype(np.float32), GE=(GE / nE).astype(np.float32), v=np.array([(r[k * BLK:(k + 1) * BLK] ** 2).mean(0) for k in range(nb)]), w=w,
                 names=np.array(names), T=T); print(d, T, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "year": acc(int(sys.argv[3]), int(sys.argv[4]), sys.argv[2])
    else: acc(int(sys.argv[2]), int(sys.argv[3]))
