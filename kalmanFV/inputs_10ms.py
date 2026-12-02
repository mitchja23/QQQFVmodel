r"""The filter's input: one day's 17 log mids (QQQ, the 15 named series, REST) on the 10 ms grid, as price levels.

Built exactly as moments_10ms.returns builds the moments (same series and fill rule), but as levels from 09:30:00, so
the filter has five minutes to settle before scoring starts at 09:35 (index I0), and up to 5 minutes before the close.
It also returns which series are trading at each step: a single stock by the trading state of its latest quote,
ALPHABET only if both GOOG and GOOGL are, REST always, QQQ by its own state.
Run directly (python inputs_10ms.py <date>), it checks that its returns from 09:35 reproduce that day's moments file.
"""
import json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from day_loader import Ref
ROOT = r"G:\580Project\derived"; CRSP = r"D:\580Project\crspData.csv"; NS = 10**9; STEP = 10_000_000
UNIV = r"G:\580Project\derived\series\universes.csv"; START = 34_200; I0 = (34_500 - START) * 100


def stem(d):
    """File stem of a day's derived files, e.g. 2023-01-03 -> S010323-v50."""
    return f"S{d[5:7]}{d[8:10]}{d[2:4]}-v50"


def levels(ref, d):
    """Y (T x 17, log mid x 1e4), mask (T x 17), weights (16,), names (16,), grid (ns)."""
    close = json.load(open(os.path.join(ROOT, "book", stem(d) + ".book.json"))).get("session_close_ns") or 57_600 * NS
    grid = np.arange(START * NS, close - 300 * NS + 1, STEP, dtype=np.int64); n = len(grid)
    h = ref.H[ref.H.date == d].reset_index(drop=True); w = ref.W[ref.W.date == d].set_index("symbol").weight
    pf = pq.ParquetFile(os.path.join(ROOT, "bbo", stem(d) + ".bbo.parquet")); want = set(["QQQ"] + h.symbol.tolist()); parts = {}
    for g in range(pf.metadata.num_row_groups):
        st_ = pf.metadata.row_group(g).column(1).statistics
        if st_ is not None and st_.has_min_max and st_.min == st_.max and st_.min not in want: continue
        t = pf.read_row_group(g, columns=["symbol", "ts_ns", "bid_px", "ask_px", "trading_state"]); sy = np.asarray(t.column("symbol").to_pylist(), dtype=object)
        cut = np.flatnonzero(np.r_[True, sy[1:] != sy[:-1], True]); T_ = t.column("ts_ns").to_numpy(); st = np.asarray(t.column("trading_state").to_pylist(), dtype=object) == "T"
        bd, ak = (t.column(c).to_numpy(zero_copy_only=False).astype(float) for c in ("bid_px", "ask_px"))
        for a, b in zip(cut[:-1], cut[1:]):
            if sy[a] in want: parts.setdefault(sy[a], []).append((T_[a:b], bd[a:b], ak[a:b], st[a:b]))
    mids, live = {}, {}
    for s in want:
        assert s in parts, (d, s); ts, bid, ask, st = (np.concatenate(z) for z in zip(*parts[s])); assert (np.diff(ts) >= 0).all(), (d, s)
        j = np.searchsorted(ts, grid, side="right") - 1; live[s] = (j >= 0) & st[np.maximum(j, 0)]          # state of the latest record
        ok = st & np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > 0); ts2, mid = ts[ok], (bid[ok] + ask[ok]) / 2e4
        i = np.searchsorted(ts2, grid, side="right") - 1; m = np.full(n, np.nan); good = i >= 0; m[good] = mid[i[good]]
        if not good.all():
            v = np.nan if s == "QQQ" else ref.prev.get((d, int(h.permno[h.symbol == s].iloc[0])), np.nan)
            m[~good] = v if np.isfinite(v) else mid[0]
        mids[s] = m
    X = np.column_stack([mids[s] for s in h.symbol]) * h.shares.values
    uu = pd.read_csv(UNIV); uu = uu[uu.universe == "u15"]; perm = h.permno.values.astype(int); used = np.zeros(len(perm), bool)
    cols, masks, names, ws = [np.log(mids["QQQ"])], [live["QQQ"]], [], []
    for _, r in uu.iterrows():
        m = np.isin(perm, [int(p) for p in str(r.permnos).split()]); assert m.any() and not (m & used).any(); used |= m
        cols.append(np.log(X[:, m].sum(1))); masks.append(np.all([live[s] for s in h.symbol[m]], axis=0)); names.append(r.series); ws.append(w.reindex(h.symbol).values[m].sum())
    cols.append(np.log(X[:, ~used].sum(1))); masks.append(np.ones(n, bool)); names.append("REST"); ws.append(w.reindex(h.symbol).values[~used].sum()); ws = np.array(ws); assert abs(ws.sum() - 1) < 1e-9
    Y = np.column_stack(cols) * 1e4; assert np.isfinite(Y).all()
    return Y, np.column_stack(masks), ws / ws.sum(), names, grid


if __name__ == "__main__":                                    # check against the moments file: the returns from 09:35 must give the same G[., ., 0]
    d = sys.argv[1]; ref = Ref(ROOT, CRSP, d[:4]); Y, mask, w, names, grid = levels(ref, d)
    z = np.load(os.path.join(ROOT, "wp7", "fine", d + ".npz")); r = np.diff(Y[I0:], axis=0); r = r - r.mean(0)
    print(d, Y.shape, "names match", list(z["names"]) == names, "T", len(r), int(z["T"]), "weights", np.abs(w - z["w"]).max(),
          "max rel diff of lag-0 cov", float(np.abs(r.T @ r / len(r) - z["G"][:, :, 0]).max() / np.abs(z["G"][:, :, 0]).max()), "steps not trading", (~mask).sum(0).tolist())
