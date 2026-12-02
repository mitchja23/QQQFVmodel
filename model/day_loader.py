"""Shared loader: the holdings reference and one day of 100 ms mids for QQQ and every holding.

Ref holds a year's daily holdings and index weights (derived/basket, from basket/) and each stock's prior CRSP close,
split-adjusted. The model and filter code use Ref; basket/series.py also uses load_day.
load_day reads the 100 ms quote panel (derived/panel_100ms) and fills gaps as basket.py does: carry the last valid mid
forward, and before a holding's first valid quote use its prior close, else its first valid mid. It checks the basket
value it rebuilds against derived/basket.
Window: 09:35:00 to 5 minutes before the session close, both ends included.
"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

NS = 10**9
STEP_NS = 100_000_000
T0_NS = 34_500 * NS


def stem(date):
    """File stem of a day's derived files, e.g. 2022-01-03 -> S010322-v50."""
    return f"S{date[5:7]}{date[8:10]}{date[2:4]}-v50"


class Ref:
    """Holdings, weights and CRSP prior closes, loaded once per process."""

    def __init__(self, derived, crsp_csv, year="2022"):
        self.derived, self.year = derived, str(year)
        b = os.path.join(derived, "basket")
        self.H = pd.read_csv(os.path.join(b, f"qqq_holdings_by_date_{self.year}.csv"))
        self.W = pd.read_csv(os.path.join(b, f"weights_{self.year}.csv"))
        c = pd.read_csv(crsp_csv, usecols=["PERMNO", "DlyCalDt", "DlyClose", "DlyCumFacPr"])
        c.columns = [x.lower() for x in c.columns]
        c = c.drop_duplicates(["permno", "dlycaldt"]).sort_values(["permno", "dlycaldt"])
        prev = c.groupby("permno").dlyclose.shift()
        prev_f = c.groupby("permno").dlycumfacpr.shift()
        c["prev_close_adj"] = prev * c.dlycumfacpr / prev_f
        self.prev = c.set_index(["dlycaldt", "permno"]).prev_close_adj
        self.dates = sorted(self.H.date.unique())
        # one display label per permno: the last ticker it had in that year (FB -> META)
        self.label = self.H.sort_values("date").groupby("permno").symbol.last().to_dict()


def _dict_col(t, name):
    """Dictionary-encoded string column -> numpy array of str, without a slow per-row to_pylist."""
    col = t.column(name).combine_chunks()
    if hasattr(col, "indices"):
        return np.asarray(col.dictionary.to_pylist(), dtype=object)[col.indices.to_numpy()]
    return np.asarray(col.to_pylist(), dtype=object)


def load_day(ref, date, full_day=False):
    """full_day=False: the analysis window only. full_day=True: the whole 09:30-16:00 grid, plus a boolean
    'win' marking the analysis window (used by basket/series.py)."""
    h = ref.H[ref.H.date == date].reset_index(drop=True)
    w = ref.W[ref.W.date == date].set_index("symbol").weight
    syms = ["QQQ"] + h.symbol.tolist()
    path = os.path.join(ref.derived, "panel_100ms", f"{stem(date)}.panel_100ms.parquet")
    close = int(pq.read_metadata(path).metadata[b"session_close_ns"])
    t = pq.read_table(path, columns=["symbol", "ts_ns", "bid_px", "ask_px", "trading_state"],
                      filters=[("symbol", "in", syms)])
    sym = _dict_col(t, "symbol")
    ts = t.column("ts_ns").to_numpy()
    bid = t.column("bid_px").to_numpy().astype(float)  # nulls become NaN
    ask = t.column("ask_px").to_numpy().astype(float)
    st = _dict_col(t, "trading_state")
    mid = (bid + ask) / 2e4
    mid[st != "T"] = np.nan
    n_grid = 234_000
    order = {s: k for k, s in enumerate(syms)}
    M = np.full((n_grid, len(syms)), np.nan)
    bounds = np.flatnonzero(np.r_[True, sym[1:] != sym[:-1], True])
    grid = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        assert b - a == n_grid, f"{date} {sym[a]}: {b - a} rows"
        if grid is None:
            grid = ts[a:b]
        assert (ts[a:b] == grid).all()
        M[:, order[sym[a]]] = mid[a:b]
    seen = {sym[a] for a in bounds[:-1]}
    assert grid is not None and seen == set(syms), f"{date}: a symbol has no rows: {sorted(set(syms) - seen)}"
    # a holding with rows but no trading-state-T quote all day (e.g. BIIB halted for the whole of 2023-06-09) is valued at its
    # prior close all day, as basket.py does; QQQ itself, or a holding without a prior close, still fails
    dead = [s for s in syms if np.isnan(M[:, order[s]]).all()]
    for s in dead:
        pm = h.permno[h.symbol == s]
        assert s != "QQQ" and len(pm) and np.isfinite(ref.prev.get((date, pm.iloc[0]), np.nan)), f"{date}: {s} has no valid quote all day and no prior close"
        print(f"{date}: {s} has no trading-state-T quote all day; valued at its prior close", flush=True)
    # fill as basket.py: ffill, prior close before first quote, then bfill
    df = pd.DataFrame(M, columns=syms).ffill()
    for k, r in h.iterrows():
        v = ref.prev.get((date, r.permno), np.nan)
        if np.isfinite(v):
            df[r.symbol] = df[r.symbol].fillna(v)
    df = df.bfill()
    win = (grid >= T0_NS) & (grid <= close - 300 * NS)
    keep = np.ones_like(win) if full_day else win
    X = df.values[keep]
    # cross-check with basket.py's file
    bk = pq.read_table(os.path.join(ref.derived, "basket", f"{stem(date)}.basket.parquet"),
                       columns=["ts_ns", "qqq_mid", "basket_value"]).to_pandas()
    if not full_day:
        bk = bk[(bk.ts_ns >= T0_NS) & (bk.ts_ns <= close - 300 * NS)]
    assert (bk.ts_ns.values == grid[keep]).all()
    B = X[:, 1:] @ h.shares.values
    rel = np.max(np.abs(B / bk.basket_value.values - 1))
    assert rel < 1e-9 and np.allclose(X[:, 0], bk.qqq_mid.values, rtol=0, atol=1e-9), f"{date}: basket mismatch {rel}"
    return {
        "date": date, "close_ns": close, "ts": grid[keep], "win": win[keep],
        "logq": np.log(bk.qqq_mid.values), "logb": np.log(bk.basket_value.values),
        "logp": np.log(X[:, 1:]),  # holdings, in h order
        "symbols": h.symbol.tolist(), "permnos": h.permno.values,
        "weights": w.reindex(h.symbol).values, "shares": h.shares.values,
    }
