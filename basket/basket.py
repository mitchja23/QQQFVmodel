"""Basket step 3 of 4: basket value, index weights, offset c and the QQQ-basket gap m_t at the 100 ms step.

Usage: python basket.py <derived_root> <holdings_csv> <crsp_csv> [--dates YYYY-MM-DD ...]

Per day (from derived/panel_100ms and the holdings table):
  B_t   = sum_i n_i * mid_i,t          dollar value of QQQ's stock holdings (n_i = shares held that day)
  x_t   = log(QQQ mid_t) - log(B_t)
  c     = median of x_t over 09:35 to 5 min before the session close (one constant per day: it absorbs
          QQQ's share count, cash and accrued fees, which do not move intraday)
  m_t   = x_t - c                      the mispricing, in basis points
  w_i   = n_i * P_i / sum_j n_j * P_j  with P the prior CRSP close, split-adjusted to the day
          (Jan 3, 2022, whose prior close is outside the CRSP extract, uses the 09:35 mids; Jan 3, 2023 uses Dec 30, 2022)
A side that is empty, or a symbol not trading, carries its last valid mid forward; before its first valid
quote of the day a holding is valued at its prior close (as the index does for halted names). n_stale counts
the holdings without a live two-sided quote at each time (e.g. REGN halted 09:30-09:50 on 2022-09-08).
Outputs: derived/basket/<stem>.basket.parquet (ts_ns, qqq_mid, basket_value, x, m_bp, in_session)
         derived/basket/weights_<year>.csv and derived/basket/basket_days_<year>.csv (one row per day)
Only the days in the holdings table are built (one calendar year per holdings file, e.g.
qqq_holdings_by_date_2023.csv); <year> is that year.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

NS = 10**9
root, hold_csv, crsp_csv = sys.argv[1:4]
dates = [a for a in sys.argv[4:] if a[:2] == "20"]
out = os.path.join(root, "basket")
os.makedirs(out, exist_ok=True)

H = pd.read_csv(hold_csv)
YEAR = H.date.str[:4].unique()
assert len(YEAR) == 1, YEAR
YEAR = YEAR[0]
c = pd.read_csv(crsp_csv)
c.columns = [x.lower() for x in c.columns]
c = c.drop_duplicates(["permno", "dlycaldt"]).sort_values(["permno", "dlycaldt"])
c["prev_close"] = c.groupby("permno").dlyclose.shift()
c["prev_f"] = c.groupby("permno").dlycumfacpr.shift()
c["prev_close_adj"] = c.prev_close * c.dlycumfacpr / c.prev_f  # prior close in today's share units
crsp = c.set_index(["dlycaldt", "permno"])
qqq_perm = int(c[c.ticker == "QQQ"].permno.iloc[0])


def day(date):
    """Build one day: the basket value and gap on the 100 ms grid, and that day's index weights."""
    path = glob.glob(os.path.join(root, "panel_100ms", f"S{date[5:7]}{date[8:10]}{date[2:4]}-v*.panel_100ms.parquet"))
    assert len(path) == 1, (date, path)  # any ITCH version suffix
    path = path[0]
    stem = os.path.basename(path).replace(".panel_100ms.parquet", "")
    md = pq.read_metadata(path).metadata
    close = int(md[b"session_close_ns"])
    h = H[H.date == date]
    syms = ["QQQ"] + h.symbol.tolist()
    p = pq.read_table(path, filters=[("symbol", "in", syms)]).to_pandas()
    p["symbol"] = p.symbol.astype(str)
    p["mid"] = (p.bid_px + p.ask_px) / 2e4
    p.loc[p.trading_state != "T", "mid"] = np.nan
    raw = p.pivot(index="ts_ns", columns="symbol", values="mid")
    missing = sorted(set(syms) - set(raw.columns))
    assert not missing, f"{date}: no panel rows for {missing}"
    n = h.set_index("symbol").shares
    assert n.notna().all(), f"{date}: holdings with no share count: {list(n[n.isna()].index)}"
    ts = raw.index.values
    win = (ts >= 34_500 * NS) & (ts <= close - 300 * NS)
    # prior close (split-adjusted) per holding; Jan 3, 2022 has none in the extract
    prev = {r.symbol: crsp.at[(date, r.permno), "prev_close_adj"] if (date, r.permno) in crsp.index else np.nan
            for _, r in h.iterrows()}
    # a holding that is halted or not yet open is valued at its last price: the prior close until its first
    # valid quote (as the index does), else its first valid mid of the day
    mid = raw.ffill()
    for s, v in prev.items():
        if np.isfinite(v):
            mid[s] = mid[s].fillna(v)
    mid = mid.bfill()
    n_stale = raw[n.index].isna().sum(axis=1).values  # holdings without a live two-sided quote at t
    open_mid = mid[win].iloc[0]
    b = (mid[n.index] * n).sum(axis=1, min_count=len(n))
    q = mid["QQQ"]
    x = np.log(q) - np.log(b)
    cday = float(np.nanmedian(x[win]))
    m_bp = (x - cday) * 1e4
    insess = ts <= close
    tab = pa.table({"ts_ns": ts, "qqq_mid": q.values, "basket_value": b.values, "x": x.values,
                    "m_bp": m_bp.values, "in_session": insess, "n_stale": n_stale.astype(np.int16)})
    tab = tab.replace_schema_metadata({"date": date, "c": repr(cday), "session_close_ns": str(close),
                                       "m": "m_bp = (log QQQ mid - log basket value - c) * 1e4; c = median over 09:35..close-5min"})
    pq.write_table(tab, os.path.join(out, f"{stem}.basket.parquet"), compression="zstd")

    # weights frozen for the day, from the prior close (split-adjusted)
    pc = pd.Series({s: v if np.isfinite(v) else open_mid[s] for s, v in prev.items()})
    val = n * pc[n.index]
    w = val / val.sum()
    wrows = pd.DataFrame({"date": date, "symbol": w.index, "weight": w.values, "shares": n.values,
                          "price_for_weight": pc[n.index].values,
                          "price_source": ["open_mid" if not np.isfinite(crsp.at[(date, pm), "prev_close_adj"]) else "prev_close"
                                           for pm in h.permno]})
    mw = m_bp[win]
    shr = crsp.at[(date, qqq_perm), "shrout"] * 1000 if (date, qqq_perm) in crsp.index else np.nan
    drow = {"date": date, "c": cday, "implied_qqq_shares": float(np.exp(-cday)), "crsp_qqq_shares": shr,
            "m_std_bp": float(mw.std()), "m_mad_bp": float((mw - mw.median()).abs().median()),
            "m_p01_bp": float(mw.quantile(0.01)), "m_p99_bp": float(mw.quantile(0.99)),
            "frac_abs_m_lt_5bp": float((mw.abs() < 5).mean()),
            "m_first_hour_mean_bp": float(mw[ts[win] < 37_800 * NS].mean()),
            "m_last_hour_mean_bp": float(mw[ts[win] > close - 3900 * NS].mean()),
            "n_holdings": len(n), "close_et_s": close // NS,
            "frac_time_any_stale": float((n_stale[win] > 0).mean())}
    assert np.isfinite(mw).all(), f"{date}: m has gaps inside the window"
    # AR(1) of m at 1 s (every 10th point): half-life of a dislocation
    m1 = mw.values[::10]
    phi = float(np.corrcoef(m1[:-1], m1[1:])[0, 1])
    drow["m_ar1_1s"] = phi
    drow["m_halflife_s"] = float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.nan
    return drow, wrows


panels = sorted(glob.glob(os.path.join(root, "panel_100ms", "*.panel_100ms.parquet")))
all_dates = [f"20{os.path.basename(p)[5:7]}-{os.path.basename(p)[1:3]}-{os.path.basename(p)[3:5]}" for p in panels]
todo = [d for d in sorted(all_dates) if d in set(H.date) and (not dates or d in dates)]
assert set(todo) == set(H.date) or dates, f"holdings days without a panel: {sorted(set(H.date) - set(todo))[:5]}"
D, W = [], []
for k, d in enumerate(todo, 1):
    r, w = day(d)
    D.append(r)
    W.append(w)
    print(f"[{k}/{len(todo)}] {d}: c={r['c']:.5f}  m std {r['m_std_bp']:.2f} bp, 1-99% [{r['m_p01_bp']:.1f}, {r['m_p99_bp']:.1f}] bp, "
          f"half-life {r['m_halflife_s']:.1f} s, implied shares {r['implied_qqq_shares'] / 1e6:.1f}M vs CRSP {r['crsp_qqq_shares'] / 1e6:.1f}M", flush=True)
if not dates:
    pd.DataFrame(D).to_csv(os.path.join(out, f"basket_days_{YEAR}.csv"), index=False)
    pd.concat(W).to_csv(os.path.join(out, f"weights_{YEAR}.csv"), index=False)
else:
    print(pd.concat(W).sort_values("weight", ascending=False).head(12).to_string(index=False))
