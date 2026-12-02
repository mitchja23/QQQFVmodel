"""Check the order-book mids (book/) against CRSP daily stock data (consolidated, independent of ITCH).

Usage: python crsp_check.py <crsp_file.csv[.gz|.zip]> <derived_root> <out_dir>

Prices: our columns are integers in 1e-4 dollars; CRSP prices are raw (not split-adjusted)
dollars, so no adjustment is needed to compare them day by day.

Checks, per symbol-day (regular hours only):
  close : our last 1-second quote at 16:00:00 against CRSP's official close and closing bid/ask
  range : the highest and lowest mid of the day against CRSP's consolidated high and low
  qqq   : QQQ's Nasdaq opening and closing cross prices (trade tape) against CRSP open and close
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

crsp_path, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
CLOSE_NS = 57_600 * 10**9
PX = 1e4

c = pd.read_csv(crsp_path)
c.columns = [x.lower() for x in c.columns]
c["date"] = pd.to_datetime(c["dlycaldt"]).dt.strftime("%Y-%m-%d")
for k in ["dlyopen", "dlyhigh", "dlylow", "dlyclose", "dlybid", "dlyask"]:
    c[k] = pd.to_numeric(c[k], errors="coerce").abs()
c = c.drop_duplicates(["permno", "date"])
dup = c.duplicated(["ticker", "date"], keep=False)
if dup.any():
    print(f"warning: {dup.sum()} CRSP rows share a ticker and date; keeping the larger volume")
    c = c.sort_values("dlyvol").drop_duplicates(["ticker", "date"], keep="last")
c = c.set_index(["date", "ticker"])
print(f"CRSP: {len(c)} rows, {c.index.get_level_values(0).nunique()} dates, "
      f"{c.index.get_level_values(1).nunique()} tickers")

rows, qqq = [], []
files = sorted(glob.glob(os.path.join(root, "mids_1s", "*.mids_1s.parquet")))
for f in files:
    m = pd.read_parquet(f, columns=["date", "symbol", "ts_ns", "bid_px", "ask_px", "mid_px", "trading_state"])
    date = pd.Timestamp(m["date"].iloc[0]).strftime("%Y-%m-%d")
    man = json.load(open(os.path.join(root, "book", os.path.basename(f).replace(".mids_1s.parquet", ".book.json"))))
    ends = [e["timestamp_ns"] for e in man["system_events"] if e["code"] == "M"]
    close_ns = (ends[0] // 10**9) * 10**9 if ends else CLOSE_NS  # end-of-market message (13:00 on early-close days)
    t = m[(m.trading_state == "T") & (m.ts_ns <= close_ns)]
    g = t.groupby("symbol")
    hi, lo = g.mid_px.max(), g.mid_px.min()
    bid_hi, ask_lo = g.bid_px.max(), g.ask_px.min()
    last = m[m.ts_ns == close_ns].set_index("symbol")
    for sym in last.index:
        key = (date, sym)
        r = {"date": date, "symbol": sym, "in_crsp": key in c.index, "session_close_s": close_ns // 10**9}
        if r["in_crsp"]:
            x = c.loc[key]
            b, a, mid = last.at[sym, "bid_px"] / PX, last.at[sym, "ask_px"] / PX, last.at[sym, "mid_px"] / PX
            r.update(
                crsp_close=x.dlyclose, crsp_high=x.dlyhigh, crsp_low=x.dlylow,
                crsp_bid=x.dlybid, crsp_ask=x.dlyask,
                our_bid=b, our_ask=a, our_mid=mid,
                close_vs_mid_bp=(x.dlyclose / mid - 1) * 1e4 if mid else np.nan,
                close_in_quote=(b - 0.01 <= x.dlyclose <= a + 0.01) if mid else False,
                crsp_mid_vs_our_mid_bp=((x.dlybid + x.dlyask) / 2 / mid - 1) * 1e4 if mid else np.nan,
                our_hi=hi.get(sym, np.nan) / PX, our_lo=lo.get(sym, np.nan) / PX,
            )
            r["hi_excess_bp"] = (r["our_hi"] / x.dlyhigh - 1) * 1e4
            r["lo_excess_bp"] = (1 - r["our_lo"] / x.dlylow) * 1e4
            # stronger test: a Nasdaq bid above the day's highest trade (or ask below the lowest)
            r["bid_above_high_bp"] = (bid_hi.get(sym, np.nan) / PX / x.dlyhigh - 1) * 1e4
            r["ask_below_low_bp"] = (1 - ask_lo.get(sym, np.nan) / PX / x.dlylow) * 1e4
        rows.append(r)

    tf = os.path.join(root, "trades", os.path.basename(f).replace("mids_1s", "trades"))
    tr = pd.read_parquet(tf, columns=["symbol", "msg_type", "cross_type", "price", "shares"])
    q = tr[(tr.symbol == "QQQ") & (tr.msg_type == "Q")]
    if (date, "QQQ") in c.index:
        x = c.loc[(date, "QQQ")]
        for ct, ref in [("O", x.dlyopen), ("C", x.dlyclose)]:
            p = q[q.cross_type == ct].price
            qqq.append({"date": date, "cross": ct, "ours": p.iloc[-1] / PX if len(p) else np.nan,
                        "crsp": ref, "n_cross_msgs": len(p)})

d = pd.DataFrame(rows)
qd = pd.DataFrame(qqq)
d.to_csv(os.path.join(out, "wp2_crsp_check.csv"), index=False)
qd.to_csv(os.path.join(out, "wp2_crsp_qqq_cross.csv"), index=False)

ok = d[d.in_crsp & d.our_mid.notna()]
print(f"\n{len(files)} days, {len(d)} symbol-days, {len(ok)} matched to CRSP; unmatched: "
      f"{sorted(d.loc[~d.in_crsp, 'symbol'].unique())}")
crsp_dates = set(c.index.get_level_values(0))
ours = set(d.date)
print(f"CRSP 2022 trading days we lack: {sorted(x for x in crsp_dates - ours if x < '2023')}")

print("\nCLOSE: our 16:00:00 Nasdaq mid vs CRSP official close")
a = ok.close_vs_mid_bp.abs()
print(f"  |diff| median {a.median():.2f} bp, 95th pct {a.quantile(.95):.2f} bp, 99th {a.quantile(.99):.2f} bp, max {a.max():.1f} bp")
print(f"  close within our 16:00 bid/ask (+/- 1 cent): {ok.close_in_quote.mean():.3%}")
a = ok.crsp_mid_vs_our_mid_bp.abs()
print(f"  CRSP closing bid/ask midpoint vs our mid: median {a.median():.2f} bp, 99th {a.quantile(.99):.2f} bp")
print("  worst 8:")
print(ok.reindex(ok.close_vs_mid_bp.abs().sort_values(ascending=False).index)
      .head(8)[["date", "symbol", "our_bid", "our_ask", "crsp_close", "close_vs_mid_bp"]].to_string(index=False))

print("\nRANGE: our regular-hours mid range vs CRSP consolidated high/low (positive = our mid outside)")
for k in ["hi_excess_bp", "lo_excess_bp"]:
    v = ok[k]
    print(f"  {k}: outside on {(v > 0).mean():.2%} of symbol-days; >5 bp {(v > 5).mean():.2%}; "
          f">20 bp {(v > 20).mean():.3%}; max {v.max():.1f} bp")
print("  (a mid outside the range is expected when the quote is very wide, e.g. at 09:30:01 before a stock's book fills)")
print("QUOTE vs RANGE: our best bid above CRSP high, or best ask below CRSP low (should not happen)")
for k in ["bid_above_high_bp", "ask_below_low_bp"]:
    v = ok[k]
    print(f"  {k}: >0 on {(v > 0).mean():.2%} of symbol-days; >5 bp {(v > 5).mean():.2%}; "
          f">20 bp {(v > 20).mean():.3%}; max {v.max():.1f} bp")
w = ok.assign(worst=ok[["bid_above_high_bp", "ask_below_low_bp"]].max(axis=1)).sort_values("worst", ascending=False)
print(w.head(8)[["date", "symbol", "crsp_low", "crsp_high", "our_lo", "our_hi", "worst"]].to_string(index=False))
early = sorted(d.loc[d.session_close_s != CLOSE_NS // 10**9, "date"].unique())
print(f"early-close days (session end from the M message): {early}")

print("\nQQQ crosses vs CRSP (exact match expected for the close)")
for ct in ["O", "C"]:
    s = qd[qd.cross == ct]
    diff = (s.ours - s.crsp).abs()
    print(f"  {ct}: {len(s)} days, exact {(diff < 1e-6).mean():.1%}, within 1 cent {(diff <= 0.01 + 1e-9).mean():.1%}, "
          f"max diff ${diff.max():.4f}, missing cross {s.ours.isna().sum()}")
