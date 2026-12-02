"""Summarise the order-book build: one row per day from each day's derived/book/<stem>.book.json manifest.

Usage: python summarize_days.py <derived_root> <out_dir>
Writes <out_dir>/wp2_daily_summary.csv (build version, problems, row counts, QQQ's spread, locked or crossed quotes,
halts) and wp2_halts.csv (trading-state changes during regular hours), and prints a short report.
"""
import glob
import json
import os
import sys

import pandas as pd

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
OPEN, CLOSE = 34_200 * 10**9, 57_600 * 10**9

rows, halts = [], []
for p in sorted(glob.glob(os.path.join(root, "book", "*.book.json"))):
    m = json.load(open(p))
    syms = {s["symbol"]: s for s in m["symbols"]}
    lc = {k: s["rth_any"]["frac_locked"] + s["rth_any"]["frac_crossed"] for k, s in syms.items()}
    rl_lc = {k: s["rth_round_lot"]["frac_locked"] + s["rth_round_lot"]["frac_crossed"] for k, s in syms.items()}
    worst = max(lc, key=lc.get)
    q = syms.get("QQQ", {})
    qa = q.get("rth_any", {})
    qr = q.get("rth_round_lot", {})
    close = m.get("session_close_ns") or CLOSE  # 13:00 on early-close days (itch-book >= 0.2.0)
    for h in m["halts"]:
        if OPEN <= h["timestamp_ns"] < close:
            halts.append({"date": m["date"], **h})
    rows.append({
        "date": m["date"],
        "git": m["git"],
        "version": m["version"],
        "session_close_et": m.get("session_close_et") or "16:00:00 (assumed)",
        "early_close": m.get("early_close", False),
        "problems": "; ".join(m["problems"]),
        "n_symbols": len(syms),
        "panel_rows_ok": all(s["mids_rows"] == 23_400 for s in syms.values()),
        "bbo_rows": m["outputs"]["bbo"]["rows"],
        "bbo_mb": m["outputs"]["bbo"]["bytes"] / 1e6,
        "trades_rows": m["outputs"]["trades"]["rows"],
        "elapsed_s": m["elapsed_s"],
        "qqq_median_spread_c": (qa.get("median_spread_px") or 0) / 100,
        "qqq_frac_one_cent": qa.get("frac_spread_one_cent"),
        "qqq_mean_spread_c": qa.get("mean_spread_px", 0) / 100,
        "qqq_rl_median_spread_c": (qr.get("median_spread_px") or 0) / 100,
        "qqq_frac_not_trading": qa.get("frac_not_trading"),
        "max_locked_crossed_frac": lc[worst],
        "max_locked_crossed_sym": worst,
        "max_rl_locked_crossed_frac": max(rl_lc.values()),
        "symbols_with_locked_crossed": sum(v > 0 for v in lc.values()),
        "max_one_sided_frac": max(s["rth_any"]["frac_one_sided"] + s["rth_any"]["frac_empty"] for s in syms.values()),
        "mids_null_while_trading": sum(s["mids_null_while_trading"] for s in syms.values()),
        "odd_mids": sum(s["odd_mids"] for s in syms.values()),
        "rth_halt_events": sum(1 for h in m["halts"] if OPEN <= h["timestamp_ns"] < close),
    })

d = pd.DataFrame(rows)
d.to_csv(os.path.join(out, "wp2_daily_summary.csv"), index=False)
pd.DataFrame(halts).to_csv(os.path.join(out, "wp2_halts.csv"), index=False)

print(f"{len(d)} days, {d.date.min()} .. {d.date.max()}")
print(f"days with problems: {(d.problems != '').sum()}")
print(d.loc[d.problems != "", ["date", "problems"]].to_string(index=False))
print(f"panel rows exactly 23,400 for every symbol-day: {d.panel_rows_ok.all()}")
print(f"versions: {d.version.value_counts().to_dict()}; early-close days: {d.loc[d.early_close, 'date'].tolist()}")
old = d[d.version == "0.1.0"]
if len(old):
    print(f"  {len(old)} days built by 0.1.0 assume a 16:00 close; valid unless the day closed early")
print(f"locked/crossed (state T, RTH): max over all symbol-days {d.max_locked_crossed_frac.max():.2e}, "
      f"days with any {(d.symbols_with_locked_crossed > 0).sum()}")
print(f"QQQ median spread (cents) by day: {d.qqq_median_spread_c.value_counts().sort_index().to_dict()}")
print(f"QQQ share of time at 1 cent: median {d.qqq_frac_one_cent.median():.3f}, "
      f"min {d.qqq_frac_one_cent.min():.3f}, max {d.qqq_frac_one_cent.max():.3f}")
print(f"RTH trading-state changes: {len(halts)} on {d[d.rth_halt_events > 0].shape[0]} days")
print(f"BBO total {d.bbo_mb.sum() / 1e3:.1f} GB; mean {d.elapsed_s.mean():.0f} s/day")
