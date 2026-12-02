"""Basket step 2 of 4: a 100 ms quote panel from the event-level best bid and offer (derived/bbo, written by book/).

Usage: python panel_100ms.py <derived_root> [--dates YYYY-MM-DD ...] [--force]

For each day with derived/bbo/<stem>.bbo.parquet, writes derived/panel_100ms/<stem>.panel_100ms.parquet:
  one row per symbol per grid time ts = 09:30:00.1, 09:30:00.2, ..., 16:00:00 (234,000 per symbol),
  holding the BBO after every event with timestamp <= ts (previous tick, carried forward).
Columns: date, symbol, ts_ns, bid_px, ask_px (int64, 1e-4 USD, null if that side is empty),
         trading_state. Mid = (bid + ask) / 2 is left to the reader.
Like the 1-second panel, the grid always runs to 16:00; rows after the day's session_close_ns
(metadata, from the order-book manifest) are after the close and must be dropped.
Resumable: a day is skipped if its output exists and records the same BBO file size; written via .partial.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "0.1.0"
NS = 10**9
STEP = 100_000_000
GRID = np.arange(34_200 * NS + STEP, 57_600 * NS + 1, STEP, dtype=np.int64)  # 234,000 points

root = sys.argv[1]
args = sys.argv[2:]
force = "--force" in args
dates = [a for a in args if a[:2] == "20"]
out_dir = os.path.join(root, "panel_100ms")
os.makedirs(out_dir, exist_ok=True)


def stem_date(stem):
    """Date of a file stem, e.g. S010322-v50 -> 2022-01-03."""
    return f"20{stem[5:7]}-{stem[1:3]}-{stem[3:5]}"


def build(bbo_path):
    """Write the 100 ms panel of one day's BBO file (skipped if it is already up to date)."""
    stem = os.path.basename(bbo_path).replace(".bbo.parquet", "")
    date = stem_date(stem)
    out = os.path.join(out_dir, f"{stem}.panel_100ms.parquet")
    size = os.path.getsize(bbo_path)
    if not force and os.path.exists(out):
        md = pq.read_metadata(out).metadata or {}
        if md.get(b"bbo_size") == str(size).encode() and md.get(b"version") == VERSION.encode():
            return None
    man = json.load(open(os.path.join(root, "book", f"{stem}.book.json")))
    t0 = time.time()
    t = pq.read_table(bbo_path, columns=["date", "symbol", "ts_ns", "bid_px", "ask_px", "trading_state"])
    sym = t.column("symbol").to_numpy()
    ts = t.column("ts_ns").to_numpy()
    bid = t.column("bid_px").to_numpy(zero_copy_only=False)  # float with NaN for nulls
    ask = t.column("ask_px").to_numpy(zero_copy_only=False)
    st = t.column("trading_state").to_numpy(zero_copy_only=False)
    # rows are grouped by symbol and time-ordered within a symbol (one row group per symbol)
    bounds = np.flatnonzero(np.r_[True, sym[1:] != sym[:-1], True])
    names, cols = [], {"ts_ns": [], "bid_px": [], "ask_px": [], "trading_state": []}
    for a, b in zip(bounds[:-1], bounds[1:]):
        s_ts = ts[a:b]
        assert (np.diff(s_ts) >= 0).all(), f"{stem} {sym[a]}: BBO not time-ordered"
        i = np.searchsorted(s_ts, GRID, side="right") - 1  # >= 0: every symbol has a 09:30:00 snapshot
        assert i.min() >= 0, f"{stem} {sym[a]}: no quote at or before the first grid point"
        names.append(sym[a])
        cols["ts_ns"].append(GRID)
        cols["bid_px"].append(bid[a:b][i])
        cols["ask_px"].append(ask[a:b][i])
        cols["trading_state"].append(st[a:b][i])
    n = len(GRID)
    to_int = lambda v: pa.array(v, mask=np.isnan(v)).cast(pa.int64())
    tab = pa.table({
        "date": pa.array(np.full(n * len(names), np.datetime64(date, "D"))).cast(pa.date32()),
        "symbol": pa.array(np.repeat(np.array(names, dtype=object), n)).dictionary_encode(),
        "ts_ns": pa.array(np.concatenate(cols["ts_ns"])),
        "bid_px": to_int(np.concatenate(cols["bid_px"]).astype(float)),
        "ask_px": to_int(np.concatenate(cols["ask_px"]).astype(float)),
        "trading_state": pa.array(np.concatenate(cols["trading_state"])).dictionary_encode(),
    })
    meta = {"tool": "panel_100ms.py", "version": VERSION, "date": date, "input": bbo_path, "bbo_size": str(size),
            "grid": "09:30:00.1 .. 16:00:00 step 100 ms, previous tick (state after all events with ts <= grid time)",
            "prices": "int64, 1e-4 USD, raw (not split-adjusted); null = empty side",
            "session_close_ns": str(man.get("session_close_ns") or 57_600 * NS),
            "bbo_tool_version": man["version"]}
    tab = tab.replace_schema_metadata(meta)
    part = out + ".partial"
    pq.write_table(tab, part, compression="zstd", row_group_size=n,
                   use_dictionary=["symbol", "trading_state"],
                   column_encoding={"ts_ns": "DELTA_BINARY_PACKED", "bid_px": "DELTA_BINARY_PACKED", "ask_px": "DELTA_BINARY_PACKED"})
    os.replace(part, out)
    return date, len(names), tab.num_rows, os.path.getsize(out) / 1e6, time.time() - t0


files = sorted(glob.glob(os.path.join(root, "bbo", "*.bbo.parquet")))
if dates:
    files = [f for f in files if stem_date(os.path.basename(f)[:11]) in dates]
t_all = time.time()
for k, f in enumerate(files, 1):
    r = build(f)
    if r is None:
        print(f"[{k}/{len(files)}] {os.path.basename(f)} done already, skipped", flush=True)
    else:
        print(f"[{k}/{len(files)}] {r[0]}: {r[1]} symbols, {r[2]:,} rows, {r[3]:.0f} MB, {r[4]:.0f} s", flush=True)
print(f"finished {len(files)} day(s) in {(time.time() - t_all) / 60:.1f} min")
