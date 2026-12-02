"""Basket step 1 of 4: QQQ's holdings (share counts) for every trading day.

Usage: python build_holdings.py <nport_dir> <crsp_csv> <mids_dir> <out_dir> [year]
  year (default 2022): the trading days of that year in <mids_dir> are built, and the outputs are
  qqq_holdings_by_date_<year>.csv and qqq_index_events_<year>.csv.

Inputs
- N-PORT filings of the Invesco QQQ Trust at each quarter-end (shares held per security, by CUSIP).
- CRSP daily stock file (WRDS, CIZ): PERMNO, header CUSIP, ticker by date, cumulative price factor.
- The 1-second mid panels from book/, only to check that every holding has a Nasdaq quote that day.

Rules
- A quarter-end snapshot holds from that quarter's rebalance (effective at the open on the Monday
  after the third Friday of Mar/Jun/Sep/Dec, which is also QQQ's ex-distribution date) until the next.
  Jan 3 - Mar 18, 2022 use the 2021-12-31 filing; Jan 3 - Mar 17, 2023 use the 2022-12-31 filing.
- Share counts are split-adjusted to each day with a share factor G (anchored at the latest date):
  shares(d) = shares(h) * G(h) / G(d). G is CRSP's cumulative price factor with the steps that are not share
  changes removed (NONSHARE below: spin-offs change the price factor but not the parent's share count).
- Mid-quarter index events (sources in EVENTS below). A name that enters mid-quarter gets its share count
  from the next filing, converted to the current filing's scale by k = median ratio of share counts of
  names held in both filings (QQQ's creations and redemptions scale every holding together).
- Tickers come from CRSP by PERMNO and date, so FB -> META on 2022-06-09 is automatic.
"""
import glob
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

nport_dir, crsp_csv, mids_dir, out = sys.argv[1:5]
YEAR = sys.argv[5] if len(sys.argv) > 5 else "2022"
assert YEAR in ("2022", "2023"), YEAR
os.makedirs(out, exist_ok=True)

c = pd.read_csv(crsp_csv)
c.columns = [x.lower() for x in c.columns]
c = c.drop_duplicates(["permno", "dlycaldt"])
c["hdrcusip"] = c["hdrcusip"].astype(str)
cusip2perm = c.drop_duplicates("hdrcusip").set_index("hdrcusip").permno.to_dict()
# CUSIPs that changed after 2022 (CRSP keeps only the latest header CUSIP): map by ticker in 2022
CUSIP_FIX = {"G06242104": "TEAM", "549498103": "LCID", "512807108": "LRCX", "82968B103": "SIRI"}
tick2perm = c[c.dlycaldt < "2023-01-01"].drop_duplicates("ticker").set_index("ticker").permno.to_dict()
# tickers first seen in 2023 (GEHC); a 2022 ticker keeps its 2022 PERMNO
for t, pm in c[c.dlycaldt >= "2023-01-01"].drop_duplicates("ticker").set_index("ticker").permno.items():
    tick2perm.setdefault(t, pm)
# carried forward so a security that stopped trading (XLNX after 2022-02-11) keeps its last factor
F = c.pivot(index="dlycaldt", columns="permno", values="dlycumfacpr").ffill()
# price-factor steps that are not share changes: (ticker, first trading day on the new factor, source).
# Every other step in the 2022-2023 extract is a split or stock dividend (audit 2026-11-21).
NONSHARE = [("EXC", "2022-02-02", "CEG spin-off: CRSP price factor 1.412272 -> 1; EXC share count unchanged")]
G = F.copy()
for t, eff, _ in NONSHARE:
    pm = tick2perm[t]
    i = G.index.get_loc(eff)
    step = G[pm].iloc[i - 1] / G[pm].iloc[i]
    assert abs(step - 1) > 1e-6, (t, eff, step)
    G.iloc[:i, G.columns.get_loc(pm)] /= step
# every other factor step must be a share change: CRSP's shares outstanding move by the same ratio
_s = c.sort_values(["permno", "dlycaldt"]).assign(pf=lambda x: x.groupby("permno").dlycumfacpr.shift(),
                                                  ps=lambda x: x.groupby("permno").shrout.shift())
_s = _s[_s.pf.notna() & ((_s.pf / _s.dlycumfacpr - 1).abs() > 1e-6)]
for r in _s.itertuples():
    if (r.ticker, r.dlycaldt) in {(t, e) for t, e, _ in NONSHARE}:
        continue
    assert abs((r.shrout / r.ps) / (r.pf / r.dlycumfacpr) - 1) < 0.01, \
        f"{r.ticker} {r.dlycaldt}: price factor step {r.pf / r.dlycumfacpr:.6f} but shares outstanding x {r.shrout / r.ps:.6f}; add to NONSHARE?"
TICK = c.pivot(index="dlycaldt", columns="permno", values="ticker")


def snapshot(path):
    """Shares held per PERMNO in one N-PORT filing (XML)."""
    r = ET.parse(path).getroot()
    ns = r.tag.split("}")[0].strip("{")
    rows = {}
    for s in r.iter(f"{{{ns}}}invstOrSec"):
        cu = s.find(f"{{{ns}}}cusip").text
        units = s.find(f"{{{ns}}}units").text
        assert units == "NS", (path, cu, units)
        perm = cusip2perm.get(cu[:8]) or tick2perm[CUSIP_FIX[cu]]
        rows[int(perm)] = rows.get(int(perm), 0) + float(s.find(f"{{{ns}}}balance").text)
    return rows


SNAP = {os.path.basename(p)[6:16]: snapshot(p) for p in sorted(glob.glob(os.path.join(nport_dir, "nport_*.xml")))}
DATES = sorted(c.dlycaldt.unique())


def last_trading(d):
    """last CRSP trading day on or before d (the first CRSP day for 2021-12-31, which precedes the extract;
    no split fell between the two)"""
    before = [x for x in DATES if x <= d]
    return max(before) if before else DATES[0]


def adj(shares, perm, h, d):
    """shares held at filing date h, split-adjusted to trading day d"""
    return shares * G.at[last_trading(h), perm] / G.at[d, perm]


def scale(h_old, h_new):
    """Ratio of share counts between two filings, from the names held in both: (median ratio, share of names within 0.1% of it, count)."""
    common = set(SNAP[h_old]) & set(SNAP[h_new])
    d = last_trading(h_new)
    r = np.array([adj(SNAP[h_new][p], p, h_new, d) / adj(SNAP[h_old][p], p, h_old, d) for p in common])
    return float(np.median(r)), float(np.mean(np.abs(r / np.median(r) - 1) < 1e-3)), len(r)


# periods: (first trading day, snapshot)
PERIODS = [("2022-01-03", "2021-12-31"), ("2022-03-21", "2022-03-31"), ("2022-06-21", "2022-06-30"),
           ("2022-09-19", "2022-09-30"), ("2022-12-19", "2022-12-31"),
           # 2023: Jan 3 - Mar 17 continue the 2022-12-31 filing; Jun 19, 2023 was a holiday, so that rebalance is Jun 20
           ("2023-03-20", "2023-03-31"), ("2023-06-20", "2023-06-30"),
           # Nasdaq's special rebalance before the open on 2023-07-24 (Nasdaq release 2023-07-07: no adds or removals, every
           # weight changes) reweighted every holding. Its index shares were only in Nasdaq's pro-forma file, so from 07-24 the
           # 2023-09-30 filing is used (2026-11-26; checked against QQQ's daily return in checks.py and the 2026-11-26 brief entry).
           ("2023-07-24", "2023-09-30"), ("2023-09-18", "2023-09-30")]
LAST_SUPPORTED = "2023-12-15"   # the Dec 18, 2023 reconstitution needs ("2023-12-18", "2023-12-31")
P = lambda t: tick2perm[t]
# mid-quarter events: (effective trading day, action, details, source)
EVENTS = [
    ("2022-01-24", "replace", {"out": "PTON", "in": "ODFL", "from": "2022-03-31"},
     "Nasdaq: ODFL replaced PTON in the Nasdaq-100 before the open on 2022-01-24 (brief 4.3 item 4)"),
    ("2022-02-02", "spinoff", {"parent": "EXC", "in": "CEG", "ratio": 1 / 3},
     "Exelon 8-K 2022-02-01: 1 CEG per 3 EXC; Nasdaq added CEG to the Nasdaq-100 on 2022-02-02"),
    ("2022-02-14", "merge", {"out": "XLNX", "into": "AMD", "ratio": 1.7234, "shares_from": "2022-02-22"},
     "AMD press release 2022-02-14: Xilinx acquisition closed, 1.7234 AMD per XLNX. XLNX stayed in the index at its last sale "
     "price (last trade 2022-02-11) until AZN replaced it on 2022-02-22, so from Feb 14 to 18 the slot is a fixed value, not AMD; "
     "it is left out of the basket (same as cash up to a 0.37% scale on returns). The converted AMD counts from Feb 22 "
     "(Nasdaq release 2022-02-10, trader notice ECA2022-23, Corporate Actions Manual 3.2-3.3; brief Section 14 item 15)"),
    ("2022-02-22", "replace", {"out": None, "in": "AZN", "from": "2022-03-31"},
     "Nasdaq: AZN replaced XLNX before the open on 2022-02-22; the AMD received for XLNX is kept (the 2022-03-31 "
     "filing's AMD = k x (AMD + 1.7234 x XLNX) within 0.5%; audit 2026-11-21)"),
    ("2022-11-21", "replace", {"out": "OKTA", "in": "ENPH", "from": "2022-12-31"},
     "Nasdaq (GlobeNewswire 2022-11-12): ENPH replaced OKTA before the open on 2022-11-21"),
    # 2023. Jan 3 to May 24 have no mid-quarter events: the 2022-12-31 and 2023-03-31 filings hold the same names,
    # and the next changes are GEHC for FISV (Jun 7) and ON for RIVN (Jun 20, the rebalance day; in the 06-30 filing).
    ("2023-06-07", "replace", {"out": "FISV", "in": "GEHC", "from": "2023-06-30"},
     "Nasdaq release 2023-05-30 (mondovisione.com): GEHC replaced FISV (moving to the NYSE as FI) before the open on "
     "2023-06-07"),
    ("2023-07-17", "replace", {"out": "ATVI", "in": "TTD", "from": "2023-09-30"},
     "Nasdaq (GlobeNewswire 2023-07-13): TTD replaced ATVI before the open on 2023-07-17, ahead of Microsoft's takeover; "
     "for Jul 17 to 21 TTD's shares come from the 09-30 filing over k (the special rebalance moved the largest names, so k, "
     "a median over all common names, is the scale of the names it did not cap)"),
]

our_days = sorted(pd.to_datetime([f"20{os.path.basename(p)[5:7]}-{os.path.basename(p)[1:3]}-{os.path.basename(p)[3:5]}"
                                  for p in glob.glob(os.path.join(mids_dir, "*.parquet"))]).strftime("%Y-%m-%d"))
our_days = [d for d in our_days if d[:4] == YEAR]
assert our_days and our_days[-1] <= LAST_SUPPORTED, (YEAR, our_days[-1:] if our_days else None)
rows, log = [], []
for d in our_days:
    start, h = max((s, h) for s, h in PERIODS if s <= d)
    snap = {p: adj(n, p, h, d) for p, n in SNAP[h].items()}
    note = {p: f"filing {h}" for p in snap}
    for eff, kind, x, src in EVENTS:
        if not (start <= eff <= d):
            continue
        if kind == "replace":
            if x["out"] is not None:
                snap.pop(P(x["out"]), None)
            k, _, _ = scale(h, x["from"])
            pin = P(x["in"])
            snap[pin] = adj(SNAP[x["from"]][pin], pin, x["from"], d) / k
            note[pin] = f"added {eff}; shares from filing {x['from']} / k={k:.5f}"
        elif kind == "spinoff":
            pin = P(x["in"])
            snap[pin] = snap[P(x["parent"])] * x["ratio"]
            note[pin] = f"spin-off {eff}: {x['ratio']:.4f} x {x['parent']}"
        elif kind == "merge":
            pout, pinto = P(x["out"]), P(x["into"])
            extra = x["ratio"] * snap.pop(pout)
            if d >= x["shares_from"]:
                snap[pinto] = snap[pinto] + extra
                note[pinto] = f"filing {h} + {x['ratio']} x {x['out']} (from {x['shares_from']})"
    for p, n in snap.items():
        rows.append({"date": d, "permno": p, "symbol": TICK.at[d, p], "shares": n, "basis": note[p]})

H = pd.DataFrame(rows)
bad = H[H.shares.isna() | ~np.isfinite(H.shares) | H.symbol.isna()]
assert bad.empty, f"holdings with missing shares or symbol:\n{bad}"
H.to_csv(os.path.join(out, f"qqq_holdings_by_date_{YEAR}.csv"), index=False)
ev = pd.DataFrame([{"effective": e, "kind": k, **{kk: str(v) for kk, v in x.items()}, "source": s}
                   for e, k, x, s in EVENTS if e[:4] == YEAR])
ev.to_csv(os.path.join(out, f"qqq_index_events_{YEAR}.csv"), index=False)

print("snapshots:", {h: len(s) for h, s in SNAP.items()})
for a, b in zip(list(SNAP), list(SNAP)[1:]):
    k, same, n = scale(a, b)
    print(f"scale {a} -> {b}: k={k:.4f}; {same:.0%} of {n} common names have exactly that ratio (rest were reweighted)")
cnt = H.groupby("date").size()
print("holdings per day:", cnt.value_counts().sort_index().to_dict())
SHOW = {"2022": ["2022-01-21", "2022-01-24", "2022-02-02", "2022-02-14", "2022-02-22", "2022-06-06", "2022-06-09", "2022-11-21", "2022-12-19"],
        "2023": ["2023-01-03", "2023-02-08", "2023-03-17", "2023-03-20", "2023-03-28", "2023-06-07", "2023-06-20", "2023-07-17", "2023-07-24", "2023-09-18"]}
for d in [d for d in SHOW[YEAR] if d in cnt.index]:
    print(d, cnt.get(d), sorted(H[(H.date == d) & H.basis.str.contains("added|spin|\\+")].symbol))

# every holding must have a Nasdaq quote in that day's panel
missing = []
for d, g in H.groupby("date"):
    f = glob.glob(os.path.join(mids_dir, f"S{d[5:7]}{d[8:10]}{d[2:4]}-v*.mids_1s.parquet"))  # any ITCH version suffix
    assert len(f) == 1, (d, f)
    syms = set(pd.read_parquet(f[0], columns=["symbol"]).symbol.unique())
    miss = sorted(set(g.symbol) - syms)
    if miss:
        missing.append((d, miss))
print("days with a holding missing from the panel:", missing[:10], len(missing))
