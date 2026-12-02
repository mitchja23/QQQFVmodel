"""Basket step 4 of 4: the series the model sees: QQQ, the named stocks and one rest-of-index aggregate (REST).

Usage: python series.py <derived_root> <crsp_csv> [--workers N] [--dates YYYY-MM-DD ...]

Universes (the final model uses u15):
  u15  15 named series, the primary model
  u10  10 named series, the comparison
Named series are ranked by each company's mean 2022 weight (weights_2022.csv), one fixed list for the whole
sample. GOOG and GOOGL are one company ("ALPHABET"); every other company is one permno. The ranking is computed
here from the data, not typed in, and written to derived/series/universes.csv.

Per day and series s (a set of holdings), with n_i the shares held that day and mid_i,t the filled 100 ms mid
(fill rule as basket.py, via day_loader.load_day):
  V_s,t = sum_{i in s} n_i mid_i,t            dollar value of QQQ's holdings in s
  y_s,t = log V_s,t                          the series the model sees (for a single name: log mid + const)
  w_s   = sum_{i in s} w_i                   weight frozen for the day (basket.py's prior-close weights)
REST is every holding of the day that is in no named series, so the named series and REST partition the
holdings and sum_s V_s,t = basket value B_t exactly (checked against basket.py to 1e-9 relative). QQQ's log price
is then, to first order, sum_s w_s y_s + c.
Outputs (derived/series/):
  universes.csv                          universe, rank, series, permnos, tickers, mean_weight
  <u>/<stem>.series.parquet              ts_ns, in_window, QQQ (log mid), one column per series (log value)
  series_weights_2022.csv                date, universe, series, weight, n_tickers
  series_days_2022.csv                   per day and universe: rest weight and size, identity residuals,
                                         Var(sum w_s dy_s) / Var(dlog B) at 100 ms, 1 s and 5 min on the window
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from day_loader import Ref, load_day, stem  # noqa: E402

args = sys.argv[1:]
derived, crsp_csv = args[:2]
workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 8
only = [a for a in args[2:] if a[:2] == "20"]
YEAR = args[args.index("--year") + 1] if "--year" in args else "2022"   # 2023: the 2022 lists (universes.csv) are kept fixed
only = [a for a in only if a != YEAR or "--year" not in args]
OUT = os.path.join(derived, "series")
UNIVERSES = {"u15": 15, "u10": 10}
MERGE = {"GOOG": "ALPHABET", "GOOGL": "ALPHABET"}  # share classes of one company
REF = None


def build_universes(ref):
    """Rank companies by mean 2022 index weight and list the named series of each universe (u15, u10)."""
    W = ref.W.merge(ref.H[["date", "symbol", "permno"]], on=["date", "symbol"], how="left")
    assert W.permno.notna().all()
    lab = W.permno.map(ref.label)
    W["company"] = lab.map(lambda x: MERGE.get(x, x))
    ndays = W.date.nunique()
    # mean weight over all days (0 on days not held)
    cw = W.groupby("company").weight.sum() / ndays
    perms = W.groupby("company").permno.agg(lambda x: sorted({int(v) for v in x}))
    order = cw.sort_values(ascending=False)
    rows = []
    for u, n in UNIVERSES.items():
        for r, (comp, mw) in enumerate(order.head(n).items(), 1):
            rows.append({"universe": u, "rank": r, "series": comp, "permnos": " ".join(map(str, perms[comp])),
                         "tickers": " ".join(ref.label[p] for p in perms[comp]), "mean_weight": mw})
    U = pd.DataFrame(rows)
    # every named company must be held on every day (the lists are fixed for the sample)
    held = W.groupby("company").date.nunique()
    bad = [c for c in U.series.unique() if held[c] != ndays]
    assert not bad, f"named series not held every day: {bad}"
    return U


def init():
    """Worker setup: load the holdings reference once per process."""
    global REF
    REF = Ref(derived, crsp_csv, YEAR)


def one_day(job):
    """Build one day's series files for every universe. Returns that day's weight rows and summary rows."""
    date, U = job
    D = load_day(REF, date, full_day=True)
    perm = np.asarray(D["permnos"], dtype=int)
    X = np.exp(D["logp"]) * D["shares"]  # dollar value per holding, (T, n)
    B = np.exp(D["logb"])
    win = D["win"]
    w = np.asarray(D["weights"], dtype=float)
    assert np.isfinite(w).all() and abs(w.sum() - 1) < 1e-9
    wrows, drows = [], []
    for u in UNIVERSES:
        uu = U[U.universe == u]
        cols = {"ts_ns": D["ts"], "in_window": win, "QQQ": D["logq"]}
        used = np.zeros(len(perm), bool)
        ws = {}
        for _, r in uu.iterrows():
            m = np.isin(perm, [int(p) for p in r.permnos.split()])
            assert m.any() and not (m & used).any()
            used |= m
            cols[r.series] = np.log(X[:, m].sum(axis=1))
            ws[r.series] = (w[m].sum(), int(m.sum()))
        rest = ~used
        cols["REST"] = np.log(X[:, rest].sum(axis=1))
        ws["REST"] = (w[rest].sum(), int(rest.sum()))
        names = [k for k in cols if k not in ("ts_ns", "in_window", "QQQ")]
        Y = np.column_stack([cols[k] for k in names])
        # identity: sum of series values = basket value
        ident = float(np.max(np.abs(np.exp(Y).sum(axis=1) / B - 1)))
        assert ident < 1e-9, f"{date} {u}: identity residual {ident}"
        wv = np.array([ws[k][0] for k in names])
        assert abs(wv.sum() - 1) < 1e-9
        # linearization check on the analysis window: Var(sum w_s dy_s) / Var(dlog B)
        Yw, lb = Y[win], D["logb"][win]
        lin = {}
        for lab, k in (("100ms", 1), ("1s", 10), ("5m", 3000)):
            a = np.diff((Yw @ wv)[::k])
            b = np.diff(lb[::k])
            lin[lab] = float(a.var() / b.var())
        md = {"date": date, "universe": u, "series": json.dumps(names),
              "weights": json.dumps({k: ws[k][0] for k in names}),
              "def": "column = log of the dollar value of QQQ's holdings in the series; QQQ = log mid"}
        tab = pa.table(cols).replace_schema_metadata({k: str(v) for k, v in md.items()})
        os.makedirs(os.path.join(OUT, u), exist_ok=True)
        pq.write_table(tab, os.path.join(OUT, u, f"{stem(date)}.series.parquet"), compression="zstd")
        for k in names:
            wrows.append({"date": date, "universe": u, "series": k, "weight": ws[k][0], "n_tickers": ws[k][1]})
        drows.append({"date": date, "universe": u, "rest_weight": ws["REST"][0], "rest_n": ws["REST"][1],
                      "identity_max_rel": ident, **{f"linvar_ratio_{k}": v for k, v in lin.items()}})
    return wrows, drows


if __name__ == "__main__":
    ref = Ref(derived, crsp_csv, YEAR)
    os.makedirs(OUT, exist_ok=True)
    if YEAR == "2022":
        U = build_universes(ref)
        U.to_csv(os.path.join(OUT, "universes.csv"), index=False)
    else:                                                  # test year: the lists chosen on 2022 are frozen
        U = pd.read_csv(os.path.join(OUT, "universes.csv"), dtype={"permnos": str})
        held = set(ref.H.permno)
        miss = [r.series for r in U.itertuples() if not any(int(p) in held for p in r.permnos.split())]
        assert not miss, f"named series with no holding in {YEAR}: {miss}"
    print(U.to_string(index=False))
    dates = only or ref.dates
    with Pool(workers, initializer=init) as p:
        R = list(p.imap(one_day, [(d, U) for d in dates]))
    Wd = pd.DataFrame([r for a, _ in R for r in a])
    Dd = pd.DataFrame([r for _, b in R for r in b])
    sfx = "" if not only else "_subset"
    Wd.to_csv(os.path.join(OUT, f"series_weights_{YEAR}{sfx}.csv"), index=False)
    Dd.to_csv(os.path.join(OUT, f"series_days_{YEAR}{sfx}.csv"), index=False)
    print(Dd.groupby("universe").agg(days=("date", "size"), rest_w_med=("rest_weight", "median"),
                                      rest_n_min=("rest_n", "min"), rest_n_max=("rest_n", "max"),
                                      ident_max=("identity_max_rel", "max"),
                                      lin100_med=("linvar_ratio_100ms", "median"), lin1s_med=("linvar_ratio_1s", "median"),
                                      lin5m_med=("linvar_ratio_5m", "median"), lin5m_min=("linvar_ratio_5m", "min"),
                                      lin5m_max=("linvar_ratio_5m", "max")).to_string())
