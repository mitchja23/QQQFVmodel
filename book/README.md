# itch-book (WP2)

Rebuilds the Nasdaq order book for every symbol in a filtered ITCH 5.0 day file (the output of `itch-filter`, WP1). It writes three things: an event-level BBO, a 1-second mid panel, and a QQQ trade tape. All of them are Parquet files.

## Build

The crate uses the same GNU toolchain as the parser. `.cargo/config.toml` switches `getrandom`, which `parquet` pulls in through `ahash`, to its `windows_legacy` backend. Without that switch the crate needs `dlltool.exe`, which this machine does not have. Every dependency is pure Rust, and Parquet files use Snappy compression.

```bash
cargo build --release
cargo test --release
```

## Commands

```bash
# One day
itch-book day --input D:\580Project\filtered\S010322-v50.itch --out-root G:\580Project\derived

# Many days, oldest first; days already complete are skipped (resumable)
itch-book batch --input-dir D:\580Project\filtered --out-root G:\580Project\derived
itch-book batch ... --from 2022-01-03 --to 2022-02-28 --dry-run
itch-book batch ... --dates 2022-01-24,2022-02-24
```

Options: `--bbo-symbols ALL|QQQ,AAPL,...` (default ALL), `--trade-symbols QQQ` (default), `--bbo-window 09:30:00-16:00:00` (default), `--force`, `--allow-unverified`.

A day is refused unless `itch-filter verify` passed for it (`<stem>.verify.json` must say `ok: true`). The tool refuses an `--out-root` under `2022TrainingDataOne`, `hw`, or the input folder.

## Book rules

- One order map, `ref -> (symbol, side, price, shares)`. Per symbol, the price levels on each side are aggregated (total shares and number of orders).
- The book is changed by A, F (add), E, C (execute), X (partial cancel), D (delete) and U (replace; the new order keeps the old one's side and symbol). P, Q and B never change the book.
- H sets the symbol's trading state (`T` trading, `H` halted, `P` paused, `Q` quotation only). Every output row carries it. The book is kept through halts, so filter on `trading_state == 'T'` to drop halted periods.
- **One BBO per timestamp.** The BBO is evaluated once per (symbol, nanosecond timestamp), after the last message with that timestamp. An aggressive order that sweeps several resting orders sends several E messages with one timestamp, and the states in between were never a real quote.
- **Two tops of book.** `bid_px`/`ask_px` is the best price at any size; TotalView includes odd lots. `rl_bid_px`/`rl_ask_px` is the best level holding at least a round lot in total, using the round-lot size from the R message (100 for every name here).
- Prices are integers in 1e-4 USD and are **raw: not split-adjusted**. Timestamps are int64 ns since midnight ET. Every file also has a `date` column (Parquet DATE).
- **Regular hours end at the day's end-of-market event** (system event `S` with code `M`), capped at 16:00. That is 16:00 on normal days and 13:00 on early-close days (Nov 25, 2022; Jul 3 and Nov 24, 2023). All regular-hours statistics stop there. The manifest records it as `session_close_ns`, `session_close_et` and `early_close`, and every Parquet file carries `session_close_ns` in its metadata. The 1-second grid and the default BBO window still run to 16:00, so on an early-close day **rows after `session_close_ns` are after the close**: drop them. A day with no `M` event is flagged as a problem and assumed to close at 16:00. (Added in 0.2.0; 0.1.0 assumed 16:00 every day.)

## Outputs (under `--out-root`)

| File | Rows | Columns |
|---|---|---|
| `bbo\<stem>.bbo.parquet` | One snapshot per symbol at the window start (09:30:00), then one row per BBO change with ts in (start, end] | date, symbol, ts_ns, bid_px, bid_sz, bid_n, ask_px, ask_sz, ask_n, rl_bid_px, rl_bid_sz, rl_ask_px, rl_ask_sz, trading_state |
| `mids_1s\<stem>.mids_1s.parquet` | Exactly 23,400 per symbol that day, at ts = 09:30:01, 09:30:02, …, 16:00:00 | date, symbol, ts_ns, bid_px, ask_px, mid_px, bid_sz, ask_sz, rl_bid_px, rl_ask_px, rl_mid_px, last_update_ns, n_updates, trading_state |
| `trades\<stem>.trades.parquet` | Every E, C, P execution for the trade symbols, all day. Q (cross) and B (broken trade) rows are included too and are marked by `msg_type` | date, symbol, ts_ns, msg_type, order_ref, match_number, price, shares, passive_side, printable, order_px, cross_type, prev_bid_px, prev_ask_px, prev_mid_px, prev_bid_sz, prev_ask_sz, trading_state |
| `book\<stem>.book.json` | Manifest | provenance, integrity counters, problems, halts, and per-symbol stats |

- 1-second panel: row `ts_ns = t` holds the BBO after every message with timestamp ≤ t, carried forward. `n_updates` counts BBO changes in (t − 1 s, t]. `last_update_ns` is the time of the most recent change. `mid_px = (bid + ask) / 2` and is null if either side is empty. Bid and ask are kept even if the book is locked or crossed. That never happened on Jan 3, 2022.
- Trade tape: E prices come from the order map. `passive_side` is the resting order's side (B or S) for E and C. It is null for P, whose side byte is always `B` and carries no information. `prev_*` is the any-size quote **before this timestamp**, which is the prevailing quote for markouts and for signing P trades against the mid. `order_px` is the resting order's limit price; for C it can differ from `price`. `printable` comes from the C message; for E, P and Q it is always true.
- Every Parquet file stores `tool`, `version`, `git`, `input`, `input_size`, `date`, `config`, `session_close_ns` (0.2.0 on) and `table` as key-value metadata.

## Resumability

Outputs are written to `*.parquet.partial` and renamed once complete. The manifest is written last. A day is skipped only if all of these hold: its manifest is complete, it was made by the same tool version and config, the input size matches, and all three outputs exist with the sizes recorded. Anything else is redone.

The 2022 outputs are mixed: 247 days were built by 0.1.0 and 2 (Oct 4, Nov 25) by 0.2.0. The 0.1.0 days are still correct, because each has its `M` event at or after 16:00 and 0.2.0 gives byte-identical data on such days (checked on Jan 3, 2022). But a `batch` run over 2022 with 0.2.0 will rebuild them all (about 4 h), because the version differs.

## Manifest checks (per day)

`problems` lists every nonzero integrity counter and every symbol whose panel does not have exactly 23,400 rows. The integrity counters are: unknown order refs, duplicate adds, over-executions, locate mismatches, price-level inconsistencies, orders live at end of day, non-monotonic timestamps, foreign locates, conflicting R registrations (a locate registered again with a different symbol or round lot) and trailing bytes. A repeat with the same symbol and round lot is counted in `repeated_registrations` but is not a problem; Nasdaq re-sent QQQ's and QQQM's directory messages on Oct 4, 2022. For each symbol, `rth_any` and `rth_round_lot` give the share of regular-hours time (09:30 to the session close) spent in each book condition: normal, locked, crossed, one-sided, empty, or not trading (state ≠ T). They also give the time-weighted median and mean spread and the share of time at a one-cent spread.
