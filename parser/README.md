# itch-filter (WP1)

A streaming filter for Nasdaq TotalView-ITCH 5.0 day files (`SMMDDYY-v50.txt`, which are binary despite the extension).
It reads a raw day once, in order. It builds that day's symbol-to-locate map from the `R` (stock directory) messages and keeps only the messages for the symbols you ask for.
The output uses the same length-prefixed ITCH framing as the input, byte for byte, so the WP2 book builder can read it with the same code.

## Build

The parser needs Rust, using the GNU toolchain. That toolchain brings its own linker, so you don't need Visual Studio's C++ workload.

```bash
winget install Rustlang.Rustup
```
```bash
rustup default stable-x86_64-pc-windows-gnu
```
```bash
cargo build --release
```

The binary is `target\release\itch-filter.exe`. Run `cargo test --release` to run the unit tests. One of them checks the parser against the real QQQ directory record from Jan 3 2022.

## Commands

```bash
# Validation: unfiltered counts by type (WP1 acceptance: matches brief Section 4.2)
itch-filter count D:\580Project\2022TrainingDataOne\S010322-v50.txt --max-bytes 400MB

# Stock directory as CSV (stops at market open unless --full)
itch-filter directory D:\580Project\2022TrainingDataOne\S010322-v50.txt --only QQQ,AAPL,FB

# One day
itch-filter filter --input D:\580Project\2022TrainingDataOne\S010322-v50.txt --symbols symbols\universe_2022_2023.txt --out-dir G:\580Project\derived\filtered

# Many days, oldest first, one at a time; days already done are skipped (resumable)
itch-filter batch --input-dir D:\580Project\2022TrainingDataOne --symbols symbols\universe_2022_2023.txt --out-dir G:\580Project\derived\filtered
itch-filter batch ... --dates 2022-01-24,2022-02-24,2022-03-08
itch-filter batch ... --from 2022-01-03 --to 2022-02-28 --dry-run
```

`--max-bytes` accepts `400000000`, `400MB` (decimal) or `400MiB` (binary). The brief's "400 MB" means decimal: 400MB gives exactly 12,683,446 messages.

## Keep rule

A message is kept if:

- its locate is 0 (market-wide messages: `S` system events, `V`/`W` circuit breakers), or
- an `R` message earlier in the same file assigned its locate to a wanted symbol.

Every ITCH message carries the locate, including D/E/X/U, which otherwise only carry an order reference. That means the filter never has to track orders.
Locate codes are assigned per day, and nothing is hard-coded.
Messages of unknown type are counted and skipped. A known type whose length disagrees with the spec is still passed through (framing always follows the length prefix) but is counted under `length_mismatches`.

## Output (per day, in `--out-dir`)

| File | Contents |
|---|---|
| `S010322-v50.itch` | Kept messages: `u16 BE length` then the message body, the same framing as the raw file |
| `S010322-v50.directory.csv` | Every `R` message in the file (all ~11.8k symbols): locate, symbol, market category, ETP flag, ... |
| `S010322-v50.manifest.json` | Provenance and checks: tool and git version, input path, size and mtime, symbols found (with that day's locate) and missing, message counts by type (total and kept), system events with timestamps, length mismatches, unknown types, orphans, throughput |

## Resumability and safety

- Each day is written to `*.itch.partial` and renamed when it finishes. The manifest is written last, through a temp file.
- A day is skipped only if all of these hold: its manifest says `complete`, it was not a `--max-bytes` test run, the input size and symbol list match, and the `.itch` file has the recorded size. Anything else is redone. Use `--force` to redo a day anyway.
- Each day is self-contained and takes minutes, so an interrupted batch resumes at the first unfinished day.
- The tool opens raw files read-only. It refuses any `--out-dir` that is the raw file's folder or inside it.
- `batch` warns if a file's version suffix is not `v50`.

## Symbol universe

`symbols/universe_2022_2023.txt` is the generous first-pass superset: QQQ, QQQM and every name believed to be in the Nasdaq-100 at some point in 2022–2023.
It was compiled from memory and is **[ASSUMED]**. Verify it against Nasdaq's change notices (WP3) before batch-processing days outside Jan–Apr 2022. A missing name means re-reading raw files.
The manifest's `symbols_missing` lists names absent from a given day's directory. That is expected for names that weren't listed yet (for example CEG before Feb 2022) or were already delisted.
