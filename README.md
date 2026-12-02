# QQQ Fair-Value Model

**Using QQQ's own stocks to forecast its next move, on a 10 ms grid built from raw Nasdaq order books.**

QQQ holds the 100 largest non-financial Nasdaq stocks, so its price is tied to theirs, but the two do not move in perfect step: QQQ tends to react to news first and its stocks catch up over milliseconds to seconds. This project models that spread of information with a state-space model and a Kalman filter. It fits the model on 2022 and tests it out of sample on 198 trading days of 2023.

## Results

Out of sample, 2023 (198 days). Every test day uses only the previous day's fit.

| Pooled R² of QQQ's mid change | 100 ms | 1 s |
|---|---|---|
| Microprice | 2.25% | 0.71% |
| **Full model** | **3.30%** | **0.91%** |
| Gain, points [95% day-bootstrap interval] | +1.05 [+0.98, +1.12] | +0.20 [+0.18, +0.22] |

- Most of the gain comes from the gap between QQQ and its index-weighted basket of stocks, which QQQ's own order book does not see.
- The forecasts are smaller than the bid-ask spread, so this is not a trading strategy on its own. It is an edge for a market maker who earns the spread.

## The model

The model follows 17 log prices every 10 ms: QQQ, its 15 largest holdings (GOOG and GOOGL count as one company) and one series for the rest of the index.

- **News.** Two common factors move every stock, and each stock also has its own news. QQQ's news is the index-weighted sum of its stocks' news, plus a small amount of its own.
- **Delay.** Each series absorbs a news shock over time through its own delay shape: an immediate jump plus four exponentials. QQQ absorbs news within about 20 ms; the slowest stocks take seconds.
- **Noise.** Each quote also carries short-lived noise that moves the price but not the fair value.

The model gives closed-form cross-covariances of the 10 ms returns, and it is fitted by matching them to the data's:

1. **Delay shapes** are fitted once, on the second half of 2022, and then frozen.
2. **Everything else** (factor loadings, news sizes, noise sizes) is refitted every day.

The Kalman filter turns each day's fit into a fair value for QQQ and forecasts of its next move. The forecast is then combined with QQQ's microprice, using weights fitted on the previous day.

## Repository layout

```
parser/    Rust   itch-filter: keeps the ITCH messages for QQQ and its holdings
book/      Rust   itch-book: rebuilds every order book; best bid and offer, 1 s mids, QQQ trades
  scripts/        per-day build summary, and a check of the mids against CRSP closes
basket/    Python QQQ's daily holdings, a 100 ms quote panel, the basket and the model's series
model/     Python the state-space model and its 2022 fit
kalmanFV/  Python the Kalman filter, the 2023 walk-forward fits and the final forecasts
```

`model/`

| File | What it does |
|---|---|
| `combined_model.py` | The model: delay shapes, cross-covariances, and the two-stage fit |
| `combined_model_qown.py` | Adds QQQ's own news |
| `combined_model_run.py` | Runs the 2022 fit |
| `combined_model_refine.py` | Refines the stage-1 shapes; writes the frozen shapes every 2023 day uses |
| `moments_10ms.py` | Builds each day's 10 ms return moments, the data the model is fitted to |
| `day_loader.py` | Loads a year's holdings and weights, and a day of 100 ms mids |
| `fit_tools.py` | The optimiser, the 2022 fit days, and small helpers |

`kalmanFV/`

| File | What it does |
|---|---|
| `inputs_10ms.py` | One day's 17 log prices on the 10 ms grid, with when each series is trading |
| `kalman_filter.py` | Turns a fitted day into a state space and filters it: fair value and forecasts |
| `walkforward_fits.py` | Fits each walk-forward day with the frozen shapes |
| `walkforward_fits_qown.py` | Fits the final model to each walk-forward day |
| `score_combination.py` | Forecasts each 2023 test day with the previous day's fit, alongside the microprice |
| `pool_combination.py` | Combines model and microprice and gives the pooled R² and intervals above |
| `forecast_tools.py` | Shared pieces: test days, microprice, scored steps, forecast parts, the floor on QQQ's own news |

Every script describes its inputs, outputs and usage in its module docstring.

## Running the pipeline

Each stage reads the previous stage's files from disk. Data paths are constants near the top of each script (see [Paths](#paths)).

1. **Filter the raw ITCH files.** Keeps QQQ and its holdings (`parser/symbols/universe_2022_2023.txt`).
   ```
   itch-filter batch --input-dir <raw ITCH> --symbols symbols\universe_2022_2023.txt --out-dir <filtered>
   ```
   Then run `itch-filter verify` on the outputs: `itch-book` refuses a day that has not passed it.
2. **Rebuild the order books.**
   ```
   itch-book batch --input-dir <filtered> --out-root G:\580Project\derived
   ```
   `scripts/summarize_days.py` and `scripts/crsp_check.py` summarise and check the build.
3. **Build the basket and the series**, once per year:
   ```
   python build_holdings.py <nport_dir> <crsp_csv> <mids_dir> <out_dir> [year]
   python panel_100ms.py <derived_root>
   python basket.py <derived_root> <holdings_csv> <crsp_csv>
   python series.py <derived_root> <crsp_csv>
   ```
4. **Fit the model on 2022.**
   ```
   python moments_10ms.py acc 0 64                  # 10 ms moments of the 64 fit days
   python combined_model_run.py shapes u15          # stage 1: delay shapes
   python combined_model_refine.py u15 2            # refine; writes the frozen shapes
   ```
5. **Walk forward through 2023.**
   ```
   python moments_10ms.py year 2022 248 249         # moments of 2022-12-30 (fits the first test day)
   python moments_10ms.py year 2023 0 198           # moments of the 2023 days
   python walkforward_fits.py 0 198                 # frozen-shape fit of each fit day
   python walkforward_fits_qown.py 0 198            # the final model's fit of each fit day
   python score_combination.py G:\580Project\derived\wp8c\eval <date> ...
   python pool_combination.py                       # pooled results -> derived\wp8c\summary.json
   ```

The fits are slow: step 5's frozen-shape fits took 44 hours on 9 cores. They were run as several processes in parallel, each given its own range of days. `fit_tools.pin_to_cpus` pins a process to the CPUs in the `WP6_CPU_MASK` environment variable, if it is set.

## Data

This repository contains code only. Both data sources are licensed and may not be redistributed:

- **Nasdaq TotalView-ITCH 5.0**: raw order-book messages, and everything derived from them.
- **CRSP daily stock data (WRDS)**: prices, adjustment factors and identifiers.

QQQ's holdings come from the trust's N-PORT filings on SEC EDGAR, which are public. `.gitignore` excludes data files (`*.itch`, `*.parquet`, `*.npz`, `*.npy`, `*.csv`, `*.csv.gz`, `*.zip`) and run logs.

## Paths

The scripts use absolute Windows paths: `D:\580Project\...` for the raw ITCH, the filtered 2022 files and the CRSP file, and `G:\580Project\derived\...` for everything built from them. They are set as constants near the top of each module (`model/combined_model.py` and `kalmanFV/inputs_10ms.py` hold the shared ones); some scripts take them as arguments instead. To run elsewhere, edit those constants.

- The output folders keep the project's work-package names (`derived\wp7\`, `derived\wp8\`, `derived\wp8q\`, `derived\wp8c\`).
- Scripts import across folders by adding `../model` to `sys.path`, so keep `model/`, `kalmanFV/` and `basket/` side by side.

## Requirements

**Rust**, stable toolchain on the GNU Windows target (`stable-x86_64-pc-windows-gnu`, cargo 1.99). Every dependency is pure Rust. Build each crate with `cargo build --release`; see `parser/README.md` and `book/README.md`.

**Python 3.12** (3.12.10 was used) with:

| Package | Version used | Used for |
|---|---|---|
| `numpy` | 2.3.3 | everything |
| `pandas` | 2.3.2 | tables, the CRSP and holdings files |
| `pyarrow` | 26.0.1 | reading Parquet |
| `jax` | 0.12.1 | the model and its fits, and the Kalman filter |
| `numba` | 0.65.0 | the Kalman filter's inner loop |



## Licence

No licence has been chosen yet, so default copyright applies: the code is visible but may not be reused without permission.
