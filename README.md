# Limit Order Book Microstructure Pipeline

An offline Python pipeline for engineering features from asynchronous, A-share-style Level-2 order-book snapshots and individual executions. A deterministic simulator produces both streams. The pipeline aligns events without using future quotes, reconstructs one-minute trade bars, and extracts features from ten displayed price levels on each side of the book.

**Verified demo:** 18,960 snapshots and 37,978 trades produce 948 minute bars. Per-symbol-day volume and turnover reconcile exactly against the execution stream. Five regression tests cover timestamp ties and stale quotes, sparse bars, synthetic counter reconciliation, and multiple queue-depth events.

## Quick start

Use Python 3.10 or newer. Open a terminal in the project folder.

**macOS or Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The default run covers two simulated instruments over two synthetic weekdays. It writes all tables under `outputs/run-<id>/` and prints a JSON summary with row counts, quote coverage, and volume and turnover reconciliation. The simulator and pipeline run offline after dependency installation. A new run gets its own output directory.

The default run produces 18,960 snapshots and 948 minute bars. This excerpt shows the structure of its reconciliation summary.

```json
{
  "source": "synthetic",
  "symbol_days": 4,
  "bar_volume_reconciled": true,
  "bar_turnover_reconciled": true
}
```

```sh
python main.py --days 4 --symbols 5 --seed 17 --output outputs
python main.py --trade-rate 0.04 --quote-tolerance-ms 6000 --volatility-window 20
python -m unittest discover -s tests -v
```

After activating your virtual environment, `python` refers to that environment's executable. Use `python main.py --help` to see all flags.

## What the pipeline produces

| File | Contents |
| --- | --- |
| `snapshots.csv` and `trades.csv` | The two independently timestamped synthetic input streams. |
| `trade_context.csv` | Executions with the matched top-of-book quote, quote age in milliseconds, and turnover in fen. Unmatched executions remain in the table. |
| `snapshot_features.csv` | Aligned trade flows, daily cumulative counters, spread, midpoint, microprice, per-side depth, and price state. |
| `minute_bars.csv` | A one-minute grid with trade OHLC, volume, turnover, VWAP, cumulative fields, log returns, rolling volatility, and quote activity. |
| `price_state_distribution.csv` | Observed state counts and proportions by symbol and day, using classified snapshots as the denominator. |
| `inside_ladder_insertions.csv` | One row per newly visible price inside the previous same-side depth range, with displayed shares ahead at better prices. |
| `queue_depth_quantiles.csv` | P10, P30, P50, P70, and P90 of displayed shares ahead by side and level, with event and valid-depth counts. |
| `summary.json` | Configuration, row counts, quote coverage, and per-symbol-day reconciliation summarized as Boolean checks. |

## Normalized market data

The simulator follows the continuous-session layout used by the A-share main board. Morning is `[09:30, 11:30)` and afternoon is `[13:00, 14:57)` in `Asia/Shanghai`. Opening and closing auctions are outside this model. Dates advance by weekdays, and the instrument identifiers and events are synthetic. The schema models Level-2 snapshot and execution data in analysis-ready columns. A feed adapter would map vendor-specific messages into these columns. See the [public trading schedule](https://english.sse.com.cn/start/trading/schedule/) and the [public Level-2 product description](https://www.sseinfo.com/services/assortment/level2/).

| Stream | Fields and units |
| --- | --- |
| Snapshot | `symbol`, `timestamp`, `bid_price_ticks_01` through `bid_price_ticks_10` and the matching ask columns, plus `bid_size_01` through `bid_size_10` and the matching ask sizes. Sizes are shares. A price tick is CNY 0.01. Level 1 is the best quote. |
| Snapshot reference fields | `feed_last_price_ticks`, `feed_cum_volume`, `feed_cum_turnover_fen`. These are independently stamped synthetic feed counters. The last price is empty before the first daily execution. |
| Trade | `symbol`, `timestamp`, `trade_id`, `price_ticks`, `volume`, `aggressor_side`. The side is `B` for buy aggressor, `S` for sell aggressor, or `U` when unknown. `trade_id` orders executions with the same timestamp and is unique within a symbol-day. |
| Derived time fields | `trading_date` and `session` (`am` or `pm`) are derived from local timestamps. Inputs can use uniform timezone-aware timestamps or naive exchange-local timestamps. |

Turnover is calculated in integer fen as `price_ticks × volume`, and VWAP is reported in CNY per share. Missing displayed depth is represented as null. The generator models quote ladders and executions directly and does not simulate individual order arrivals or cancellations.

## Event time, missingness, and conservation

- `alignment.py` uses sorted, backward `pandas.merge_asof` joins. A trade receives only a strictly earlier quote from the same symbol, day, and session and within the configured tolerance. An exact-time tie is resolved conservatively because the streams have no shared exchange sequence number.
- A snapshot's flow includes executions at or before its timestamp, after the preceding snapshot in its session. A first snapshot includes executions since that session opened. Daily cumulative counters include the preceding session's completed executions. The in-session last trade price remains missing until an execution is observed.
- `resampler.py` constructs the 237 continuous-session minute buckets per observed symbol-day. Bars use `[minute, minute + 1 minute)` and are labeled by their start. A trade is included even if it has no matched quote. A minute with no executions has zero flow and blank OHLC and VWAP.
- Log returns compare consecutive minute closes within the same session. A missing close breaks the comparison rather than producing a carried price. Rolling volatility is the unannualized sample standard deviation of available minute log returns in the trailing window, with at least two returns. The window resets at each session boundary.
- The most recent actual snapshot supplies minute-end quote features. Missing fields in that row remain missing. The JSON checks that minute volume and turnover reconcile to the full execution stream for every symbol-day.

## Microstructure features

| Feature | Definition |
| --- | --- |
| Spread and midpoint | Ask minus bid in ticks, the average of the best quotes, and the spread in basis points relative to the midpoint. Missing, locked, or crossed best prices invalidate these values. |
| Microprice | Best ask weighted by best bid size plus best bid weighted by best ask size, divided by total best-quote size. |
| Depth and imbalance | Displayed shares over the first 1, 5, or 10 levels. Imbalance is `(bid depth − ask depth) / (bid depth + ask depth)`. Missing levels invalidate the affected depth measure. |
| Price state | The number of asks at or below the last trade price minus the number of bids at or above it. It ranges from `−10` to `+10`. Zero means the trade price falls strictly between the current best quotes. Classification needs complete, ordered ladders and a same-session trade price. |
| Spread widening | A comparison against the prior observed snapshot in the same session. A widening is labeled as one-sided or both-sided based on outward best quote moves. |
| Inside-ladder insertion | A current price with positive displayed size that lies strictly inside the prior same-side range and was absent at every prior displayed level. A price that merely changes rank is excluded. Multiple prices in one snapshot yield separate events. |

`size_in_front` is the sum of current same-side quantities at strictly better displayed prices. It is zero for level 1 and missing when a better quantity is missing. Snapshots reveal displayed changes between observations. They cannot establish the size or order of unseen events or the FIFO position of an individual order.

## Performance and layout

- Timestamp columns are normalized once per stream, and integer units preserve volume and turnover through aggregation.
- Sorted as-of joins handle asynchronous alignment. Grouped `cumsum`, `shift`, `agg`, and `rolling` keep transformations out of Python row loops.
- NumPy evaluates book levels in fixed-width matrices. Insertion detection loops over the ten levels, not over snapshots, and avoids allocating a three-dimensional comparison cube.
- Outputs are staged before the run folder becomes visible. This keeps partial output separate from completed runs.

| Module | Responsibility |
| --- | --- |
| `data_generator.py` | Seeded sessions, book snapshots, and executions, including occasional missing deepest levels. |
| `schema.py` | Time zone, session boundaries, field names, and input validation. |
| `alignment.py` | Trade-time quote context and snapshot-time execution flows. |
| `microstructure.py` | Price states, liquidity features, insertion events, and depth distributions. |
| `resampler.py` | Minute grid, trade OHLCV, VWAP, cumulative flow, and rolling volatility. |
| `main.py` | CLI, in-memory `run_pipeline` entry point, and structured exports. |

An end-to-end scale run processed 94,800 snapshots and 189,914 trades into 4,740 minute bars in about 11 seconds on the Linux development environment, including synthetic data generation and CSV export. This is one observed runtime, and results depend on hardware and storage.

To run a larger workload, increase `--days` and `--symbols`. Time generation, feature construction, and CSV export separately if comparing implementations.

## License

[MIT](LICENSE)
