"""Generate paired trade and book-snapshot streams from a seeded simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from schema import LEVELS, SESSIONS, SNAPSHOT_FIELDS, TIME_ZONE, TRADE_FIELDS, ladder_columns


def _make_session(
    rng: np.random.Generator,
    day: pd.Timestamp,
    symbol: str,
    reference_price: int,
    start: int,
    end: int,
    step_seconds: int,
    trade_rate: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seconds = np.arange(start * 60, end * 60, step_seconds, dtype=np.int64)
    widths_ms = np.minimum(step_seconds, end * 60 - seconds) * 1000
    rows = len(seconds)
    mid = np.clip(reference_price + rng.integers(-1, 2, size=rows).cumsum(), 500, 18_000)
    bid = mid - rng.integers(1, 3, size=rows)
    ask = mid + rng.integers(1, 3, size=rows)
    timestamp = day + pd.to_timedelta(seconds, unit="s")
    book = {"symbol": symbol, "timestamp": timestamp}
    for side, best, direction in (("bid", bid, -1), ("ask", ask, 1)):
        gap_shape = (rows, LEVELS - 1)
        refresh = rng.random(gap_shape) < 0.04
        refresh[0] = True
        sampled_gaps = rng.choice([1, 2, 3], size=gap_shape, p=[0.75, 0.20, 0.05])
        gaps = (
            pd.DataFrame(np.where(refresh, sampled_gaps, np.nan))
            .ffill().to_numpy(dtype=np.int64).cumsum(axis=1)
        )
        prices = best[:, None] + direction * np.column_stack((np.zeros(rows, dtype=int), gaps))
        sizes = rng.integers(1, 101, size=(rows, LEVELS)) * 100
        book.update(zip(ladder_columns(side, "price"), prices.T))
        book.update(zip(ladder_columns(side, "size"), sizes.T))

    # Each event is priced against the quote in force when its interval began.
    counts = rng.poisson(trade_rate * widths_ms / (step_seconds * 1000))
    parent = np.repeat(np.arange(rows), counts)
    offsets_ms = rng.integers(1, widths_ms[parent])
    times = day + pd.to_timedelta(seconds[parent] * 1000 + offsets_ms, unit="ms")
    buys = rng.random(len(parent)) < 0.5
    trades = pd.DataFrame({
        "symbol": symbol,
        "timestamp": times,
        "price_ticks": np.where(buys, ask[parent], bid[parent]),
        "volume": rng.integers(1, 16, size=len(parent)) * 100,
        "aggressor_side": np.where(buys, "B", "S"),
    }).sort_values("timestamp", kind="stable", ignore_index=True)
    return pd.DataFrame(book), trades


def _attach_snapshot_counters(book: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    # Search the ordered execution timestamps once per stream. The leading zero
    # in each prefix sum represents the time before the first daily execution.
    preceding = np.searchsorted(
        trades["timestamp"].to_numpy(dtype="datetime64[ns]"),
        book["timestamp"].to_numpy(dtype="datetime64[ns]"),
        side="right",
    )
    volume = trades["volume"].to_numpy(dtype=np.int64)
    prices = trades["price_ticks"].to_numpy(dtype=np.int64)
    book["feed_cum_volume"] = np.r_[0, volume.cumsum()][preceding]
    book["feed_cum_turnover_fen"] = np.r_[0, (prices * volume).cumsum()][preceding]
    price_with_missing = pd.arrays.IntegerArray(
        np.r_[0, prices], np.r_[True, np.zeros(len(prices), dtype=bool)]
    )
    book["feed_last_price_ticks"] = price_with_missing[preceding]
    return book


def generate_market_data(
    *,
    seed: int = 42,
    days: int = 2,
    symbols: int = 2,
    start_date: str = "2025-06-16",
    snapshot_seconds: int = 3,
    trade_rate: float = 2.0,
    missing_depth_rate: float = 0.005,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return fresh synthetic snapshots and executions in the normalized schema."""
    if days < 1 or symbols < 1 or snapshot_seconds < 1:
        raise ValueError("days, symbols, and snapshot_seconds must be positive")
    if not np.isfinite(trade_rate) or trade_rate < 0:
        raise ValueError("trade_rate must be finite and nonnegative")
    if not 0 <= missing_depth_rate <= 1:
        raise ValueError("missing_depth_rate must be between zero and one")

    rng = np.random.default_rng(seed)
    snapshot_parts, trade_parts = [], []
    start = pd.Timestamp(start_date)
    if start.tzinfo is not None:
        raise ValueError("start_date must be a local date without a time zone")
    dates = pd.bdate_range(start.normalize(), periods=days, tz=TIME_ZONE)
    for instrument in range(symbols):
        symbol = f"SIM{instrument + 1:04d}"
        reference = 1_000 + (instrument * 173) % 8_000
        for day in dates:
            session_parts = [
                _make_session(
                    rng, day, symbol, reference, begin, finish, snapshot_seconds, trade_rate
                )
                for _, begin, finish in SESSIONS
            ]
            book = pd.concat([part[0] for part in session_parts], ignore_index=True)
            trades = pd.concat([part[1] for part in session_parts], ignore_index=True)
            trades["trade_id"] = np.arange(1, len(trades) + 1, dtype=np.int64)
            book = _attach_snapshot_counters(book, trades)
            for side in ("bid", "ask"):
                missing = rng.random(len(book)) < missing_depth_rate
                for field in ("price", "size"):
                    column = ladder_columns(side, field)[-1]
                    book[column] = book[column].astype("Int64").mask(missing)
            snapshot_parts.append(book[SNAPSHOT_FIELDS])
            trade_parts.append(trades[TRADE_FIELDS])

    snapshots = pd.concat(snapshot_parts, ignore_index=True)
    trades = pd.concat(trade_parts, ignore_index=True)
    return snapshots, trades
