"""Aggregate executions and quote context into exchange-local minute bars."""

from __future__ import annotations

import numpy as np
import pandas as pd

from schema import DAY_KEYS, SESSIONS, SESSION_KEYS, TICK_CNY, TIME_ZONE

MINUTE_KEYS = [*SESSION_KEYS, "minute"]
BAR_PRICES = ["open_ticks", "high_ticks", "low_ticks", "close_ticks"]
BAR_FLOW = ["volume", "turnover_fen", "trade_count"]


def _minute_grid(trades: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    dates = pd.concat([trades[DAY_KEYS], snapshots[DAY_KEYS]], ignore_index=True).drop_duplicates()
    calendar = pd.DataFrame(
        ((session, minute) for session, start, end in SESSIONS for minute in range(start, end)),
        columns=["session", "minute_of_day"],
    )
    grid = dates.merge(calendar, how="cross")
    grid["session"] = grid["session"].astype("string")
    grid["minute"] = (
        grid["trading_date"] + pd.to_timedelta(grid.pop("minute_of_day"), unit="min")
    ).dt.tz_localize(TIME_ZONE).astype(f"datetime64[ns, {TIME_ZONE}]")
    return grid


def _execution_bars(trades: pd.DataFrame) -> pd.DataFrame:
    ordered = trades.sort_values(["timestamp", "symbol", "trade_id"])
    return (
        ordered.assign(minute=ordered["timestamp"].dt.floor("min"))
        .groupby(MINUTE_KEYS, sort=False)
        .agg(
            open_ticks=("price_ticks", "first"),
            high_ticks=("price_ticks", "max"),
            low_ticks=("price_ticks", "min"),
            close_ticks=("price_ticks", "last"),
            volume=("volume", "sum"),
            turnover_fen=("turnover_fen", "sum"),
            trade_count=("trade_id", "size"),
        )
        .astype("Int64")
        .reset_index()
    )


def _quote_bars(snapshots: pd.DataFrame) -> pd.DataFrame:
    observed = snapshots.assign(minute=snapshots["timestamp"].dt.floor("min"))
    counts = (
        observed.groupby(MINUTE_KEYS, sort=False)
        .agg(snapshot_count=("timestamp", "size"), spread_widenings=("spread_widened", "sum"))
        .astype("Int64")
        .reset_index()
    )
    last_quote = (
        observed.sort_values("timestamp").drop_duplicates(MINUTE_KEYS, keep="last")
        [[*MINUTE_KEYS, "spread_ticks", "imbalance_5"]]
        .rename(columns={"spread_ticks": "last_spread_ticks", "imbalance_5": "last_imbalance_5"})
    )
    return counts.merge(last_quote, on=MINUTE_KEYS, validate="one_to_one")


def build_minute_bars(
    trades: pd.DataFrame, snapshots: pd.DataFrame, *, volatility_window: int = 20
) -> pd.DataFrame:
    """Build left-labeled one-minute bars with daily counters and session returns."""
    if volatility_window < 2:
        raise ValueError("volatility_window must be at least two")
    grid = _minute_grid(trades, snapshots)
    bars = (
        grid.merge(_execution_bars(trades), on=MINUTE_KEYS, how="left", validate="one_to_one")
        .merge(_quote_bars(snapshots), on=MINUTE_KEYS, how="left", validate="one_to_one")
        .sort_values([*DAY_KEYS, "minute"], ignore_index=True)
    )
    counts = [*BAR_FLOW, "snapshot_count", "spread_widenings"]
    bars[counts] = bars[counts].fillna(0).astype("int64")
    bars[["cum_volume", "cum_turnover_fen"]] = (
        bars.groupby(DAY_KEYS, sort=False)[["volume", "turnover_fen"]]
        .cumsum()
        .set_axis(["cum_volume", "cum_turnover_fen"], axis="columns")
    )
    volume = bars["volume"].where(bars["volume"].gt(0))
    bars["vwap_cny"] = TICK_CNY * bars["turnover_fen"] / volume
    bars["log_return"] = np.log(bars["close_ticks"].astype("float64")).groupby(
        [bars[key] for key in SESSION_KEYS], sort=False
    ).diff()
    volatility = (
        bars.groupby(SESSION_KEYS, sort=False)["log_return"]
        .rolling(volatility_window, min_periods=2).std(ddof=1)
        .droplevel(list(range(len(SESSION_KEYS))))
    )
    bars["rolling_volatility"] = volatility.reindex(bars.index)
    return bars
