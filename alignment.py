"""Build event-time views for asynchronous snapshots and executions."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from schema import (
    DAY_KEYS,
    SESSION_KEYS,
    SIDES,
    SNAPSHOT_FIELDS,
    TRADE_FIELDS,
    ladder_columns,
    normalize_events,
    validate_integer_columns,
)

TRADE_FLOW = ["volume", "turnover_fen"]
DAILY_FLOW = ["cum_volume", "cum_turnover_fen"]
INTERVAL_FLOW = ["interval_volume", "interval_turnover_fen"]
TOP_COLUMNS = [f"{side}_{field}_01" for side in SIDES for field in ("price_ticks", "size")]


@dataclass(frozen=True)
class AlignedMarketData:
    """The sorted inputs and the two event-time views derived from them."""

    snapshots: pd.DataFrame
    trades: pd.DataFrame
    trade_context: pd.DataFrame


def _prepare_snapshots(raw: pd.DataFrame) -> pd.DataFrame:
    quotes = normalize_events(raw, SNAPSHOT_FIELDS, kind="snapshots")
    validate_integer_columns(
        quotes, [column for side in SIDES for column in ladder_columns(side, "price")]
        + ["feed_last_price_ticks"], minimum=1, nullable=True,
    )
    validate_integer_columns(
        quotes, [column for side in SIDES for column in ladder_columns(side, "size")]
        + ["feed_cum_volume", "feed_cum_turnover_fen"], minimum=0, nullable=True,
    )
    if quotes.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("snapshot (symbol, timestamp) keys must be unique")
    return quotes.sort_values(["timestamp", "symbol"], ignore_index=True)


def _prepare_trades(raw: pd.DataFrame) -> pd.DataFrame:
    trades = normalize_events(raw, TRADE_FIELDS, kind="trades")
    validate_integer_columns(
        trades, ["trade_id", "price_ticks", "volume"], minimum=1, nullable=False
    )
    side = trades["aggressor_side"].astype("string").str.upper().fillna("U")
    if not side.isin(["B", "S", "U"]).all():
        raise ValueError("aggressor_side must be B, S, U, or missing")
    trades["aggressor_side"] = side
    if trades.duplicated([*DAY_KEYS, "trade_id"]).any():
        raise ValueError("trade (symbol, trading_date, trade_id) keys must be unique")
    trades = trades.sort_values(["timestamp", "symbol", "trade_id"], ignore_index=True)
    trades["turnover_fen"] = trades["price_ticks"] * trades["volume"]
    return trades


def _align_book_to_trades(
    trades: pd.DataFrame, quotes: pd.DataFrame, tolerance: pd.Timedelta
) -> pd.DataFrame:
    top = quotes[[*SESSION_KEYS, "timestamp", *TOP_COLUMNS]].rename(
        columns={"timestamp": "quote_timestamp"}
    )
    result = pd.merge_asof(
        trades, top, by=SESSION_KEYS, left_on="timestamp", right_on="quote_timestamp",
        direction="backward", tolerance=tolerance, allow_exact_matches=False,
    )
    result["quote_age_ms"] = (
        result["timestamp"] - result["quote_timestamp"]
    ).dt.total_seconds() * 1000
    return result


def _align_flow_to_snapshots(quotes: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    state = trades[[*DAY_KEYS, "session", "timestamp", "price_ticks"]].rename(columns={
        "timestamp": "trade_timestamp", "session": "trade_session",
        "price_ticks": "last_trade_price_ticks",
    })
    state[DAILY_FLOW] = (
        trades.groupby(DAY_KEYS, sort=False)[TRADE_FLOW]
        .cumsum()
        .set_axis(DAILY_FLOW, axis="columns")
    )
    state[["last_trade_price_ticks", *DAILY_FLOW]] = state[
        ["last_trade_price_ticks", *DAILY_FLOW]
    ].astype("Int64")
    result = pd.merge_asof(
        quotes, state, by=DAY_KEYS, left_on="timestamp", right_on="trade_timestamp",
        direction="backward", allow_exact_matches=True,
    )
    result[DAILY_FLOW] = result[DAILY_FLOW].fillna(0).astype("int64")
    in_session = result["session"].eq(result.pop("trade_session")).fillna(False)
    result["last_trade_price_ticks"] = result["last_trade_price_ticks"].where(in_session)
    result["trade_timestamp"] = result["trade_timestamp"].where(in_session)

    # Morning executions after the last morning quote already belong to the day,
    # but must not appear in the first afternoon snapshot interval.
    morning = (
        trades.loc[trades["session"].eq("am")]
        .groupby(DAY_KEYS, sort=False)[TRADE_FLOW]
        .sum()
        .astype("Int64")
        .add_prefix("morning_")
    )
    result = result.join(morning, on=DAY_KEYS)
    afternoon_open = result["session"].eq("pm")
    opening_totals = result[["morning_volume", "morning_turnover_fen"]].fillna(0)
    # Joined integers can be nullable when a symbol has no morning trades.
    opening_totals = opening_totals.astype("int64").set_axis(DAILY_FLOW, axis="columns")
    session_totals = result[DAILY_FLOW].sub(opening_totals.mul(afternoon_open, axis=0))
    previous = session_totals.groupby(
        [result[column] for column in SESSION_KEYS], sort=False
    ).shift(fill_value=0)
    result[INTERVAL_FLOW] = session_totals.sub(previous).set_axis(INTERVAL_FLOW, axis="columns")
    return result.drop(columns=["morning_volume", "morning_turnover_fen"])


def align_market_data(
    snapshots: pd.DataFrame, trades: pd.DataFrame, *, quote_tolerance_ms: int = 6_000
) -> AlignedMarketData:
    """Align each trade to a strictly prior quote and accumulate trades at snapshots.

    Missing book levels and missing trade prices stay missing. Flow is zero only
    when the corresponding interval has no execution in the input trade stream.
    """
    if quote_tolerance_ms < 0:
        raise ValueError("quote_tolerance_ms must be nonnegative")
    tolerance = pd.Timedelta(milliseconds=quote_tolerance_ms)
    quotes = _prepare_snapshots(snapshots)
    executions = _prepare_trades(trades)
    trade_context = _align_book_to_trades(executions, quotes, tolerance)
    return AlignedMarketData(
        snapshots=_align_flow_to_snapshots(quotes, executions),
        trades=executions,
        trade_context=trade_context,
    )
