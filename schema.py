"""Normalized field names and continuous-session boundaries."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

TIME_ZONE = "Asia/Shanghai"
TICK_CNY = 0.01
LEVELS = 10
SESSIONS = (("am", 570, 690), ("pm", 780, 897))
DAY_KEYS = ["symbol", "trading_date"]
SESSION_KEYS = [*DAY_KEYS, "session"]
SIDES = ("bid", "ask")


def ladder_columns(side: str, field: str) -> list[str]:
    prefix = "price_ticks" if field == "price" else "size"
    return [f"{side}_{prefix}_{level:02d}" for level in range(1, LEVELS + 1)]


BOOK_COLUMNS = [
    column
    for side in SIDES
    for field in ("price", "size")
    for column in ladder_columns(side, field)
]
SNAPSHOT_FIELDS = [
    "symbol", "timestamp", *BOOK_COLUMNS,
    "feed_last_price_ticks", "feed_cum_volume", "feed_cum_turnover_fen",
]
TRADE_FIELDS = ["symbol", "timestamp", "trade_id", "price_ticks", "volume", "aggressor_side"]


def normalize_events(
    data: pd.DataFrame, required: Iterable[str], *, kind: str
) -> pd.DataFrame:
    """Validate grouping keys and attach exchange-local date and session labels."""
    required = list(required)
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"{kind} missing required columns: {', '.join(missing)}")

    data = data.loc[:, required].copy()
    symbols = data["symbol"].astype("string").str.strip()
    if symbols.isna().any() or symbols.eq("").any():
        raise ValueError(f"{kind} symbols must be nonempty")
    data["symbol"] = symbols
    timestamps = pd.to_datetime(data["timestamp"], errors="raise")
    if not pd.api.types.is_datetime64_any_dtype(timestamps):
        raise ValueError(f"{kind} timestamps must use a uniform time zone")
    if timestamps.isna().any():
        raise ValueError(f"{kind} timestamps must be present")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(TIME_ZONE)
    else:
        timestamps = timestamps.dt.tz_convert(TIME_ZONE)
    data["timestamp"] = timestamps.astype(f"datetime64[ns, {TIME_ZONE}]")
    data["trading_date"] = timestamps.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")

    minute = timestamps.dt.hour * 60 + timestamps.dt.minute
    masks = [minute.between(start, end - 1) for _, start, end in SESSIONS]
    session = np.select(masks, [name for name, _, _ in SESSIONS], default="")
    if (session == "").any():
        raise ValueError(f"{kind} contains events outside the continuous sessions")
    data["session"] = pd.Series(session, index=data.index, dtype="string")
    return data


def validate_integer_columns(
    data: pd.DataFrame, columns: Iterable[str], *, minimum: int, nullable: bool
) -> None:
    """Coerce numeric fields to integer units without accepting fractional values."""
    columns = list(columns)
    numeric = data[columns].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy(dtype="float64", na_value=np.nan)
    present = ~np.isnan(values)
    if not nullable and not present.all():
        raise ValueError(f"{', '.join(columns)} must be present")
    observed = values[present]
    if (
        not np.isfinite(observed).all()
        or (observed < minimum).any()
        or (observed != np.trunc(observed)).any()
    ):
        raise ValueError(f"{', '.join(columns)} must be integers >= {minimum}")
    dtype = "Int64" if nullable else "int64"
    data[columns] = numeric.astype(dtype)
