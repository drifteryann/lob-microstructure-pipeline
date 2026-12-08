"""Vectorized quote, liquidity, and displayed-depth features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from schema import DAY_KEYS, LEVELS, SESSION_KEYS, SIDES, ladder_columns

EVENT_KEYS = [*SESSION_KEYS, "timestamp"]
INSERTION_COLUMNS = [*EVENT_KEYS, "side", "level", "price_ticks", "size_in_front"]
DEPTH_QUANTILES = {0.10: "p10", 0.30: "p30", 0.50: "p50", 0.70: "p70", 0.90: "p90"}


def _matrix(frame: pd.DataFrame, side: str, field: str) -> np.ndarray:
    return frame[ladder_columns(side, field)].to_numpy(dtype=np.float64, na_value=np.nan)


def _ordered(ladder: np.ndarray, side: str) -> np.ndarray:
    changes = np.diff(ladder, axis=1)
    direction = changes < 0 if side == "bid" else changes > 0
    return np.isfinite(ladder).all(axis=1) & direction.all(axis=1)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0
    )


def add_microstructure_features(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Compute features from the displayed book and the latest in-session trade."""
    result = snapshots.copy()
    bid, ask = (_matrix(result, side, "price") for side in SIDES)
    bid_size, ask_size = (_matrix(result, side, "size") for side in SIDES)
    top_bid, top_ask = bid[:, 0], ask[:, 0]
    valid_top = np.isfinite(top_bid) & np.isfinite(top_ask) & (top_ask > top_bid)

    spread = np.where(valid_top, top_ask - top_bid, np.nan)
    mid = np.where(valid_top, (top_ask + top_bid) / 2, np.nan)
    result["spread_ticks"] = spread
    result["mid_price_ticks"] = mid
    result["spread_bps"] = 10_000 * _safe_ratio(spread, mid)
    weighted_price = top_ask * bid_size[:, 0] + top_bid * ask_size[:, 0]
    result["microprice_ticks"] = np.where(
        valid_top, _safe_ratio(weighted_price, bid_size[:, 0] + ask_size[:, 0]), np.nan
    )

    for depth in (1, 5, LEVELS):
        ordered = (
            valid_top
            & _ordered(bid[:, :depth], "bid")
            & _ordered(ask[:, :depth], "ask")
        )
        bid_depth = np.where(ordered, bid_size[:, :depth].sum(axis=1), np.nan)
        ask_depth = np.where(ordered, ask_size[:, :depth].sum(axis=1), np.nan)
        result[f"bid_depth_{depth}"] = bid_depth
        result[f"ask_depth_{depth}"] = ask_depth
        result[f"imbalance_{depth}"] = _safe_ratio(bid_depth - ask_depth, bid_depth + ask_depth)

    last = result["last_trade_price_ticks"].to_numpy(dtype=np.float64, na_value=np.nan)
    state = (last[:, None] >= ask).sum(axis=1) - (last[:, None] <= bid).sum(axis=1)
    valid_state = valid_top & _ordered(bid, "bid") & _ordered(ask, "ask") & np.isfinite(last)
    result["price_state"] = pd.arrays.IntegerArray(state.astype(np.int8), ~valid_state)

    change = result.groupby(SESSION_KEYS, sort=False)[
        ["spread_ticks", "bid_price_ticks_01", "ask_price_ticks_01"]
    ].diff()
    comparable = change["spread_ticks"].notna()
    widened = change["spread_ticks"].gt(0)
    both = (change["bid_price_ticks_01"].lt(0) & change["ask_price_ticks_01"].gt(0))
    result["spread_widened"] = widened.astype("boolean").where(comparable)
    result["widening_type"] = (
        pd.Series(np.where(both.fillna(False), "both_sides", "one_side"), index=result.index)
        .astype("string")
        .where(widened)
    )
    return result


def price_state_distribution(features: pd.DataFrame) -> pd.DataFrame:
    """Report the shares of observed, classified snapshots by state."""
    counts = features.groupby([*DAY_KEYS, "price_state"], sort=True).size().rename("snapshots")
    result = counts.reset_index()
    total = result.groupby(DAY_KEYS, sort=False)["snapshots"].transform("sum")
    result["share"] = result["snapshots"] / total
    return result


def detect_inside_ladder_insertions(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Find newly visible prices inside the previous same-side displayed range.

    Each present price produces its own row. Size in front sums displayed
    quantities at strictly better current prices on the same side.
    """
    snapshots = snapshots.sort_values(["timestamp", "symbol"], ignore_index=True)
    grouped = snapshots.groupby(SESSION_KEYS, sort=False)
    transitions = []
    for side in SIDES:
        current = _matrix(snapshots, side, "price")
        quantities = _matrix(snapshots, side, "size")
        previous = grouped[ladder_columns(side, "price")].shift().to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        comparable = _ordered(current, side) & _ordered(previous, side)
        lower = np.minimum(previous[:, 0], previous[:, -1])
        upper = np.maximum(previous[:, 0], previous[:, -1])
        size_in_front = np.column_stack((
            np.zeros(len(snapshots)), np.cumsum(quantities[:, :-1], axis=1)
        ))
        for index in range(LEVELS):
            price = current[:, index]
            # The bounded level loop avoids allocating a rows × levels² tensor.
            still_present = (previous == price[:, None]).any(axis=1)
            hits = (
                comparable & (price > lower) & (price < upper)
                & ~still_present & (quantities[:, index] > 0)
            )
            if not hits.any():
                continue
            rows = snapshots.loc[hits, EVENT_KEYS].copy()
            rows["side"] = side
            rows["level"] = index + 1
            rows["price_ticks"] = price[hits].astype(np.int64)
            rows["size_in_front"] = pd.array(size_in_front[hits, index], dtype="Int64")
            transitions.append(rows)
    if not transitions:
        return pd.DataFrame(columns=INSERTION_COLUMNS)
    return pd.concat(transitions, ignore_index=True).sort_values(
        ["timestamp", "symbol", "side", "level"], ignore_index=True
    )


def queue_depth_distribution(insertions: pd.DataFrame) -> pd.DataFrame:
    """Summarize event-level depth for both sides and all ten displayed levels."""
    index = pd.MultiIndex.from_product(
        [SIDES, range(1, LEVELS + 1)], names=["side", "level"]
    )
    groups = insertions.groupby(["side", "level"])["size_in_front"]
    counts = groups.agg(events="size", known_depth="count").reindex(index, fill_value=0)
    if insertions.empty:
        quantiles = pd.DataFrame(np.nan, columns=DEPTH_QUANTILES.values(), index=index)
    else:
        quantiles = (
            groups.quantile(list(DEPTH_QUANTILES)).unstack()
            .rename(columns=DEPTH_QUANTILES).reindex(index)
        )
    return counts.join(quantiles).reset_index()
