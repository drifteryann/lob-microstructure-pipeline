"""Regression cases for event ordering, reconciliation, and depth features."""

from __future__ import annotations

import unittest

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from alignment import align_market_data
from data_generator import generate_market_data
from main import run_pipeline, summarize
from microstructure import detect_inside_ladder_insertions, queue_depth_distribution
from schema import SNAPSHOT_FIELDS, TRADE_FIELDS, ladder_columns


def snapshot(timestamp, *, symbol="SIM0001", bids=None):
    row = dict.fromkeys(SNAPSHOT_FIELDS)
    row.update(symbol=symbol, timestamp=timestamp)
    row.update(zip(ladder_columns("bid", "price"), bids or list(range(110, 90, -2))))
    row.update(zip(ladder_columns("ask", "price"), range(112, 132, 2)))
    for side in ("bid", "ask"):
        row.update(zip(ladder_columns(side, "size"), range(100, 1100, 100)))
    return row


def execution(timestamp, trade_id, price=110, *, symbol="SIM0001"):
    return {
        "symbol": symbol, "timestamp": timestamp, "trade_id": trade_id,
        "price_ticks": price, "volume": 100, "aggressor_side": "S",
    }


class MarketPipelineTests(unittest.TestCase):
    def test_trade_alignment_excludes_ties_stale_and_other_sessions(self):
        quotes = pd.DataFrame([
            snapshot("2025-07-01 13:00:01"),
            snapshot("2025-07-02 09:30:00"),
            snapshot("2025-07-01 09:30:00"),
            snapshot("2025-07-01 09:30:00", symbol="SIM0002"),
        ])
        trades = pd.DataFrame([
            execution("2025-07-01 09:30:00", 1),
            execution("2025-07-01 09:30:01", 2),
            execution("2025-07-01 09:30:07", 3),
            execution("2025-07-01 11:29:59", 4),
            execution("2025-07-01 13:00:01", 5),
            execution("2025-07-01 13:00:02", 6),
            execution("2025-07-01 09:30:00", 1, symbol="SIM0002"),
        ])
        aligned = align_market_data(quotes, trades)
        context = aligned.trade_context.query("symbol == 'SIM0001'").set_index("trade_id")
        self.assertEqual(context["quote_timestamp"].notna().tolist(), [False, True, False,
                                                                      False, False, True])
        self.assertEqual(context.loc[2, "quote_age_ms"], 1000)
        afternoon = aligned.snapshots.query("symbol == 'SIM0001' and session == 'pm'").iloc[0]
        self.assertEqual(afternoon["cum_volume"], 500)
        self.assertEqual(afternoon["interval_volume"], 100)
        next_day = aligned.snapshots.query("symbol == 'SIM0001'").iloc[-1]
        self.assertEqual(next_day["cum_volume"], 0)
        self.assertTrue(pd.isna(next_day["last_trade_price_ticks"]))

    def test_bars_count_trades_even_without_a_snapshot_and_never_fill_empty_ohlc(self):
        incomplete = snapshot("2025-07-01 09:30:50")
        incomplete["bid_price_ticks_01"] = None
        quotes = pd.DataFrame([snapshot("2025-07-01 09:30:00"), incomplete])
        trades = pd.DataFrame([
            execution("2025-07-01 09:30:01", 2, 115),
            execution("2025-07-01 09:30:01", 1, 109),
            execution("2025-07-01 09:32:00", 3, 110),
            execution("2025-07-01 13:00:00", 4, 111),
        ])
        tables = run_pipeline(quotes, trades)
        bars = tables["minute_bars"]
        self.assertEqual(len(bars), 237)
        first, empty, after_gap = [bars.iloc[i] for i in range(3)]
        self.assertEqual(list(first[["open_ticks", "high_ticks", "low_ticks", "close_ticks"]]),
                         [109, 115, 109, 115])
        self.assertTrue(pd.isna(first["last_spread_ticks"]))
        self.assertEqual(empty["volume"], 0)
        self.assertTrue(pd.isna(empty["close_ticks"]))
        self.assertTrue(pd.isna(after_gap["log_return"]))
        afternoon = bars.query("session == 'pm'").iloc[0]
        self.assertEqual(afternoon["cum_volume"], 400)
        self.assertTrue(pd.isna(afternoon["log_return"]))
        self.assertTrue(summarize(tables)["bar_turnover_reconciled"])

    def test_multiple_inside_ladder_insertions_keep_individual_queue_depths(self):
        bids = [109, 108, 107, 106, 104, 102, 100, 98, 96, 94]
        quotes = pd.DataFrame([
            snapshot("2025-07-01 09:30:00"),
            snapshot("2025-07-01 09:30:03", bids=bids),
            snapshot("2025-07-01 13:00:00"),
            snapshot("2025-07-01 13:00:03", bids=bids),
        ])
        quotes.loc[3, "bid_size_02"] = None
        aligned = align_market_data(quotes, pd.DataFrame(columns=TRADE_FIELDS))
        events = detect_inside_ladder_insertions(aligned.snapshots)
        self.assertEqual(events["level"].tolist(), [1, 3, 1, 3])
        self.assertEqual(events["size_in_front"].iloc[:3].tolist(), [0, 300, 0])
        self.assertTrue(pd.isna(events["size_in_front"].iloc[3]))
        summary = queue_depth_distribution(events).set_index(["side", "level"])
        self.assertEqual(summary.loc[("bid", 3), "events"], 2)
        self.assertEqual(summary.loc[("bid", 3), "known_depth"], 1)
        self.assertEqual(summary.loc[("bid", 3), "p50"], 300)

    def test_generator_is_reproducible_and_snapshot_counters_reconcile(self):
        options = {"seed": 17, "days": 2, "symbols": 2, "snapshot_seconds": 30}
        snapshots, trades = generate_market_data(**options)
        same_snapshots, same_trades = generate_market_data(**options)
        assert_frame_equal(snapshots, same_snapshots)
        assert_frame_equal(trades, same_trades)
        tables = run_pipeline(snapshots, trades)
        features = tables["snapshot_features"]
        for field in ("cum_volume", "cum_turnover_fen"):
            assert_series_equal(
                features[field], features[f"feed_{field}"], check_names=False, check_dtype=False
            )
        totals = summarize(tables)
        self.assertEqual(totals["rows"]["minute_bars"], 4 * 237)
        self.assertTrue(totals["bar_volume_reconciled"])
        self.assertTrue(totals["bar_turnover_reconciled"])

    def test_quote_only_run_keeps_missing_prices_and_zero_flows(self):
        snapshots, trades = generate_market_data(
            days=1, symbols=1, snapshot_seconds=90, trade_rate=0, missing_depth_rate=1,
        )
        tables = run_pipeline(snapshots, trades)
        self.assertTrue(tables["minute_bars"]["close_ticks"].isna().all())
        self.assertTrue(tables["minute_bars"]["cum_volume"].eq(0).all())
        self.assertTrue(tables["snapshot_features"]["price_state"].isna().all())
        self.assertTrue(tables["queue_depth_quantiles"]["events"].eq(0).all())
        self.assertTrue(summarize(tables)["bar_volume_reconciled"])


if __name__ == "__main__":
    unittest.main()
