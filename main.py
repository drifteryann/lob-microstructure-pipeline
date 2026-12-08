"""Run an offline limit-order-book and execution analytics pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil
import tempfile
from uuid import uuid4

import pandas as pd

from alignment import align_market_data
from data_generator import generate_market_data
from microstructure import (
    add_microstructure_features,
    detect_inside_ladder_insertions,
    price_state_distribution,
    queue_depth_distribution,
)
from resampler import build_minute_bars
from schema import DAY_KEYS


def run_pipeline(
    snapshots: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    quote_tolerance_ms: int = 6_000,
    volatility_window: int = 20,
) -> dict[str, pd.DataFrame]:
    """Run the same pipeline for synthetic or explicitly normalized inputs."""
    aligned = align_market_data(snapshots, trades, quote_tolerance_ms=quote_tolerance_ms)
    features = add_microstructure_features(aligned.snapshots)
    bars = build_minute_bars(aligned.trades, features, volatility_window=volatility_window)
    insertions = detect_inside_ladder_insertions(features)
    return {
        "snapshots": snapshots,
        "trades": trades,
        "trade_context": aligned.trade_context,
        "snapshot_features": features,
        "minute_bars": bars,
        "price_state_distribution": price_state_distribution(features),
        "inside_ladder_insertions": insertions,
        "queue_depth_quantiles": queue_depth_distribution(insertions),
    }


def summarize(tables: dict[str, pd.DataFrame]) -> dict:
    bars = tables["minute_bars"]
    context = tables["trade_context"]
    features = tables["snapshot_features"]
    reconciliation = pd.concat(
        [
            context.groupby(DAY_KEYS)[["volume", "turnover_fen"]]
            .sum().astype("Int64").add_prefix("trade_"),
            bars.groupby(DAY_KEYS)[["volume", "turnover_fen"]]
            .sum().astype("Int64").add_prefix("bar_"),
        ], axis="columns",
    ).fillna(0)
    volume_ok = reconciliation["trade_volume"].eq(reconciliation["bar_volume"]).all()
    turnover_ok = reconciliation["trade_turnover_fen"].eq(reconciliation["bar_turnover_fen"]).all()
    matched = int(context["quote_timestamp"].notna().sum())
    return {
        "rows": {name: len(table) for name, table in tables.items()},
        "symbol_days": len(bars[DAY_KEYS].drop_duplicates()),
        "trade_quotes_matched": matched,
        "trade_quotes_missing": len(context) - matched,
        "minutes_without_trades": int(bars["trade_count"].eq(0).sum()),
        "classified_snapshots": int(features["price_state"].notna().sum()),
        "total_volume_shares": int(bars["volume"].sum()),
        "total_turnover_fen": int(bars["turnover_fen"].sum()),
        "bar_volume_reconciled": bool(volume_ok),
        "bar_turnover_reconciled": bool(turnover_ok),
    }


def write_run(output: Path, tables: dict[str, pd.DataFrame], summary: dict) -> Path:
    """Publish a new output directory only after all of its artifacts are written."""
    output.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex[:12]
    destination = output / f"run-{run_id}"
    stage = Path(tempfile.mkdtemp(prefix=".writing-", dir=output))
    try:
        for name, table in tables.items():
            table.to_csv(stage / f"{name}.csv", index=False)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Parent output folder")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=2)
    parser.add_argument("--symbols", type=int, default=2)
    parser.add_argument("--start-date", default="2025-06-16")
    parser.add_argument("--snapshot-seconds", type=int, default=3)
    parser.add_argument("--trade-rate", type=float, default=2.0, help="Mean trades per snapshot interval")
    parser.add_argument("--quote-tolerance-ms", type=int, default=6_000)
    parser.add_argument("--volatility-window", type=int, default=20, help="Window length in minutes")
    args = parser.parse_args()

    generator_config = {
        "seed": args.seed,
        "days": args.days,
        "symbols": args.symbols,
        "start_date": args.start_date,
        "snapshot_seconds": args.snapshot_seconds,
        "trade_rate": args.trade_rate,
    }
    pipeline_config = {
        "quote_tolerance_ms": args.quote_tolerance_ms,
        "volatility_window": args.volatility_window,
    }
    try:
        snapshots, trades = generate_market_data(**generator_config)
        tables = run_pipeline(snapshots, trades, **pipeline_config)
    except ValueError as error:
        parser.error(str(error))
    summary = {
        "source": "synthetic",
        "config": {**generator_config, **pipeline_config},
        **summarize(tables),
    }
    directory = write_run(args.output, tables, summary)
    print(json.dumps({"output_directory": str(directory), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
