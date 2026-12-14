"""Check whether raw price_data.csv looks realistic or synthetic/mock."""

from __future__ import annotations

import argparse
import ast
import inspect
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import price_collector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose price data realism.")
    parser.add_argument("--prices", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/price_data_realism_report.md"))
    parser.add_argument(
        "--distribution",
        type=Path,
        default=Path("reports/price_data_return_distribution.csv"),
    )
    return parser.parse_args()


def normalize_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def find_mock_logic() -> list[str]:
    """Inspect price_collector for known mock/synthetic implementation patterns."""

    source = inspect.getsource(price_collector)
    markers = [
        "MockPriceDataProvider",
        "base_price",
        "drift",
        "day_index",
        "Generate mock",
        "is_mock",
        "source_name = \"mock\"",
    ]
    found = [marker for marker in markers if marker in source]
    try:
        ast.parse(source)
    except SyntaxError:
        found.append("price_collector syntax parse failed")
    return found


def main() -> None:
    args = parse_args()
    prices = pd.read_csv(args.prices)
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices["ticker"] = prices["ticker"].astype(str).str.strip().str.upper()
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = prices.dropna(subset=["ticker", "date", "close"]).sort_values(["ticker", "date"])
    prices["daily_return"] = prices.groupby("ticker")["close"].pct_change()

    ticker_stats = []
    for ticker, group in prices.groupby("ticker"):
        returns = group["daily_return"].dropna()
        ticker_stats.append(
            {
                "ticker": ticker,
                "rows": len(group),
                "min_date": group["date"].min().date().isoformat(),
                "max_date": group["date"].max().date().isoformat(),
                "trading_days": group["date"].nunique(),
                "close_min": group["close"].min(),
                "close_median": group["close"].median(),
                "close_max": group["close"].max(),
                "daily_return_min": returns.min() if not returns.empty else pd.NA,
                "daily_return_median": returns.median() if not returns.empty else pd.NA,
                "daily_return_max": returns.max() if not returns.empty else pd.NA,
                "positive_return_ratio": (returns > 0).mean() if not returns.empty else pd.NA,
                "negative_return_ratio": (returns < 0).mean() if not returns.empty else pd.NA,
                "all_positive_returns": bool((returns > 0).all()) if not returns.empty else False,
                "monotonic_close_increase": bool(group["close"].is_monotonic_increasing),
            }
        )
    stats = pd.DataFrame(ticker_stats)
    args.distribution.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.distribution, index=False, encoding="utf-8")

    daily_returns = prices["daily_return"].dropna()
    has_mock_column = "is_mock_price" in prices.columns
    mock_rows = (
        int(prices["is_mock_price"].apply(normalize_bool).sum())
        if has_mock_column
        else 0
    )
    monotonic_tickers = int(stats["monotonic_close_increase"].sum())
    all_positive_tickers = int(stats["all_positive_returns"].sum())
    uniform_row_count = stats["rows"].nunique() == 1
    uniform_date_range = stats["min_date"].nunique() == 1 and stats["max_date"].nunique() == 1
    positive_ratio_std = pd.to_numeric(stats["positive_return_ratio"], errors="coerce").std()
    uniform_positive_ratio = bool(pd.notna(positive_ratio_std) and positive_ratio_std < 1e-12)
    volume_monotonic_ratio = float(
        prices.groupby("ticker")["volume"].apply(lambda values: pd.to_numeric(values, errors="coerce").is_monotonic_increasing).mean()
    ) if "volume" in prices.columns else 0.0
    collector_has_mock = "MockPriceDataProvider" in find_mock_logic()
    suspicious = (
        monotonic_tickers / max(len(stats), 1) > 0.5
        or all_positive_tickers / max(len(stats), 1) > 0.5
        or mock_rows > 0
        or (
            collector_has_mock
            and not has_mock_column
            and uniform_row_count
            and uniform_date_range
            and uniform_positive_ratio
            and volume_monotonic_ratio > 0.9
        )
    )
    markers = find_mock_logic()

    lines = [
        "# Price Data Realism Report",
        "",
        "## Summary",
        "",
        f"- rows: {len(prices)}",
        f"- tickers: {prices['ticker'].nunique()}",
        f"- min_date: {prices['date'].min().date().isoformat()}",
        f"- max_date: {prices['date'].max().date().isoformat()}",
        f"- rows with `is_mock_price=true`: {mock_rows if has_mock_column else 'column missing'}",
        f"- tickers with all positive daily returns: {all_positive_tickers}",
        f"- tickers with monotonic close increase: {monotonic_tickers}",
        f"- all tickers have identical row count: {uniform_row_count}",
        f"- all tickers have identical date range: {uniform_date_range}",
        f"- positive_return_ratio std across tickers: {positive_ratio_std}",
        f"- ticker volume monotonic ratio: {volume_monotonic_ratio}",
        f"- daily_return min: {daily_returns.min() if not daily_returns.empty else None}",
        f"- daily_return median: {daily_returns.median() if not daily_returns.empty else None}",
        f"- daily_return max: {daily_returns.max() if not daily_returns.empty else None}",
        f"- daily_return > 0 ratio: {(daily_returns > 0).mean() if not daily_returns.empty else None}",
        f"- daily_return < 0 ratio: {(daily_returns < 0).mean() if not daily_returns.empty else None}",
        "",
        "## Price Collector Source Check",
        "",
        f"- detected mock/synthetic markers in `src/price_collector.py`: {markers}",
        "",
    ]
    if suspicious:
        lines.extend(
            [
                "## Warning",
                "",
                "**PRICE DATA LOOKS MOCK/SYNTHETIC.**",
                "",
                "The current `price_collector` contains `MockPriceDataProvider`, and the raw price series "
                "shows synthetic uniformity across tickers. Do not train final models on this price data.",
                "",
            ]
        )
    else:
        lines.extend(["## Warning", "", "- No strong synthetic pattern detected.", ""])

    lines.extend(["## First 20 Ticker Stats", "", stats.head(20).to_csv(index=False)])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.report}")
    print(f"Wrote {args.distribution}")


if __name__ == "__main__":
    main()
