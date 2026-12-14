"""Build T+7 ex-right anchored datasets from existing real prices and events."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

INPUT_DATASET = Path("data/processed/ml_dataset_abnormal_full.csv")
PRICE_DATA = Path("data/raw/price_data.csv")
FULL_OUTPUT = Path("data/processed/ml_dataset_T7_exright_full.csv")
BINARY_OUTPUT = Path("data/processed/ml_dataset_T7_exright_binary.csv")
REPORT_OUTPUT = Path("reports/t7_exright_dataset_report.md")
VNINDEX_TICKERS = {"VNINDEX", "VN-INDEX", "^VNINDEX"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Build T+7 ex-right dataset from final cached data.")
    parser.add_argument("--input", type=Path, default=INPUT_DATASET)
    parser.add_argument("--price-data", type=Path, default=PRICE_DATA)
    parser.add_argument("--label-threshold", type=float, default=0.01)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def label_with_neutral(value: Any, threshold: float) -> int | str | None:
    """Create binary/neutral abnormal-return label."""

    if value is None or pd.isna(value):
        return None
    if float(value) > threshold:
        return 1
    if float(value) < -threshold:
        return 0
    return "neutral"


def prepare_prices(path: Path) -> pd.DataFrame:
    """Load and validate real price data."""

    prices = pd.read_csv(path)
    if "is_mock_price" in prices.columns and prices["is_mock_price"].fillna(False).astype(bool).any():
        raise ValueError("Price data contains mock rows. Refusing T+7 build.")
    prices["ticker"] = prices["ticker"].astype(str).str.upper().str.strip()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = prices.dropna(subset=["ticker", "date", "close"])
    return prices.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")


def add_t7_stock_close(dataset: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Attach the close exactly seven trading sessions after each event anchor."""

    output = dataset.copy()
    output["adjusted_event_date"] = pd.to_datetime(output["adjusted_event_date"], errors="coerce").dt.normalize()
    output["ticker"] = output["ticker"].astype(str).str.upper().str.strip()
    close_map: dict[tuple[str, pd.Timestamp], float] = {}
    for ticker, group in prices.groupby("ticker", sort=False):
        ordered = group.sort_values("date").reset_index(drop=True)
        for idx in range(max(len(ordered) - 7, 0)):
            close_map[(ticker, ordered.at[idx, "date"])] = float(ordered.at[idx + 7, "close"])
    output["close_a_plus_7"] = [
        close_map.get((ticker, date))
        for ticker, date in zip(output["ticker"], output["adjusted_event_date"])
    ]
    output["stock_return_7d"] = pd.to_numeric(output["close_a_plus_7"], errors="coerce") / pd.to_numeric(
        output["close_a"], errors="coerce"
    ).replace(0, pd.NA) - 1.0
    return output


def build_market_return_7d(prices: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Build seven-session forward market returns using VNINDEX or equal-weight proxy."""

    vnindex = prices[prices["ticker"].isin(VNINDEX_TICKERS)].copy()
    if not vnindex.empty:
        benchmark = vnindex.sort_values("date").drop_duplicates("date", keep="last")[["date", "close"]].copy()
        source = "vnindex"
    else:
        daily = prices.copy()
        daily["daily_return"] = daily.groupby("ticker")["close"].pct_change()
        market_return = daily.groupby("date")["daily_return"].mean().fillna(0.0).sort_index()
        benchmark = pd.DataFrame(
            {"date": market_return.index, "close": (1.0 + market_return).cumprod().values}
        )
        source = "equal_weighted_price_universe_proxy"
    benchmark = benchmark.sort_values("date").reset_index(drop=True)
    benchmark["market_return_7d"] = benchmark["close"].shift(-7) / benchmark["close"] - 1.0
    return benchmark[["date", "market_return_7d"]], source


def build_dataset(
    dataset: pd.DataFrame,
    prices: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build full and binary T+7 datasets."""

    output = add_t7_stock_close(dataset, prices)
    benchmark, source = build_market_return_7d(prices)
    output = output.merge(
        benchmark,
        how="left",
        left_on="adjusted_event_date",
        right_on="date",
    ).drop(columns=["date"])
    output["abnormal_return_7d"] = output["stock_return_7d"] - output["market_return_7d"]
    output["label_abnormal_7d"] = output["abnormal_return_7d"].apply(
        lambda value: label_with_neutral(value, threshold)
    )
    output["label_T7_binary"] = output["label_abnormal_7d"]
    output["t7_anchor_definition"] = "validated_adjusted_exright_trading_date"
    output["t7_market_benchmark_source"] = source
    output["t7_label_threshold"] = threshold
    full = output.dropna(
        subset=["ticker", "adjusted_event_date", "close_a", "close_a_plus_7", "abnormal_return_7d"]
    ).copy()
    binary = full[full["label_T7_binary"].isin([0, 1])].copy()
    binary["label_T7_binary"] = binary["label_T7_binary"].astype(int)
    return full, binary, source


def write_report(
    full: pd.DataFrame,
    binary: pd.DataFrame,
    source: str,
    threshold: float,
) -> None:
    """Write T+7 dataset report."""

    returns = pd.to_numeric(full["abnormal_return_7d"], errors="coerce")
    lines = [
        "# T+7 Ex-Right Dataset Report",
        "",
        "- anchor: validated adjusted ex-right trading date",
        "- horizon: seven trading sessions after T",
        f"- market_benchmark: `{source}`",
        f"- neutral_threshold: `{threshold}`",
        f"- full_rows: {len(full)}",
        f"- binary_rows: {len(binary)}",
        f"- neutral_rows: {int((full['label_abnormal_7d'].astype(str) == 'neutral').sum())}",
        f"- label_distribution: {binary['label_T7_binary'].value_counts().sort_index().to_dict()}",
        f"- abnormal_return_7d_min: {returns.min():.6f}",
        f"- abnormal_return_7d_median: {returns.median():.6f}",
        f"- abnormal_return_7d_max: {returns.max():.6f}",
        "",
        "No news crawling, event extraction, LLM calls, or price crawling was performed.",
    ]
    REPORT_OUTPUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Build T+7 outputs."""

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for path in [FULL_OUTPUT, BINARY_OUTPUT, REPORT_OUTPUT]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists. Re-run with --overwrite.")
    dataset = pd.read_csv(args.input)
    prices = prepare_prices(args.price_data)
    full, binary, source = build_dataset(dataset, prices, args.label_threshold)
    FULL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(FULL_OUTPUT, index=False)
    binary.to_csv(BINARY_OUTPUT, index=False)
    write_report(full, binary, source, args.label_threshold)
    print(f"t7_full_rows={len(full)}")
    print(f"t7_binary_rows={len(binary)}")
    print(f"t7_label_distribution={binary['label_T7_binary'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
