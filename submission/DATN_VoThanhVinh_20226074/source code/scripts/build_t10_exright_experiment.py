"""Build the medium-term T+10 ex-right anchored experiment dataset.

The script reuses final event-window derived datasets. It does not crawl,
extract, collect prices, or rebuild event windows.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

DEFAULT_INPUT = Path("data/processed/ml_dataset_abnormal_full.csv")
DEFAULT_PRICE_DATA = Path("data/raw/price_data.csv")
FULL_OUTPUT = Path("data/processed/ml_dataset_T10_exright_full.csv")
BINARY_OUTPUT = Path("data/processed/ml_dataset_T10_exright_binary.csv")
REPORT_OUTPUT = Path("reports/t10_exright_dataset_report.md")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Build T+10 ex-right anchored dataset from final data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--price-data", type=Path, default=DEFAULT_PRICE_DATA)
    parser.add_argument("--label-threshold", type=float, default=0.01)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    """Configure logging."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def label_with_neutral(value: Any, threshold: float) -> int | str | None:
    """Assign binary/neutral label from abnormal return."""

    if value is None or pd.isna(value):
        return None
    value = float(value)
    if value > threshold:
        return 1
    if value < -threshold:
        return 0
    return "neutral"


def validate_inputs(dataset: pd.DataFrame, price_path: Path) -> None:
    """Validate final real-data inputs."""

    required = {"ticker", "adjusted_event_date", "close_a", "close_a_plus_10"}
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise ValueError(f"Input dataset lacks required T+10 columns: {missing}")
    if "is_mock_price" in dataset.columns and dataset["is_mock_price"].fillna(False).astype(bool).any():
        raise ValueError("Input dataset marks mock prices. Refusing T+10 experiment.")
    if price_path.exists():
        price = pd.read_csv(price_path, usecols=lambda col: col in {"is_mock_price", "price_source"})
        if "is_mock_price" in price.columns and price["is_mock_price"].fillna(False).astype(bool).any():
            raise ValueError(f"Price file {price_path} contains mock prices. Refusing T+10 experiment.")


def build_dataset(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build full and binary T+10 datasets."""

    output = df.copy()
    output["adjusted_exright_trading_date"] = pd.to_datetime(output["adjusted_event_date"], errors="coerce")
    output["announcement_date_for_t10"] = pd.to_datetime(output.get("source_published_date"), errors="coerce")
    output["exright_after_or_on_announcement"] = (
        output["announcement_date_for_t10"].isna()
        | output["adjusted_exright_trading_date"].isna()
        | (output["adjusted_exright_trading_date"] >= output["announcement_date_for_t10"])
    )
    output["stock_return_T10"] = pd.to_numeric(output["close_a_plus_10"], errors="coerce") / pd.to_numeric(
        output["close_a"], errors="coerce"
    ).replace(0, pd.NA) - 1.0
    if "market_return_10d" in output.columns:
        output["market_return_T10"] = pd.to_numeric(output["market_return_10d"], errors="coerce")
    else:
        output["market_return_T10"] = pd.NA
    if "abnormal_return_10d" in output.columns:
        output["abnormal_return_T10"] = pd.to_numeric(output["abnormal_return_10d"], errors="coerce")
    else:
        output["abnormal_return_T10"] = output["stock_return_T10"] - output["market_return_T10"]
    output["label_T10"] = output["abnormal_return_T10"].apply(lambda value: label_with_neutral(value, threshold))
    output["label_T10_binary"] = output["label_T10"]
    output["t10_anchor_definition"] = "first_validated_exright_trading_date"
    output["t10_label_threshold"] = threshold

    usable = output.dropna(subset=["ticker", "adjusted_exright_trading_date", "close_a", "close_a_plus_10"]).copy()
    binary = usable[usable["label_T10_binary"].isin([0, 1])].copy()
    binary["label_T10_binary"] = binary["label_T10_binary"].astype(int)
    return usable, binary


def write_report(full: pd.DataFrame, binary: pd.DataFrame, threshold: float, path: Path) -> None:
    """Write T+10 dataset summary report."""

    label_distribution = binary["label_T10_binary"].value_counts().sort_index().to_dict()
    neutral_count = int((full["label_T10"].astype(str) == "neutral").sum())
    returns = pd.to_numeric(full["abnormal_return_T10"], errors="coerce")
    lines = [
        "# T+10 Ex-Right Dataset Report",
        "",
        "- input: `data/processed/ml_dataset_abnormal_full.csv`",
        "- anchor: first validated ex-right trading date (`adjusted_event_date`)",
        f"- neutral_threshold: `{threshold}`",
        f"- full_rows: {len(full)}",
        f"- binary_rows: {len(binary)}",
        f"- neutral_rows: {neutral_count}",
        f"- label_distribution: {label_distribution}",
        f"- abnormal_return_T10_min: {returns.min():.6f}",
        f"- abnormal_return_T10_median: {returns.median():.6f}",
        f"- abnormal_return_T10_max: {returns.max():.6f}",
        "",
        "No news crawling, LLM extraction, price crawling, or event-window rebuild was performed.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Build T+10 datasets."""

    args = parse_args()
    configure_logging()
    for path in [FULL_OUTPUT, BINARY_OUTPUT, REPORT_OUTPUT]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists. Re-run with --overwrite.")
    LOGGER.info("Loading %s", args.input)
    df = pd.read_csv(args.input)
    validate_inputs(df, args.price_data)
    full, binary = build_dataset(df, args.label_threshold)
    FULL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(FULL_OUTPUT, index=False)
    binary.to_csv(BINARY_OUTPUT, index=False)
    write_report(full, binary, args.label_threshold, REPORT_OUTPUT)
    print(f"t10_full_rows={len(full)}")
    print(f"t10_binary_rows={len(binary)}")
    print(f"t10_label_distribution={binary['label_T10_binary'].value_counts().sort_index().to_dict()}")
    print(f"t10_outputs={FULL_OUTPUT},{BINARY_OUTPUT},{REPORT_OUTPUT}")


if __name__ == "__main__":
    main()
