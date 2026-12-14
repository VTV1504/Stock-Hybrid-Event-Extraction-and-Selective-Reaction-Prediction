from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

FUTURE_CLOSE_COLUMNS = [
    "close_a_plus_1",
    "close_a_plus_3",
    "close_a_plus_5",
    "close_a_plus_10",
]
FUTURE_RETURN_COLUMNS = [
    "stock_return_1d",
    "stock_return_3d",
    "stock_return_5d",
    "stock_return_10d",
    "post_return_1d",
    "post_return_3d",
    "post_return_5d",
    "post_return_10d",
    "vnindex_return_3d",
    "abnormal_return_3d",
]
LABEL_COLUMNS = ["label_1d_binary", "label_3d_binary", "label_5d_binary", "label_3d_abnormal"]
TEXT_METADATA_COLUMNS = {"source_url", "source_title", "event_description", "validation_errors", "raw_evidence"}


def build_ml_datasets(
    event_windows: pd.DataFrame,
    price_data: pd.DataFrame | None = None,
    label_threshold: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build full and binary ML datasets with leakage-safe feature metadata."""

    full = event_windows.copy()
    if full.empty:
        metadata = build_metadata([], label_threshold)
        return full, full.copy(), metadata

    full = compute_future_returns(full)
    full = add_market_adjusted_target(full, price_data, label_threshold)
    full["label_1d_binary"] = full["stock_return_1d"].apply(lambda value: label_from_return(value, label_threshold))
    full["label_3d_binary"] = full["stock_return_3d"].apply(lambda value: label_from_return(value, label_threshold))
    full["label_5d_binary"] = full["stock_return_5d"].apply(lambda value: label_from_return(value, label_threshold))
    full["label_3d_neutral"] = full["label_3d_binary"].eq("neutral")

    required = ["close_a", "ticker", "event_type", "label_3d_binary"]
    full = full.dropna(subset=[column for column in required if column in full.columns])
    binary = full[full["label_3d_binary"].isin([0, 1, "0", "1"])].copy()
    if not binary.empty:
        binary["label_3d_binary"] = binary["label_3d_binary"].astype(int)

    feature_columns = select_feature_columns(full)
    full = impute_feature_columns(full, feature_columns)
    binary = impute_feature_columns(binary, feature_columns)
    metadata = build_metadata(
        feature_columns,
        label_threshold,
        uses_mock_price_data=detect_mock_price_data(price_data, full),
    )
    return full, binary, metadata


def compute_future_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute future stock returns before any feature imputation."""

    output = df.copy()
    for offset in [1, 3, 5, 10]:
        close_future = f"close_a_plus_{offset}"
        stock_return = f"stock_return_{offset}d"
        output[stock_return] = compute_return_series(output.get("close_a"), output.get(close_future))
        output[f"post_return_{offset}d"] = output[stock_return]
    return output


def compute_return_series(close_a: pd.Series | None, close_future: pd.Series | None) -> pd.Series:
    """Compute return series, preserving NaN for missing future values."""

    if close_a is None or close_future is None:
        return pd.Series(pd.NA)
    base = pd.to_numeric(close_a, errors="coerce")
    future = pd.to_numeric(close_future, errors="coerce")
    return future / base - 1.0


def label_from_return(value: Any, threshold: float) -> int | str | None:
    """Convert a return to binary label or neutral using a symmetric threshold."""

    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    if numeric > threshold:
        return 1
    if numeric < -threshold:
        return 0
    return "neutral"


def add_market_adjusted_target(
    df: pd.DataFrame,
    price_data: pd.DataFrame | None,
    label_threshold: float,
) -> pd.DataFrame:
    """Add VNINDEX-adjusted return and label when market data is available."""

    output = df.copy()
    output["vnindex_return_3d"] = pd.NA
    output["abnormal_return_3d"] = pd.NA
    output["label_3d_abnormal"] = pd.NA
    if price_data is None or price_data.empty:
        return output

    prices = price_data.copy()
    if "ticker" not in prices.columns or "date" not in prices.columns:
        return output
    prices["ticker_norm"] = prices["ticker"].astype(str).str.strip().str.upper()
    vnindex = prices[prices["ticker_norm"].isin({"VNINDEX", "VN-INDEX"})].copy()
    if vnindex.empty:
        LOGGER.info("VNINDEX data not found in price_data. Skipping market-adjusted target.")
        return output

    vnindex["date"] = pd.to_datetime(vnindex["date"], errors="coerce").dt.normalize()
    vnindex = vnindex.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    returns_by_date: dict[pd.Timestamp, float] = {}
    for idx, row in vnindex.iterrows():
        future_idx = idx + 3
        if future_idx >= len(vnindex):
            continue
        close_a = pd.to_numeric(row.get("close"), errors="coerce")
        close_future = pd.to_numeric(vnindex.loc[future_idx, "close"], errors="coerce")
        if pd.isna(close_a) or pd.isna(close_future) or close_a == 0:
            continue
        returns_by_date[row["date"]] = float(close_future) / float(close_a) - 1.0

    event_dates = pd.to_datetime(output.get("adjusted_event_date"), errors="coerce").dt.normalize()
    output["vnindex_return_3d"] = event_dates.map(returns_by_date)
    output["abnormal_return_3d"] = output["stock_return_3d"] - output["vnindex_return_3d"]
    output["label_3d_abnormal"] = output["abnormal_return_3d"].apply(
        lambda value: label_from_return(value, label_threshold)
    )
    return output


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Select feature columns while excluding future target/leakage columns."""

    excluded = set(build_leakage_columns(df)) | TEXT_METADATA_COLUMNS
    return [column for column in df.columns if column not in excluded]


def build_leakage_columns(df: pd.DataFrame | None = None) -> list[str]:
    """Return columns that must not be used as model inputs."""

    leakage = set(FUTURE_CLOSE_COLUMNS + FUTURE_RETURN_COLUMNS + LABEL_COLUMNS + ["label_3d"])
    if df is not None:
        leakage.update(column for column in df.columns if column.startswith("close_a_plus_"))
        leakage.update(column for column in df.columns if column.startswith("stock_return_"))
        leakage.update(column for column in df.columns if column.startswith("post_return_"))
        leakage.update(column for column in df.columns if column.startswith("label_"))
    return sorted(leakage)


def impute_feature_columns(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Impute feature inputs only; target and future columns are untouched."""

    output = df.copy()
    for column in feature_columns:
        if column not in output.columns:
            continue
        if pd.api.types.is_numeric_dtype(output[column]):
            median = output[column].median() if output[column].notna().any() else 0
            output[column] = output[column].fillna(0 if pd.isna(median) else median)
        else:
            output[column] = output[column].fillna("unknown")
    return output


def detect_mock_price_data(price_data: pd.DataFrame | None, dataset: pd.DataFrame | None = None) -> bool:
    """Detect explicit or strongly suspicious mock price data markers."""

    for frame in [price_data, dataset]:
        if frame is None or frame.empty or "is_mock_price" not in frame.columns:
            continue
        if frame["is_mock_price"].astype(str).str.lower().isin({"true", "1", "yes"}).any():
            return True
    if price_data is None or price_data.empty or not {"ticker", "date", "close"}.issubset(price_data.columns):
        return False
    prices = price_data.copy()
    prices["ticker"] = prices["ticker"].astype(str).str.upper()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = prices.dropna(subset=["ticker", "date", "close"]).sort_values(["ticker", "date"])
    if prices.empty:
        return False
    monotonic = prices.groupby("ticker")["close"].apply(lambda values: values.is_monotonic_increasing)
    if monotonic.empty:
        return False
    if float(monotonic.mean()) > 0.5:
        return True
    grouped = prices.groupby("ticker")
    row_counts = grouped.size()
    uniform_row_count = row_counts.nunique() == 1
    date_ranges = grouped["date"].agg(["min", "max"])
    uniform_date_range = date_ranges["min"].nunique() == 1 and date_ranges["max"].nunique() == 1
    prices["daily_return"] = grouped["close"].pct_change()
    ratios = prices.groupby("ticker")["daily_return"].apply(lambda values: (values.dropna() > 0).mean())
    uniform_positive_ratio = bool(ratios.notna().any() and ratios.std() < 1e-12 and ratios.median() > 0.75)
    volume_monotonic_ratio = 0.0
    if "volume" in prices.columns:
        volume_monotonic_ratio = float(
            prices.groupby("ticker")["volume"].apply(lambda values: values.is_monotonic_increasing).mean()
        )
    return uniform_row_count and uniform_date_range and uniform_positive_ratio and volume_monotonic_ratio > 0.9


def build_metadata(
    feature_columns: list[str],
    label_threshold: float,
    uses_mock_price_data: bool = False,
) -> dict[str, Any]:
    """Build model feature metadata."""

    return {
        "feature_columns": feature_columns,
        "target_column": "label_3d_binary",
        "target_return_column": "stock_return_3d",
        "leakage_excluded_columns": build_leakage_columns(),
        "neutral_filter_rule": (
            f"Rows with -{label_threshold} <= stock_return_3d <= {label_threshold} "
            "are neutral and excluded from ml_dataset_binary.csv."
        ),
        "label_threshold": label_threshold,
        "recommended_training_dataset": "data/processed/ml_dataset_binary.csv",
        "uses_mock_price_data": uses_mock_price_data,
    }


def write_ml_outputs(
    full: pd.DataFrame,
    binary: pd.DataFrame,
    metadata: dict[str, Any],
    full_path: str | Path = "data/processed/ml_dataset_full.csv",
    binary_path: str | Path = "data/processed/ml_dataset_binary.csv",
    metadata_path: str | Path = "data/processed/ml_feature_metadata.json",
) -> None:
    """Write full dataset, binary dataset, and metadata."""

    for path, frame in [(Path(full_path), full), (Path(binary_path), binary)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, encoding="utf-8")
    meta_path = Path(metadata_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
