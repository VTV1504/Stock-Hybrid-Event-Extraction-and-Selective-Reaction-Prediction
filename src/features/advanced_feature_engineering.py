from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

LEAKAGE_PREFIXES = ("close_a_plus_", "post_return_", "stock_return_", "abnormal_return_", "label_")
LEAKAGE_COLUMNS = {
    "label_3d",
    "vnindex_return_3d",
    "vnindex_return_1d",
    "vnindex_return_5d",
    "vnindex_return_10d",
}
TEXT_METADATA_COLUMNS = {
    "source_url",
    "source_title",
    "event_description",
    "validation_errors",
    "raw_evidence",
    "event_id",
    "recovery_notes",
    "source_published_date",
    "ex_right_date",
    "record_date",
    "payment_date",
    "parsed_ex_right_date",
    "adjusted_event_date",
}

FEATURE_GROUPS: dict[str, list[str]] = {
    "baseline": [
        "ticker",
        "exchange",
        "company_name",
        "event_type",
        "ex_right_date",
        "record_date",
        "payment_date",
        "cash_dividend_rate",
        "cash_dividend_per_share",
        "stock_dividend_rate",
        "rights_ratio",
        "issue_price",
        "confidence",
        "ex_right_date_inferred",
        "ex_right_date_source",
        "validation_status",
        "extraction_method",
        "source_published_date",
        "ex_right_date_recovered",
        "date_recovery_confidence",
        "adjusted_event_date",
        "adjustment_direction",
        "close_a",
        "volume_a",
    ],
    "momentum": [
        "pre_return_1d",
        "pre_return_3d",
        "pre_return_5d",
        "pre_return_10d",
        "pre_return_20d",
        "rolling_mean_return_5d",
        "rolling_mean_return_10d",
    ],
    "volatility": [
        "rolling_volatility_5d",
        "rolling_volatility_10d",
        "rolling_volatility_20d",
    ],
    "event": [
        "dividend_yield",
        "stock_dividend_rate_normalized",
        "rights_issue_discount",
        "event_size_score",
        "event_is_cash_dividend",
        "event_is_stock_dividend",
        "event_is_rights_issue",
        "event_is_bonus_issue",
        "event_is_mixed_event",
    ],
    "volume": [
        "avg_volume_5d_before",
        "avg_volume_10d_before",
        "volume_ratio_1d",
        "volume_ratio_3d",
        "abnormal_volume_zscore",
    ],
    "market": [
        "vnindex_return_3d_before",
        "vnindex_return_5d_before",
        "abnormal_pre_return_3d",
        "abnormal_pre_return_5d",
    ],
    "timing": ["event_month", "event_quarter", "days_since_previous_event"],
}


def build_advanced_dataset(event_windows: pd.DataFrame, label_threshold: float = 0.0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create multi-horizon labels and advanced, leakage-safe tabular features."""

    df = event_windows.copy()
    df = add_future_returns_and_labels(df, label_threshold)
    df = add_momentum_features(df)
    df = add_volume_features(df)
    df = add_event_features(df)
    df = add_market_relative_features(df)
    df = add_timing_features(df)
    feature_columns = select_feature_columns(df)
    metadata = {
        "feature_columns": feature_columns,
        "target_columns": ["label_1d_binary", "label_3d_binary", "label_5d_binary", "label_10d_binary"],
        "target_return_columns": [
            "stock_return_1d",
            "stock_return_3d",
            "stock_return_5d",
            "stock_return_10d",
        ],
        "label_threshold": label_threshold,
        "feature_groups": FEATURE_GROUPS,
        "leakage_excluded_columns": sorted(set(find_leakage_columns(df)) | TEXT_METADATA_COLUMNS),
    }
    return df, metadata


def add_future_returns_and_labels(df: pd.DataFrame, label_threshold: float) -> pd.DataFrame:
    """Compute multi-horizon future returns and labels before any imputation."""

    output = df.copy()
    for horizon in [1, 3, 5, 10]:
        close_future = f"close_a_plus_{horizon}"
        return_col = f"stock_return_{horizon}d"
        output[return_col] = safe_return(output.get(close_future), output.get("close_a"))
        output[f"label_{horizon}d_binary"] = output[return_col].apply(
            lambda value: label_from_return(value, label_threshold)
        )
    return output


def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pre-event momentum and volatility features from available pre-event close points."""

    output = df.copy()
    close_a = output.get("close_a")
    for horizon in [1, 3, 5, 10, 20]:
        before_col = f"close_a_minus_{horizon}"
        output[f"pre_return_{horizon}d"] = safe_return(close_a, output.get(before_col))

    output["rolling_mean_return_5d"] = output[["pre_return_1d", "pre_return_3d", "pre_return_5d"]].mean(axis=1)
    output["rolling_mean_return_10d"] = output[
        ["pre_return_1d", "pre_return_3d", "pre_return_5d", "pre_return_10d"]
    ].mean(axis=1)
    output["rolling_volatility_5d"] = output[["pre_return_1d", "pre_return_3d", "pre_return_5d"]].std(axis=1)
    output["rolling_volatility_10d"] = output[
        ["pre_return_1d", "pre_return_3d", "pre_return_5d", "pre_return_10d"]
    ].std(axis=1)
    output["rolling_volatility_20d"] = output[
        ["pre_return_1d", "pre_return_3d", "pre_return_5d", "pre_return_10d", "pre_return_20d"]
    ].std(axis=1)
    return output


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add volume anomaly features from available pre-event volume points."""

    output = df.copy()
    for col in ["volume_a_minus_5", "volume_a_minus_1", "volume_a", "volume_a_plus_3"]:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce")
    output["avg_volume_5d_before"] = output[["volume_a_minus_5", "volume_a_minus_1"]].mean(axis=1)
    output["avg_volume_10d_before"] = output["avg_volume_5d_before"]
    output["volume_ratio_1d"] = safe_ratio(output.get("volume_a"), output.get("volume_a_minus_1"))
    output["volume_ratio_3d"] = safe_ratio(output.get("volume_a"), output.get("avg_volume_5d_before"))
    vol_std = output[["volume_a_minus_5", "volume_a_minus_1"]].std(axis=1).replace(0, pd.NA)
    output["abnormal_volume_zscore"] = (
        pd.to_numeric(output.get("volume_a"), errors="coerce") - output["avg_volume_5d_before"]
    ) / vol_std
    return output


def add_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add event-intensity and event-type-aware features."""

    output = df.copy()
    close_a = pd.to_numeric(output.get("close_a"), errors="coerce").replace(0, pd.NA)
    cash_rate = pd.to_numeric(output.get("cash_dividend_rate"), errors="coerce")
    cash_per_share = pd.to_numeric(output.get("cash_dividend_per_share"), errors="coerce")
    stock_rate = pd.to_numeric(output.get("stock_dividend_rate"), errors="coerce")
    issue_price = pd.to_numeric(output.get("issue_price"), errors="coerce")
    output["dividend_yield"] = cash_rate.fillna(cash_per_share / close_a)
    output["stock_dividend_rate_normalized"] = stock_rate
    output["rights_issue_discount"] = (close_a - issue_price) / close_a
    output["event_size_score"] = (
        output["dividend_yield"].fillna(0)
        + output["stock_dividend_rate_normalized"].fillna(0)
        + output["rights_issue_discount"].clip(lower=0).fillna(0)
    )

    event_type = output.get("event_type", pd.Series("", index=output.index)).astype(str)
    output["event_is_cash_dividend"] = event_type.eq("cash_dividend").astype(int)
    output["event_is_stock_dividend"] = event_type.eq("stock_dividend").astype(int)
    output["event_is_rights_issue"] = event_type.eq("rights_issue").astype(int)
    output["event_is_bonus_issue"] = event_type.eq("bonus_issue").astype(int)
    output["event_is_mixed_event"] = event_type.isin(["mixed_dividend", "mixed_event"]).astype(int)
    return output


def add_market_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add market-relative features when VNINDEX columns are present."""

    output = df.copy()
    for col in [
        "vnindex_return_3d_before",
        "vnindex_return_5d_before",
        "abnormal_pre_return_3d",
        "abnormal_pre_return_5d",
    ]:
        output[col] = pd.NA
    if "vnindex_pre_return_3d" in output.columns:
        output["vnindex_return_3d_before"] = output["vnindex_pre_return_3d"]
        output["abnormal_pre_return_3d"] = output["pre_return_3d"] - output["vnindex_return_3d_before"]
    if "vnindex_pre_return_5d" in output.columns:
        output["vnindex_return_5d_before"] = output["vnindex_pre_return_5d"]
        output["abnormal_pre_return_5d"] = output["pre_return_5d"] - output["vnindex_return_5d_before"]
    return output


def add_timing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add event timing and repeated-event context features."""

    output = df.copy()
    event_dates = pd.to_datetime(output.get("adjusted_event_date"), errors="coerce")
    output["event_month"] = event_dates.dt.month
    output["event_quarter"] = event_dates.dt.quarter
    output = output.sort_values(["ticker", "adjusted_event_date"], na_position="last").reset_index(drop=True)
    output["days_since_previous_event"] = (
        output.groupby("ticker")["adjusted_event_date"]
        .transform(lambda values: pd.to_datetime(values, errors="coerce").diff().dt.days)
    )
    return output


def safe_return(numerator: pd.Series | None, denominator: pd.Series | None) -> pd.Series:
    """Compute numerator / denominator - 1 preserving missing values."""

    if numerator is None or denominator is None:
        return pd.Series(pd.NA)
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce").replace(0, pd.NA)
    return num / den - 1.0


def safe_ratio(numerator: pd.Series | None, denominator: pd.Series | None) -> pd.Series:
    """Compute numerator / denominator preserving missing values."""

    if numerator is None or denominator is None:
        return pd.Series(pd.NA)
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce").replace(0, pd.NA)
    return num / den


def label_from_return(value: Any, threshold: float) -> int | str | None:
    """Convert return to positive/negative/neutral label."""

    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    if numeric > threshold:
        return 1
    if numeric < -threshold:
        return 0
    return "neutral"


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Select leakage-safe input features."""

    excluded = set(find_leakage_columns(df)) | TEXT_METADATA_COLUMNS
    return [column for column in df.columns if column not in excluded and df[column].notna().any()]


def find_leakage_columns(df: pd.DataFrame) -> list[str]:
    """Find future/target columns that must never be model inputs."""

    leakage = set(LEAKAGE_COLUMNS)
    for column in df.columns:
        if column.startswith(LEAKAGE_PREFIXES):
            leakage.add(column)
    return sorted(leakage)


def write_feature_distribution_report(df: pd.DataFrame, feature_columns: list[str], path: str | Path) -> None:
    """Write feature distribution and correlation sanity checks."""

    numeric = df[feature_columns].select_dtypes(include=["number", "bool"]).copy()
    summary = numeric.describe().T[["mean", "std", "min", "max"]] if not numeric.empty else pd.DataFrame()
    missing = df[feature_columns].isna().mean().rename("missing_ratio")
    skew = numeric.skew(numeric_only=True).rename("skewness") if not numeric.empty else pd.Series(dtype=float)
    report = summary.join(missing, how="outer").join(skew, how="outer")
    near_constant = []
    for column in feature_columns:
        nunique = df[column].nunique(dropna=True)
        if nunique <= 1:
            near_constant.append(column)

    correlated_pairs = []
    if len(numeric.columns) >= 2:
        corr = numeric.corr().abs()
        for idx, col_a in enumerate(corr.columns):
            for col_b in corr.columns[idx + 1 :]:
                value = corr.loc[col_a, col_b]
                if pd.notna(value) and value > 0.95:
                    correlated_pairs.append({"feature_a": col_a, "feature_b": col_b, "abs_corr": value})
    corr_frame = pd.DataFrame(correlated_pairs).sort_values("abs_corr", ascending=False) if correlated_pairs else pd.DataFrame()

    report_frame = report.reset_index()
    report_frame.columns = ["feature"] + list(report_frame.columns[1:])
    lines = ["# Feature Distribution Report", "", "## Numeric Summary", "", dataframe_to_markdown(report_frame.head(120))]
    lines.extend(["", "## Near-Constant Features", ""])
    lines.extend([f"- `{col}`" for col in near_constant] or ["- None"])
    lines.extend(["", "## Highly Correlated Pairs (>0.95)", ""])
    lines.append(dataframe_to_markdown(corr_frame.head(80)) if not corr_frame.empty else "- None")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render DataFrame as markdown without optional tabulate dependency."""

    if df.empty:
        return "_No rows_"
    frame = df.copy().astype(str)
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[col]).replace("\n", " ") for col in headers) + " |")
    return "\n".join(lines)


def write_dataset_with_metadata(
    df: pd.DataFrame,
    metadata: dict[str, Any],
    dataset_path: str | Path = "data/processed/ml_dataset_multi_horizon.csv",
    metadata_path: str | Path = "data/processed/ml_feature_metadata.json",
) -> None:
    """Persist multi-horizon dataset and metadata."""

    Path(dataset_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataset_path, index=False, encoding="utf-8")
    Path(metadata_path).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
