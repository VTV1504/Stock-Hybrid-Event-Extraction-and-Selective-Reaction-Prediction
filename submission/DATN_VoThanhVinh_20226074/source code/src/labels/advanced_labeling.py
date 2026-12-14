"""Advanced return labeling for event-driven stock datasets.

The module keeps existing directional labels intact and adds abnormal-return
labels with an explicit neutral zone. When official VNINDEX prices are not
available, it uses an equal-weighted market proxy derived from the available
price universe and records that choice in metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

HORIZONS = (1, 3, 5, 10)
VNINDEX_TICKERS = {"VNINDEX", "VN-INDEX", "^VNINDEX"}


@dataclass(frozen=True)
class LabelingMetadata:
    """Metadata describing the market benchmark used for abnormal labels."""

    benchmark_source: str
    neutral_threshold: float
    horizons: tuple[int, ...] = HORIZONS


def build_abnormal_label_dataset(
    dataset: pd.DataFrame,
    price_data: pd.DataFrame,
    neutral_threshold: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame, LabelingMetadata]:
    """Add abnormal returns and binary labels with a neutral zone.

    Parameters
    ----------
    dataset:
        Multi-horizon event dataset containing `adjusted_event_date`,
        `close_a`, and `close_a_plus_X` columns.
    price_data:
        Daily OHLCV data used to build VNINDEX returns or an equal-weighted
        market proxy.
    neutral_threshold:
        Absolute abnormal return threshold. Values inside +/- threshold are
        assigned to the neutral class and excluded from the binary dataset.
    """

    full = dataset.copy()
    market, benchmark_source = build_market_benchmark(price_data)
    full["adjusted_event_date"] = pd.to_datetime(full["adjusted_event_date"], errors="coerce")
    for horizon in HORIZONS:
        stock_col = f"stock_return_{horizon}d"
        if stock_col not in full.columns:
            full[stock_col] = safe_return(full.get(f"close_a_plus_{horizon}"), full.get("close_a"))
        market_col = f"market_return_{horizon}d"
        market_pre_col = f"market_pre_return_{horizon}d"
        abnormal_col = f"abnormal_return_{horizon}d"
        label_col = f"label_abnormal_{horizon}d"
        horizon_market = market[["date", market_col, market_pre_col]].copy()
        full = full.merge(horizon_market, how="left", left_on="adjusted_event_date", right_on="date")
        full = full.drop(columns=["date"])
        full[abnormal_col] = pd.to_numeric(full[stock_col], errors="coerce") - pd.to_numeric(
            full[market_col], errors="coerce"
        )
        full[label_col] = full[abnormal_col].apply(lambda value: label_with_neutral_zone(value, neutral_threshold))

    binary = full[full["label_abnormal_3d"].isin([0, 1])].copy()
    metadata = LabelingMetadata(benchmark_source=benchmark_source, neutral_threshold=neutral_threshold)
    return full, binary, metadata


def build_market_benchmark(price_data: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Return market forward returns by date for all configured horizons."""

    prices = price_data.copy()
    prices["ticker"] = prices["ticker"].astype(str).str.upper().str.strip()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = prices.dropna(subset=["date", "close"])
    vnindex = prices[prices["ticker"].isin(VNINDEX_TICKERS)].copy()
    if not vnindex.empty:
        benchmark = vnindex.sort_values("date").drop_duplicates("date", keep="last")[["date", "close"]].copy()
        source = "vnindex"
    else:
        daily = prices.sort_values(["ticker", "date"]).copy()
        daily["daily_return"] = daily.groupby("ticker")["close"].pct_change()
        market_return = daily.groupby("date")["daily_return"].mean().fillna(0.0).sort_index()
        benchmark = pd.DataFrame({"date": market_return.index, "close": (1.0 + market_return).cumprod().values})
        source = "equal_weighted_price_universe_proxy"

    benchmark = benchmark.sort_values("date").reset_index(drop=True)
    for horizon in HORIZONS:
        benchmark[f"market_return_{horizon}d"] = benchmark["close"].shift(-horizon) / benchmark["close"] - 1.0
        benchmark[f"market_pre_return_{horizon}d"] = benchmark["close"] / benchmark["close"].shift(horizon) - 1.0
    columns = ["date"]
    for horizon in HORIZONS:
        columns.extend([f"market_return_{horizon}d", f"market_pre_return_{horizon}d"])
    return benchmark[columns], source


def add_research_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add additional leakage-safe features for research modeling."""

    output = df.copy()
    for horizon in [3, 5, 10]:
        output[f"abnormal_pre_return_{horizon}d"] = pd.to_numeric(
            output.get(f"pre_return_{horizon}d"), errors="coerce"
        ) - pd.to_numeric(output.get(f"market_pre_return_{horizon}d"), errors="coerce")
    output["volume_spike_ratio"] = safe_ratio(output.get("volume_a"), output.get("avg_volume_10d_before"))
    output["rolling_volume_zscore"] = output.get("abnormal_volume_zscore")
    pre_5d = pd.to_numeric(output.get("pre_return_5d"), errors="coerce")
    vol_10d = pd.to_numeric(output.get("rolling_volatility_10d"), errors="coerce")
    output["bullish_pretrend"] = (pre_5d > 0.02).astype(int)
    output["bearish_pretrend"] = (pre_5d < -0.02).astype(int)
    output["sideways_pretrend"] = (pre_5d.abs() <= 0.02).astype(int)
    output["sharpe_like_pretrend"] = pre_5d / vol_10d.replace(0, pd.NA)
    output["risk_adjusted_pre_return"] = output["sharpe_like_pretrend"]
    output = add_event_surprise_features(output)
    output["event_signal_score"] = compute_event_signal_score(output)
    return output


def add_event_surprise_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compare current dividend intensity with past events for the same ticker."""

    output = df.copy()
    output["event_date_for_history"] = pd.to_datetime(output.get("adjusted_event_date"), errors="coerce")
    output = output.sort_values(["ticker", "event_date_for_history"]).reset_index(drop=True)
    intensity = pd.to_numeric(output.get("event_size_score"), errors="coerce")
    output["current_dividend_vs_historical_avg"] = intensity - intensity.groupby(output["ticker"]).transform(
        lambda series: series.expanding().mean().shift(1)
    )
    output["current_dividend_vs_last_event"] = intensity - intensity.groupby(output["ticker"]).shift(1)
    output = output.drop(columns=["event_date_for_history"])
    return output


def compute_event_signal_score(df: pd.DataFrame) -> pd.Series:
    """Create a simple event-strength score from pre-event observable signals."""

    components = pd.DataFrame(index=df.index)
    for column in [
        "dividend_yield",
        "abnormal_volume_zscore",
        "event_size_score",
        "rights_issue_discount",
        "rolling_volatility_10d",
    ]:
        values = pd.to_numeric(df.get(column), errors="coerce")
        components[column] = robust_minmax(values)
    return components.mean(axis=1)


def robust_minmax(values: pd.Series) -> pd.Series:
    """Scale a numeric series to 0..1 using 1st and 99th percentiles."""

    numeric = pd.to_numeric(values, errors="coerce")
    low = numeric.quantile(0.01)
    high = numeric.quantile(0.99)
    if pd.isna(low) or pd.isna(high) or high == low:
        return pd.Series(0.0, index=numeric.index)
    return ((numeric.clip(low, high) - low) / (high - low)).fillna(0.0)


def label_with_neutral_zone(value: Any, threshold: float) -> int | str | None:
    """Map abnormal return to positive, negative, or neutral."""

    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    if numeric > threshold:
        return 1
    if numeric < -threshold:
        return 0
    return "neutral"


def safe_return(numerator: pd.Series | None, denominator: pd.Series | None) -> pd.Series:
    """Compute numerator / denominator - 1 preserving missing values."""

    if numerator is None or denominator is None:
        return pd.Series(dtype=float)
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce").replace(0, pd.NA)
    return num / den - 1.0


def safe_ratio(numerator: pd.Series | None, denominator: pd.Series | None) -> pd.Series:
    """Compute numerator / denominator preserving missing values."""

    if numerator is None or denominator is None:
        return pd.Series(dtype=float)
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce").replace(0, pd.NA)
    return num / den


def write_abnormal_label_distribution(df: pd.DataFrame, metadata: LabelingMetadata, path: str | Path) -> None:
    """Write abnormal-label distribution report."""

    lines = [
        "# Abnormal Label Distribution",
        "",
        f"- benchmark_source: `{metadata.benchmark_source}`",
        f"- neutral_threshold: `{metadata.neutral_threshold}`",
        "",
    ]
    for horizon in HORIZONS:
        label_col = f"label_abnormal_{horizon}d"
        return_col = f"abnormal_return_{horizon}d"
        counts = df[label_col].value_counts(dropna=False).to_dict()
        returns = pd.to_numeric(df[return_col], errors="coerce")
        pos = counts.get(1, 0) + counts.get("1", 0)
        neg = counts.get(0, 0) + counts.get("0", 0)
        total = pos + neg + counts.get("neutral", 0)
        lines.extend(
            [
                f"## {horizon}d",
                "",
                f"- positive_count: {pos}",
                f"- negative_count: {neg}",
                f"- neutral_count: {counts.get('neutral', 0)}",
                f"- positive_ratio: {pos / total if total else 0:.4f}",
                f"- negative_ratio: {neg / total if total else 0:.4f}",
                f"- abnormal_return_min: {returns.min():.6f}",
                f"- abnormal_return_median: {returns.median():.6f}",
                f"- abnormal_return_max: {returns.max():.6f}",
                "",
            ]
        )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
