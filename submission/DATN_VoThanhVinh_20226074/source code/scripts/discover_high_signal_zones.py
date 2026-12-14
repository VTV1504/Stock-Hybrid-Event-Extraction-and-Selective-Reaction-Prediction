"""Discover high-signal event subsets and market regimes."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_research_xgboost import select_feature_columns, train_experiment  # noqa: E402

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost on high-signal subset candidates.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_full.csv"))
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=180)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def quantile_filter(df: pd.DataFrame, column: str, q: float, high: bool = True) -> pd.Series:
    values = pd.to_numeric(df[column], errors="coerce")
    cutoff = values.quantile(q)
    return values >= cutoff if high else values <= cutoff


def add_market_regime(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    pre = pd.to_numeric(output.get("market_pre_return_10d"), errors="coerce")
    vol = pd.to_numeric(output.get("rolling_volatility_20d"), errors="coerce")
    output["market_regime"] = "sideways"
    output.loc[pre > 0.02, "market_regime"] = "bullish"
    output.loc[pre < -0.02, "market_regime"] = "bearish"
    high_vol_cutoff = vol.quantile(0.75)
    low_vol_cutoff = vol.quantile(0.25)
    output["volatility_regime"] = "mid_volatility"
    output.loc[vol >= high_vol_cutoff, "volatility_regime"] = "high_volatility"
    output.loc[vol <= low_vol_cutoff, "volatility_regime"] = "low_volatility"
    return output


def candidate_masks(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    candidates: list[tuple[str, pd.Series]] = [("all_events", pd.Series(True, index=df.index))]
    for event_type in df["event_type"].dropna().unique():
        candidates.append((f"event_type={event_type}", df["event_type"].eq(event_type)))
    for column in [
        "dividend_yield",
        "abnormal_volume_zscore",
        "volume_spike_ratio",
        "event_size_score",
        "confidence",
        "event_signal_score",
    ]:
        candidates.append((f"{column}_top25", quantile_filter(df, column, 0.75, True)))
        candidates.append((f"{column}_top50", quantile_filter(df, column, 0.50, True)))
    for column in ["rolling_volatility_10d", "rolling_volatility_20d"]:
        candidates.append((f"{column}_low25", quantile_filter(df, column, 0.25, False)))
        candidates.append((f"{column}_high25", quantile_filter(df, column, 0.75, True)))
    candidates.extend(
        [
            ("bullish_pretrend", df["bullish_pretrend"].eq(1)),
            ("bearish_pretrend", df["bearish_pretrend"].eq(1)),
            ("sideways_pretrend", df["sideways_pretrend"].eq(1)),
            ("mixed_low_volatility", df["event_type"].eq("mixed_dividend") & df["volatility_regime"].eq("low_volatility")),
            ("mixed_high_volume", df["event_type"].eq("mixed_dividend") & quantile_filter(df, "volume_spike_ratio", 0.75, True)),
            ("mixed_high_event_size", df["event_type"].eq("mixed_dividend") & quantile_filter(df, "event_size_score", 0.75, True)),
            ("mixed_bullish_pretrend", df["event_type"].eq("mixed_dividend") & df["bullish_pretrend"].eq(1)),
            ("mixed_bearish_pretrend", df["event_type"].eq("mixed_dividend") & df["bearish_pretrend"].eq(1)),
        ]
    )
    for regime in ["bullish", "bearish", "sideways"]:
        candidates.append((f"market_regime={regime}", df["market_regime"].eq(regime)))
    for regime in ["high_volatility", "low_volatility"]:
        candidates.append((f"volatility_regime={regime}", df["volatility_regime"].eq(regime)))
    return candidates


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Path("reports").mkdir(exist_ok=True)
    df = add_market_regime(pd.read_csv(args.dataset))
    features = select_feature_columns(df)
    target = f"label_abnormal_{args.horizon}d"
    rows = []
    regime_rows = []
    for name, mask in candidate_masks(df):
        subset = df[mask].copy()
        binary_count = int(subset[target].isin([0, 1, "0", "1"]).sum())
        if binary_count < args.min_samples:
            continue
        metric, _, _, _, _ = train_experiment(
            subset,
            features,
            target,
            args.horizon,
            f"zone_{name}",
            args.random_state,
            save_model=False,
        )
        if not metric:
            continue
        class_counts = subset[target].value_counts(dropna=False).to_dict()
        row = {
            "subset_name": name,
            "sample_count": binary_count,
            "coverage_ratio": binary_count / max(int(df[target].isin([0, 1, "0", "1"]).sum()), 1),
            "accuracy": metric["accuracy"],
            "balanced_accuracy": metric["balanced_accuracy"],
            "f1": metric["f1"],
            "roc_auc": metric["roc_auc"],
            "threshold": metric["threshold"],
            "class_balance": f"pos={class_counts.get(1, 0) + class_counts.get('1', 0)}, neg={class_counts.get(0, 0) + class_counts.get('0', 0)}",
        }
        rows.append(row)
        if name.startswith("market_regime") or name.startswith("volatility_regime"):
            regime_rows.append(row)
        LOGGER.info("%s accuracy=%.3f auc=%.3f", name, row["accuracy"], row["roc_auc"])
    results = pd.DataFrame(rows).sort_values(["accuracy", "roc_auc", "balanced_accuracy"], ascending=False)
    results.to_csv("reports/high_signal_zone_results.csv", index=False)
    pd.DataFrame(regime_rows).sort_values(["accuracy", "roc_auc"], ascending=False).to_csv(
        "reports/market_regime_results.csv", index=False
    )


if __name__ == "__main__":
    main()
