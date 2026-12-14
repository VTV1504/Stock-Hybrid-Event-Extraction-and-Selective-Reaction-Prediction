"""Train final baseline models for thesis comparison.

This script reads only final validated real-data datasets. It does not crawl
news, run extraction, collect prices, or rebuild event windows.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.tabular_training import (  # noqa: E402
    dataframe_to_markdown,
    save_bar_chart,
    train_baselines_for_subsets,
    validate_real_dataset,
    write_markdown_report,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_DATASET = Path("data/processed/ml_dataset_abnormal_binary.csv")
DEFAULT_PRICE_DATA = Path("data/raw/price_data.csv")
TARGET = "label_abnormal_3d"
REPORTS_DIR = Path("reports")
ASSET_DIR = Path("reports/thesis_assets")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Train thesis baseline models on final abnormal-return dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--price-data", type=Path, default=DEFAULT_PRICE_DATA)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--min-samples", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    """Configure logging."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    """Run baseline training and write thesis assets."""

    args = parse_args()
    configure_logging()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading final binary dataset: %s", args.dataset)
    df = pd.read_csv(args.dataset)
    if args.target not in df.columns:
        raise ValueError(f"Target column not found: {args.target}")
    df = df[df[args.target].isin([0, 1, "0", "1"])].copy()
    df[args.target] = df[args.target].astype(int)
    validate_real_dataset(df, price_path=args.price_data, target_column=args.target)

    LOGGER.info("Training baseline models on required subsets")
    subset_results = train_baselines_for_subsets(
        df,
        target_column=args.target,
        min_samples=args.min_samples,
        include_xgboost=True,
        random_state=args.random_state,
    )

    all_baselines = subset_results[subset_results["subset"].eq("all_events_full")].copy()
    comparison = all_baselines[
        [
            "model",
            "status",
            "samples",
            "coverage",
            "accuracy",
            "precision",
            "recall",
            "F1",
            "ROC-AUC",
            "split_method",
            "reason",
        ]
    ].copy()
    comparison["source"] = "trained_now_same_dataset_split"

    subset_comparison = subset_results.copy()
    subset_comparison["source"] = "trained_now_same_dataset_split"

    comparison.to_csv(REPORTS_DIR / "baseline_model_comparison.csv", index=False)
    subset_comparison.to_csv(REPORTS_DIR / "baseline_subset_comparison.csv", index=False)
    comparison.to_csv(ASSET_DIR / "table_baseline_model_comparison.csv", index=False)
    subset_comparison.to_csv(ASSET_DIR / "table_baseline_subset_comparison.csv", index=False)

    (ASSET_DIR / "table_baseline_model_comparison.md").write_text(
        dataframe_to_markdown(comparison), encoding="utf-8"
    )
    (ASSET_DIR / "table_baseline_subset_comparison.md").write_text(
        dataframe_to_markdown(subset_comparison), encoding="utf-8"
    )
    write_markdown_report(
        REPORTS_DIR / "baseline_model_comparison.md",
        "Baseline Model Comparison",
        comparison,
        [
            "All baseline rows are trained on `data/processed/ml_dataset_abnormal_binary.csv`.",
            "XGBoost is retrained in this table on the same dataset, feature set, and split as the baselines.",
            "No archive/mock/demo files are used.",
        ],
    )
    write_markdown_report(
        REPORTS_DIR / "baseline_subset_comparison.md",
        "Baseline Subset Comparison",
        subset_comparison,
        [
            "Subsets are restricted to all_events_full, cash_dividend, rights_issue, mixed_event_bearish_pretrend, and bearish_pretrend.",
            "Random split rows, if any, are reference only and marked in split_method.",
        ],
    )

    save_bar_chart(
        comparison,
        ASSET_DIR / "chart_baseline_model_comparison_accuracy.png",
        "accuracy",
        "Baseline Model Accuracy",
    )
    save_bar_chart(
        comparison,
        ASSET_DIR / "chart_baseline_model_comparison_roc_auc.png",
        "ROC-AUC",
        "Baseline Model ROC-AUC",
    )
    trained_subset_rows = subset_comparison[subset_comparison["status"].isin(["trained", "reference"])].copy()
    save_bar_chart(
        trained_subset_rows,
        ASSET_DIR / "chart_baseline_subset_accuracy.png",
        "accuracy",
        "Baseline Subset Accuracy",
    )

    LOGGER.info("Baseline rows written: %s", len(comparison))
    LOGGER.info("Subset comparison rows written: %s", len(subset_comparison))
    if (comparison["model"].eq("LightGBM") & comparison["status"].eq("skipped")).any():
        LOGGER.warning("LightGBM unavailable. Install with: pip install lightgbm")
    print(f"baseline_rows={len(comparison)}")
    print(f"baseline_subset_rows={len(subset_comparison)}")
    print("baseline_outputs=reports/baseline_model_comparison.csv,reports/baseline_subset_comparison.csv")


if __name__ == "__main__":
    main()
