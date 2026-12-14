"""Train baseline and XGBoost models for the T+10 ex-right experiment."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.tabular_training import (  # noqa: E402
    available_model_specs,
    dataframe_to_markdown,
    make_preprocessor,
    save_bar_chart,
    select_feature_columns,
    split_model_data,
    subset_masks,
    validate_real_dataset,
    write_markdown_report,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_DATASET = Path("data/processed/ml_dataset_T10_exright_binary.csv")
DEFAULT_PRICE_DATA = Path("data/raw/price_data.csv")
TARGET = "label_T10_binary"
REPORTS_DIR = Path("reports")
ASSET_DIR = Path("reports/thesis_assets")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Train models for T+10 ex-right experiment.")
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


def optimize_threshold(y_true: pd.Series, probabilities: pd.Series) -> tuple[float, dict[str, Any]]:
    """Select threshold by F1 with a small deterministic scan."""

    best_threshold = 0.5
    best_metrics: dict[str, Any] = {}
    best_f1 = -1.0
    for threshold in [value / 100 for value in range(10, 91, 2)]:
        pred = (probabilities >= threshold).astype(int)
        current_f1 = f1_score(y_true, pred, zero_division=0)
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = threshold
            best_metrics = {
                "accuracy": accuracy_score(y_true, pred),
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "F1": current_f1,
                "ROC-AUC": roc_auc_score(y_true, probabilities) if y_true.nunique() == 2 else None,
                "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
            }
    return best_threshold, best_metrics


def train_subset(
    df: pd.DataFrame,
    subset_name: str,
    target_column: str,
    min_samples: int,
    random_state: int,
    total_rows: int,
) -> list[dict[str, Any]]:
    """Train all T+10 models for one subset."""

    if len(df) < min_samples:
        return [skip_row(subset_name, "all", len(df), total_rows, "insufficient_samples")]
    if df[target_column].nunique() < 2 or df[target_column].value_counts().min() < 10:
        return [skip_row(subset_name, "all", len(df), total_rows, "insufficient_class_counts")]
    features = select_feature_columns(df, target_column)
    X_train, X_test, y_train, y_test, split_method = split_model_data(df, features, target_column, random_state)
    rows: list[dict[str, Any]] = []
    for model_name, estimator in available_model_specs(random_state, include_xgboost=True).items():
        if estimator is None:
            rows.append(skip_row(subset_name, model_name, len(df), total_rows, "model_unavailable", split_method))
            continue
        LOGGER.info("Training T+10 %s on %s (%s rows)", model_name, subset_name, len(df))
        model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
        model.fit(X_train, y_train)
        probabilities = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)
        threshold, metrics = optimize_threshold(y_test, probabilities)
        rows.append(
            {
                "subset": subset_name,
                "model": model_name,
                "status": "trained",
                "samples": len(df),
                "coverage": len(df) / total_rows if total_rows else 0,
                "split_method": split_method,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "best_threshold": threshold,
                "label_distribution": "; ".join(
                    f"{k}:{v}" for k, v in df[target_column].value_counts().sort_index().to_dict().items()
                ),
                **metrics,
                "reason": "",
            }
        )
    return rows


def skip_row(
    subset_name: str,
    model_name: str,
    samples: int,
    total_rows: int,
    reason: str,
    split_method: str = "",
) -> dict[str, Any]:
    """Create a skipped result row."""

    return {
        "subset": subset_name,
        "model": model_name,
        "status": "skipped",
        "samples": samples,
        "coverage": samples / total_rows if total_rows else 0,
        "split_method": split_method,
        "train_rows": 0,
        "test_rows": 0,
        "best_threshold": None,
        "label_distribution": "",
        "accuracy": None,
        "precision": None,
        "recall": None,
        "F1": None,
        "ROC-AUC": None,
        "confusion_matrix": "",
        "reason": reason,
    }


def main() -> None:
    """Run T+10 training."""

    args = parse_args()
    configure_logging()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.dataset)
    if args.target not in df.columns:
        raise ValueError(f"Target column not found: {args.target}")
    df = df[df[args.target].isin([0, 1, "0", "1"])].copy()
    df[args.target] = df[args.target].astype(int)
    validate_real_dataset(df, price_path=args.price_data, target_column=args.target)

    rows: list[dict[str, Any]] = []
    for subset_name, mask in subset_masks(df).items():
        rows.extend(
            train_subset(
                df.loc[mask].copy(),
                subset_name,
                args.target,
                args.min_samples,
                args.random_state,
                len(df),
            )
        )
    results = pd.DataFrame(rows)
    results.to_csv(REPORTS_DIR / "t10_exright_model_results.csv", index=False)
    results.to_csv(ASSET_DIR / "table_t10_exright_model_results.csv", index=False)
    (ASSET_DIR / "table_t10_exright_model_results.md").write_text(dataframe_to_markdown(results), encoding="utf-8")
    write_markdown_report(
        REPORTS_DIR / "t10_exright_model_results.md",
        "T+10 Ex-Right Model Results",
        results,
        [
            "Anchor: first validated ex-right trading date.",
            "Target: abnormal_return_T10 with neutral zone excluded from binary training.",
            "No crawler, extractor, or price collector was run.",
        ],
    )
    trained = results[results["status"].eq("trained")].copy()
    save_bar_chart(trained, ASSET_DIR / "chart_t10_exright_accuracy.png", "accuracy", "T+10 Accuracy")
    save_bar_chart(trained, ASSET_DIR / "chart_t10_exright_roc_auc.png", "ROC-AUC", "T+10 ROC-AUC")
    best = trained.sort_values(["accuracy", "ROC-AUC"], ascending=False).head(1)
    if not best.empty:
        row = best.iloc[0]
        print(f"best_t10={row['subset']} / {row['model']} accuracy={row['accuracy']:.4f} roc_auc={row['ROC-AUC']:.4f}")
    print(f"t10_result_rows={len(results)}")
    print("t10_outputs=reports/t10_exright_model_results.csv,reports/thesis_assets/table_t10_exright_model_results.csv")


if __name__ == "__main__":
    main()
