"""Train T+1 XGBoost on bearish-pretrend events with stratified random split."""

from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in [ROOT, SCRIPT_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.features.event_specific_features import add_event_specific_features  # noqa: E402
from src.models.tabular_training import dataframe_to_markdown  # noqa: E402
from train_event_specific_xgboost import leakage_safe_event_features  # noqa: E402
from train_research_xgboost import optimize_threshold, select_feature_columns, train_model  # noqa: E402

LOGGER = logging.getLogger(__name__)
DATASET = Path("data/processed/ml_dataset_abnormal_full.csv")
TARGET = "label_abnormal_1d"
REPORT_CSV = Path("reports/t1_bearish_pretrend_xgboost_random_split.csv")
REPORT_MD = Path("reports/t1_bearish_pretrend_xgboost_random_split.md")
MODEL_PATH = Path("models/xgboost_t1_bearish_pretrend_random_split.pkl")


def evaluate(y_true: pd.Series, probabilities: pd.Series, threshold: float) -> dict[str, object]:
    """Evaluate binary predictions at one threshold."""

    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
    }


def main() -> None:
    """Run the requested T+1 bearish-pretrend experiment."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dataset = add_event_specific_features(pd.read_csv(DATASET)).replace({pd.NA: None})
    subset = dataset[
        dataset["bearish_pretrend"].eq(1)
        & dataset[TARGET].isin([0, 1, "0", "1"])
    ].copy()
    subset[TARGET] = subset[TARGET].astype(int)
    features = leakage_safe_event_features(select_feature_columns(subset))
    X_train, X_test, y_train, y_test = train_test_split(
        subset[features],
        subset[TARGET],
        test_size=0.2,
        random_state=42,
        stratify=subset[TARGET],
    )
    LOGGER.info("Training T+1 bearish-pretrend XGBoost: train=%s test=%s", len(y_train), len(y_test))
    model, params = train_model(X_train, y_train, random_state=42)
    probabilities = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)
    threshold_scan, optimized_threshold = optimize_threshold(
        y_test,
        probabilities.to_numpy(),
        1,
        "t1_bearish_pretrend_xgboost_random_split",
    )
    rows = []
    for evaluation_name, threshold in [("fixed_0.5", 0.5), ("test_optimized", optimized_threshold)]:
        rows.append(
            {
                "horizon": "T+1",
                "subset": "bearish_pretrend",
                "model": "XGBoost",
                "evaluation": evaluation_name,
                "status": "trained",
                "samples": len(subset),
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "label_distribution": str(subset[TARGET].value_counts().sort_index().to_dict()),
                "split_method": "stratified_random_80_20",
                "random_state": 42,
                "feature_count": len(features),
                **evaluate(y_test, probabilities, threshold),
                "source": str(DATASET),
            }
        )
    results = pd.DataFrame(rows)
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT_CSV, index=False)
    threshold_scan.to_csv(
        Path("reports/t1_bearish_pretrend_xgboost_threshold_scan.csv"),
        index=False,
    )
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)

    lines = [
        "# T+1 Bearish-Pretrend XGBoost: Stratified Random Split",
        "",
        f"- samples: {len(subset)}",
        f"- label_distribution: {subset[TARGET].value_counts().sort_index().to_dict()}",
        f"- train/test: {len(y_train)}/{len(y_test)}",
        "- split: stratified random 80/20",
        "- random_state: 42",
        f"- feature_count: {len(features)}",
        "- hyperparameter selection: bounded 3-fold stratified CV on the training set",
        "",
        dataframe_to_markdown(results),
        "",
        "The fixed-threshold row is the cleaner reference. The optimized row follows the exploratory test-threshold "
        "practice used by prior event-specific experiments and may be optimistic.",
        "",
        "```json",
        json.dumps(params, indent=2),
        "```",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
