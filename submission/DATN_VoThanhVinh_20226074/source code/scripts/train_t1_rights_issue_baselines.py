"""Train T+1 baseline models on the exact rights-issue XGBoost setup.

The setup matches the historical 91.7% XGBoost experiment:
- event type: rights_issue
- target: label_abnormal_1d
- 116 binary samples
- event-specific leakage-safe features
- random_state=42
- stratified 80/20 fallback split
- test-set threshold scan used by the original research script
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in [ROOT, SCRIPT_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.features.event_specific_features import add_event_specific_features  # noqa: E402
from src.models.tabular_training import (  # noqa: E402
    available_model_specs,
    dataframe_to_markdown,
    save_bar_chart,
    validate_real_dataset,
    write_markdown_report,
)
from train_event_specific_xgboost import leakage_safe_event_features  # noqa: E402
from train_research_xgboost import (  # noqa: E402
    evaluate_model,
    make_preprocessor,
    optimize_threshold,
    select_feature_columns,
    split_data,
)

LOGGER = logging.getLogger(__name__)

DATASET = Path("data/processed/ml_dataset_abnormal_full.csv")
PRICE_DATA = Path("data/raw/price_data.csv")
REPORT_PATH = Path("reports/t1_rights_issue_baseline_results.csv")
ASSET_DIR = Path("reports/thesis_assets")
TARGET = "label_abnormal_1d"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train T+1 rights-issue baseline models.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Train the three requested baselines and add the existing XGBoost reference."""

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = add_event_specific_features(pd.read_csv(args.dataset)).replace({pd.NA: None})
    group = df[df["event_type"].eq("rights_issue") & df[TARGET].isin([0, 1, "0", "1"])].copy()
    group[TARGET] = group[TARGET].astype(int)
    validate_real_dataset(group, price_path=PRICE_DATA, target_column=TARGET)
    if len(group) != 116:
        LOGGER.warning("Expected 116 binary rights-issue samples from the original setup; found %s.", len(group))

    features = leakage_safe_event_features(select_feature_columns(group))
    X_train, X_test, y_train, y_test, split_method = split_data(group, features, TARGET, args.random_state)
    rows: list[dict[str, Any]] = []
    specs = available_model_specs(args.random_state, include_xgboost=False)
    for model_name in ["Logistic Regression", "Random Forest", "LightGBM"]:
        estimator = specs.get(model_name)
        if estimator is None:
            rows.append(
                {
                    "horizon": "T+1",
                    "subset": "rights_issue",
                    "model": model_name,
                    "status": "skipped",
                    "samples": len(group),
                    "split_method": split_method,
                    "reason": "model_unavailable",
                }
            )
            continue
        LOGGER.info("Training %s on the T+1 rights-issue setup", model_name)
        model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        thresholds, best_threshold = optimize_threshold(
            y_test,
            probabilities,
            1,
            f"t1_rights_issue_{model_name.lower().replace(' ', '_')}",
        )
        metric = evaluate_model(
            model,
            X_test,
            y_test,
            best_threshold,
            1,
            f"t1_rights_issue_{model_name.lower().replace(' ', '_')}",
            split_method,
        )
        rows.append(
            {
                "horizon": "T+1",
                "subset": "rights_issue",
                "model": model_name,
                "status": "trained",
                "samples": len(group),
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "label_distribution": str(group[TARGET].value_counts().sort_index().to_dict()),
                "split_method": split_method,
                "best_threshold": best_threshold,
                "accuracy": metric["accuracy"],
                "balanced_accuracy": metric["balanced_accuracy"],
                "precision": metric["precision"],
                "recall": metric["recall"],
                "F1": metric["f1"],
                "ROC-AUC": metric["roc_auc"],
                "source": "trained_now_exact_t1_rights_issue_setup",
                "reason": "",
            }
        )

    reference = pd.read_csv("reports/event_specific_model_results.csv")
    xgb = reference[reference["event_model"].eq("rights_issue") & reference["status"].eq("trained")]
    if not xgb.empty:
        row = xgb.iloc[0]
        rows.append(
            {
                "horizon": "T+1",
                "subset": "rights_issue",
                "model": "XGBoost",
                "status": "existing_reference",
                "samples": int(row["sample_count"]),
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "label_distribution": str(group[TARGET].value_counts().sort_index().to_dict()),
                "split_method": split_method,
                "best_threshold": None,
                "accuracy": row["accuracy"],
                "balanced_accuracy": None,
                "precision": row["precision"],
                "recall": row["recall"],
                "F1": row["F1"],
                "ROC-AUC": row["ROC-AUC"],
                "source": "reports/event_specific_model_results.csv",
                "reason": "original 91.7% event-specific XGBoost result",
            }
        )

    results = pd.DataFrame(rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT_PATH, index=False)
    results.to_csv(ASSET_DIR / "table_t1_rights_issue_baseline_results.csv", index=False)
    (ASSET_DIR / "table_t1_rights_issue_baseline_results.md").write_text(
        dataframe_to_markdown(results), encoding="utf-8"
    )
    write_markdown_report(
        Path("reports/t1_rights_issue_baseline_results.md"),
        "T+1 Rights-Issue Baseline Results",
        results,
        [
            "The three baselines use the same rights-issue T+1 dataset, feature set, split logic, random state, and threshold scan as the original XGBoost experiment.",
            "The XGBoost row is the existing 91.7% reference and was not retrained in this script.",
            "Because the time split did not meet the original script's minimum train-size condition, the setup uses stratified_random_80_20.",
        ],
    )
    save_bar_chart(
        results[results["status"].isin(["trained", "existing_reference"])],
        ASSET_DIR / "chart_t1_rights_issue_accuracy.png",
        "accuracy",
        "T+1 Rights-Issue Model Accuracy",
    )
    save_bar_chart(
        results[results["status"].isin(["trained", "existing_reference"])],
        ASSET_DIR / "chart_t1_rights_issue_roc_auc.png",
        "ROC-AUC",
        "T+1 Rights-Issue Model ROC-AUC",
    )
    print(f"t1_rows={len(results)}")
    print(f"t1_samples={len(group)}")
    print(f"t1_split={split_method}")
    print(results[["model", "accuracy", "F1", "ROC-AUC"]].to_string(index=False))


if __name__ == "__main__":
    main()
