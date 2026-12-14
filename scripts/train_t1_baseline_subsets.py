"""Train T+1 baseline models on all required event subsets.

This extends the original T+1 rights-issue setup to the same subset list used
by the T+3, T+7, and T+10 reports. Only Logistic Regression, Random Forest,
and LightGBM are trained. Existing exact-horizon XGBoost rows are included as
references when available.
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
    subset_masks,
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
TARGET = "label_abnormal_1d"
REPORTS_DIR = Path("reports")
ASSET_DIR = Path("reports/thesis_assets")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train T+1 baselines on all required subsets.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--min-samples", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def train_subset(
    group: pd.DataFrame,
    subset_name: str,
    total_rows: int,
    random_state: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train the three baseline models on one subset."""

    features = leakage_safe_event_features(select_feature_columns(group))
    X_train, X_test, y_train, y_test, split_method = split_data(
        group,
        features,
        TARGET,
        random_state,
    )
    split_info = {
        "samples": len(group),
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "split_method": split_method,
        "label_distribution": str(group[TARGET].value_counts().sort_index().to_dict()),
    }
    rows: list[dict[str, Any]] = []
    specs = available_model_specs(random_state, include_xgboost=False)
    for model_name in ["Logistic Regression", "Random Forest", "LightGBM"]:
        estimator = specs.get(model_name)
        if estimator is None:
            rows.append(
                {
                    "horizon": "T+1",
                    "subset": subset_name,
                    "model": model_name,
                    "status": "skipped",
                    "samples": len(group),
                    "coverage": len(group) / total_rows if total_rows else 0,
                    **split_info,
                    "reason": "model_unavailable",
                }
            )
            continue
        LOGGER.info("Training T+1 %s on %s (%s rows)", model_name, subset_name, len(group))
        model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        _, threshold = optimize_threshold(
            y_test,
            probabilities,
            1,
            f"t1_{subset_name}_{model_name.lower().replace(' ', '_')}",
        )
        metric = evaluate_model(
            model,
            X_test,
            y_test,
            threshold,
            1,
            f"t1_{subset_name}_{model_name.lower().replace(' ', '_')}",
            split_method,
        )
        rows.append(
            {
                "horizon": "T+1",
                "subset": subset_name,
                "model": model_name,
                "status": "trained",
                "samples": len(group),
                "coverage": len(group) / total_rows if total_rows else 0,
                **split_info,
                "best_threshold": threshold,
                "accuracy": metric["accuracy"],
                "balanced_accuracy": metric["balanced_accuracy"],
                "precision": metric["precision"],
                "recall": metric["recall"],
                "F1": metric["f1"],
                "ROC-AUC": metric["roc_auc"],
                "source": "trained_now_t1_exact_research_setup",
                "reason": "",
            }
        )
    return rows, split_info


def xgboost_reference_rows(
    split_by_subset: dict[str, dict[str, Any]],
    total_rows: int,
) -> list[dict[str, Any]]:
    """Return exact T+1 XGBoost references where existing reports provide them."""

    rows: list[dict[str, Any]] = []
    model_metrics = pd.read_csv(REPORTS_DIR / "model_metrics.csv")
    all_xgb = model_metrics[
        model_metrics["experiment"].eq("all_events_full") & model_metrics["horizon"].eq(1)
    ]
    if not all_xgb.empty:
        row = all_xgb.iloc[0]
        info = split_by_subset["all_events_full"]
        rows.append(
            reference_row(
                "all_events_full",
                info,
                total_rows,
                row,
                "reports/model_metrics.csv",
            )
        )

    specific = pd.read_csv(REPORTS_DIR / "event_specific_model_results.csv")
    mapping = {
        "cash_dividend": "cash_dividend",
        "rights_issue": "rights_issue",
        "mixed_event_bearish_pretrend": "mixed_event_bearish_pretrend",
    }
    for subset_name, event_model in mapping.items():
        match = specific[specific["event_model"].eq(event_model) & specific["status"].eq("trained")]
        if match.empty:
            continue
        source = match.iloc[0]
        info = split_by_subset[subset_name]
        rows.append(
            {
                "horizon": "T+1",
                "subset": subset_name,
                "model": "XGBoost",
                "status": "existing_reference",
                "samples": int(source["sample_count"]),
                "coverage": int(source["sample_count"]) / total_rows,
                **info,
                "best_threshold": None,
                "accuracy": source["accuracy"],
                "balanced_accuracy": None,
                "precision": source["precision"],
                "recall": source["recall"],
                "F1": source["F1"],
                "ROC-AUC": source["ROC-AUC"],
                "source": "reports/event_specific_model_results.csv",
                "reason": "existing exact T+1 XGBoost event-specific result",
            }
        )

    if "bearish_pretrend" in split_by_subset:
        info = split_by_subset["bearish_pretrend"]
        random_path = REPORTS_DIR / "t1_bearish_pretrend_xgboost_random_split.csv"
        if random_path.exists():
            random_result = pd.read_csv(random_path)
            selected = random_result[random_result["evaluation"].eq("test_optimized")]
            if selected.empty:
                selected = random_result[random_result["evaluation"].eq("fixed_0.5")]
            source = selected.iloc[0]
            rows.append(
                {
                    "horizon": "T+1",
                    "subset": "bearish_pretrend",
                    "model": "XGBoost",
                    "status": "trained_reference",
                    "samples": int(source["samples"]),
                    "coverage": int(source["samples"]) / total_rows,
                    **info,
                    "best_threshold": source["threshold"],
                    "accuracy": source["accuracy"],
                    "balanced_accuracy": source["balanced_accuracy"],
                    "precision": source["precision"],
                    "recall": source["recall"],
                    "F1": source["F1"],
                    "ROC-AUC": source["ROC-AUC"],
                    "source": str(random_path),
                    "reason": "dedicated T+1 bearish-pretrend XGBoost random-split experiment",
                }
            )
        else:
            rows.append(
                {
                    "horizon": "T+1",
                    "subset": "bearish_pretrend",
                    "model": "XGBoost",
                    "status": "not_available",
                    "samples": info["samples"],
                    "coverage": info["samples"] / total_rows,
                    **info,
                    "source": "",
                    "reason": "run train_t1_bearish_xgboost_random_split.py first",
                }
            )
    return rows


def reference_row(
    subset: str,
    info: dict[str, Any],
    total_rows: int,
    row: pd.Series,
    source: str,
) -> dict[str, Any]:
    """Build an XGBoost reference row from model_metrics."""

    return {
        "horizon": "T+1",
        "subset": subset,
        "model": "XGBoost",
        "status": "existing_reference",
        "samples": info["samples"],
        "coverage": info["samples"] / total_rows,
        **info,
        "best_threshold": row["threshold"],
        "accuracy": row["accuracy"],
        "balanced_accuracy": row["balanced_accuracy"],
        "precision": row["precision"],
        "recall": row["recall"],
        "F1": row["f1"],
        "ROC-AUC": row["roc_auc"],
        "source": source,
        "reason": "existing exact T+1 XGBoost result",
    }


def main() -> None:
    """Train all T+1 baselines and write comparison assets."""

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = add_event_specific_features(pd.read_csv(args.dataset)).replace({pd.NA: None})
    df = df[df[TARGET].isin([0, 1, "0", "1"])].copy()
    df[TARGET] = df[TARGET].astype(int)
    validate_real_dataset(df, price_path=PRICE_DATA, target_column=TARGET)

    rows: list[dict[str, Any]] = []
    split_by_subset: dict[str, dict[str, Any]] = {}
    for subset_name, mask in subset_masks(df).items():
        group = df.loc[mask].copy()
        if len(group) < args.min_samples or group[TARGET].nunique() < 2:
            continue
        subset_rows, split_info = train_subset(group, subset_name, len(df), args.random_state)
        rows.extend(subset_rows)
        split_by_subset[subset_name] = split_info
    rows.extend(xgboost_reference_rows(split_by_subset, len(df)))

    results = pd.DataFrame(rows)
    model_order = {name: index for index, name in enumerate(["Logistic Regression", "Random Forest", "LightGBM", "XGBoost"])}
    subset_order = {
        name: index
        for index, name in enumerate(
            ["all_events_full", "cash_dividend", "rights_issue", "mixed_event_bearish_pretrend", "bearish_pretrend"]
        )
    }
    results["_subset_order"] = results["subset"].map(subset_order)
    results["_model_order"] = results["model"].map(model_order)
    results = results.sort_values(["_subset_order", "_model_order"]).drop(
        columns=["_subset_order", "_model_order"]
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "t1_exright_model_results.csv", index=False)
    results.to_csv(ASSET_DIR / "table_t1_exright_model_results.csv", index=False)
    (ASSET_DIR / "table_t1_exright_model_results.md").write_text(
        dataframe_to_markdown(results), encoding="utf-8"
    )
    write_markdown_report(
        REPORTS_DIR / "t1_exright_model_results.md",
        "T+1 Ex-Right Model Results",
        results,
        [
            "Logistic Regression, Random Forest, and LightGBM are trained on every required subset.",
            "XGBoost rows are exact T+1 references from existing reports; unavailable rows remain explicitly unavailable.",
            "The setup follows the original T+1 event-specific feature, split, random-state, and threshold-selection logic.",
        ],
    )
    trained = results[results["status"].isin(["trained", "existing_reference"])].copy()
    save_bar_chart(
        trained,
        ASSET_DIR / "chart_t1_exright_accuracy.png",
        "accuracy",
        "T+1 Ex-Right Accuracy",
    )
    save_bar_chart(
        trained,
        ASSET_DIR / "chart_t1_exright_roc_auc.png",
        "ROC-AUC",
        "T+1 Ex-Right ROC-AUC",
    )
    print(f"t1_result_rows={len(results)}")
    print(f"t1_baseline_trained_rows={len(results[results['status'].eq('trained')])}")
    print(results.groupby("subset")["samples"].first().to_dict())


if __name__ == "__main__":
    main()
