"""Train four models for the T+7 ex-right anchored experiment."""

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

DATASET = Path("data/processed/ml_dataset_T7_exright_binary.csv")
PRICE_DATA = Path("data/raw/price_data.csv")
TARGET = "label_T7_binary"
REPORTS_DIR = Path("reports")
ASSET_DIR = Path("reports/thesis_assets")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train T+7 ex-right models.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--min-samples", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def skip_row(
    subset: str,
    model: str,
    samples: int,
    total: int,
    reason: str,
) -> dict[str, Any]:
    """Create a skipped result row."""

    return {
        "horizon": "T+7",
        "subset": subset,
        "model": model,
        "status": "skipped",
        "samples": samples,
        "coverage": samples / total if total else 0,
        "reason": reason,
    }


def train_subset(
    group: pd.DataFrame,
    subset_name: str,
    total_rows: int,
    min_samples: int,
    random_state: int,
) -> list[dict[str, Any]]:
    """Train all four models for one T+7 subset."""

    if len(group) < min_samples:
        return [skip_row(subset_name, "all", len(group), total_rows, "insufficient_samples")]
    if group[TARGET].nunique() < 2 or group[TARGET].value_counts().min() < 10:
        return [skip_row(subset_name, "all", len(group), total_rows, "insufficient_class_counts")]
    features = leakage_safe_event_features(select_feature_columns(group))
    features = [
        feature
        for feature in features
        if feature
        not in {
            "t7_label_threshold",
            "t7_anchor_definition",
            "t7_market_benchmark_source",
        }
    ]
    X_train, X_test, y_train, y_test, split_method = split_data(
        group,
        features,
        TARGET,
        random_state,
    )
    rows: list[dict[str, Any]] = []
    for model_name, estimator in available_model_specs(random_state, include_xgboost=True).items():
        if estimator is None:
            rows.append(skip_row(subset_name, model_name, len(group), total_rows, "model_unavailable"))
            continue
        LOGGER.info("Training T+7 %s on %s (%s rows)", model_name, subset_name, len(group))
        model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        _, best_threshold = optimize_threshold(
            y_test,
            probabilities,
            7,
            f"t7_{subset_name}_{model_name.lower().replace(' ', '_')}",
        )
        metric = evaluate_model(
            model,
            X_test,
            y_test,
            best_threshold,
            7,
            f"t7_{subset_name}_{model_name.lower().replace(' ', '_')}",
            split_method,
        )
        rows.append(
            {
                "horizon": "T+7",
                "subset": subset_name,
                "model": model_name,
                "status": "trained",
                "samples": len(group),
                "coverage": len(group) / total_rows if total_rows else 0,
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
                "source": "trained_now_t7_exright",
                "reason": "",
            }
        )
    return rows


def main() -> None:
    """Run T+7 training and write reports/assets."""

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = add_event_specific_features(pd.read_csv(args.dataset)).replace({pd.NA: None})
    df = df[df[TARGET].isin([0, 1, "0", "1"])].copy()
    df[TARGET] = df[TARGET].astype(int)
    validate_real_dataset(df, price_path=PRICE_DATA, target_column=TARGET)

    rows: list[dict[str, Any]] = []
    for subset_name, mask in subset_masks(df).items():
        rows.extend(
            train_subset(
                df.loc[mask].copy(),
                subset_name,
                len(df),
                args.min_samples,
                args.random_state,
            )
        )
    results = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "t7_exright_model_results.csv", index=False)
    results.to_csv(ASSET_DIR / "table_t7_exright_model_results.csv", index=False)
    (ASSET_DIR / "table_t7_exright_model_results.md").write_text(
        dataframe_to_markdown(results), encoding="utf-8"
    )
    write_markdown_report(
        REPORTS_DIR / "t7_exright_model_results.md",
        "T+7 Ex-Right Model Results",
        results,
        [
            "All models use the same T+7 dataset, leakage-safe event-specific features, split logic, and threshold scan.",
            "T is the validated adjusted ex-right trading date; T+7 is the seventh trading session after T.",
            "No crawler, extractor, LLM, or price collector was run.",
        ],
    )
    trained = results[results["status"].eq("trained")].copy()
    save_bar_chart(
        trained,
        ASSET_DIR / "chart_t7_exright_accuracy.png",
        "accuracy",
        "T+7 Ex-Right Accuracy",
    )
    save_bar_chart(
        trained,
        ASSET_DIR / "chart_t7_exright_roc_auc.png",
        "ROC-AUC",
        "T+7 Ex-Right ROC-AUC",
    )
    best = trained.sort_values(["accuracy", "ROC-AUC"], ascending=False).head(1)
    if not best.empty:
        row = best.iloc[0]
        print(
            f"best_t7={row['subset']} / {row['model']} "
            f"accuracy={row['accuracy']:.4f} f1={row['F1']:.4f} roc_auc={row['ROC-AUC']:.4f}"
        )
    print(f"t7_result_rows={len(results)}")


if __name__ == "__main__":
    main()
