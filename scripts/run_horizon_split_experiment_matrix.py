"""Run a complete horizon/subset/split model matrix without rebuilding data.

The script trains Logistic Regression, Random Forest, LightGBM, and XGBoost
for T+1, T+3, T+7, and T+10 across the thesis subset definitions and both
time-based and stratified-random splits. It only reads existing processed
datasets and writes comparison reports.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.event_specific_features import add_event_specific_features  # noqa: E402
from src.models.tabular_training import (  # noqa: E402
    TIME_TEST_START,
    available_model_specs,
    dataframe_to_markdown,
    make_preprocessor,
    select_feature_columns,
    subset_masks,
    validate_real_dataset,
)

LOGGER = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")
ASSETS_DIR = Path("reports/thesis_assets")
PRICE_DATA = Path("data/raw/price_data.csv")
RANDOM_STATE = 42
MIN_TRAIN_ROWS = 30
MIN_TEST_ROWS = 10
MIN_CLASS_COUNT = 5


@dataclass(frozen=True)
class HorizonConfig:
    """Dataset and target metadata for one horizon."""

    horizon: str
    dataset: Path
    target: str


HORIZONS = [
    HorizonConfig("T+1", Path("data/processed/ml_dataset_abnormal_full.csv"), "label_abnormal_1d"),
    HorizonConfig("T+3", Path("data/processed/ml_dataset_abnormal_full.csv"), "label_abnormal_3d"),
    HorizonConfig("T+7", Path("data/processed/ml_dataset_T7_exright_binary.csv"), "label_T7_binary"),
    HorizonConfig("T+10", Path("data/processed/ml_dataset_T10_exright_binary.csv"), "label_T10_binary"),
]


def normalize_binary_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Keep binary rows and normalize target to integer 0/1."""

    if target not in df.columns:
        raise ValueError(f"Missing target column: {target}")
    result = df[df[target].isin([0, 1, "0", "1"])].copy()
    result[target] = result[target].astype(int)
    return result


def compact_counts(series: pd.Series) -> str:
    """Format value counts for CSV cells."""

    return "; ".join(f"{key}:{value}" for key, value in series.value_counts().sort_index().to_dict().items())


def get_split(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    split_kind: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str] | tuple[None, None, None, None, str]:
    """Return a forced split or a reason why it is unavailable."""

    if len(df) < MIN_TRAIN_ROWS + MIN_TEST_ROWS:
        return None, None, None, None, "insufficient_samples"
    if df[target].nunique() < 2 or df[target].value_counts().min() < MIN_CLASS_COUNT:
        return None, None, None, None, "insufficient_class_counts"

    if split_kind == "time":
        dates = pd.to_datetime(df.get("adjusted_event_date"), errors="coerce")
        train = df.loc[dates < TIME_TEST_START].copy()
        test = df.loc[dates >= TIME_TEST_START].copy()
        if len(train) < MIN_TRAIN_ROWS:
            return None, None, None, None, "time_split_insufficient_train_rows"
        if len(test) < MIN_TEST_ROWS:
            return None, None, None, None, "time_split_insufficient_test_rows"
        if train[target].nunique() < 2 or train[target].value_counts().min() < MIN_CLASS_COUNT:
            return None, None, None, None, "time_split_insufficient_train_class_counts"
        if test[target].nunique() < 2 or test[target].value_counts().min() < MIN_CLASS_COUNT:
            return None, None, None, None, "time_split_insufficient_test_class_counts"
        return train[features], test[features], train[target], test[target], "time_split_adjusted_event_date"

    if split_kind == "random":
        X = df[features]
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        return X_train, X_test, y_train, y_test, "stratified_random_80_20"

    raise ValueError(f"Unsupported split kind: {split_kind}")


def optimize_threshold(y_true: pd.Series, probabilities: pd.Series) -> tuple[float, dict[str, Any]]:
    """Choose threshold by F1 using a deterministic scan."""

    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    for threshold in [value / 100 for value in range(10, 91, 2)]:
        predictions = (probabilities >= threshold).astype(int)
        current_f1 = f1_score(y_true, predictions, zero_division=0)
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = threshold
            best_metrics = {
                "accuracy": accuracy_score(y_true, predictions),
                "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
                "precision": precision_score(y_true, predictions, zero_division=0),
                "recall": recall_score(y_true, predictions, zero_division=0),
                "F1": current_f1,
                "ROC-AUC": roc_auc_score(y_true, probabilities) if y_true.nunique() == 2 else None,
                "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
            }
    return best_threshold, best_metrics


def skipped_row(
    horizon: str,
    subset: str,
    split_kind: str,
    model: str,
    samples: int,
    total: int,
    reason: str,
    target: str,
    label_distribution: str,
) -> dict[str, Any]:
    """Create a skipped row."""

    return {
        "horizon": horizon,
        "subset": subset,
        "split_kind": split_kind,
        "split_method": "",
        "model": model,
        "status": "skipped",
        "target": target,
        "samples": samples,
        "coverage": samples / total if total else 0,
        "train_rows": 0,
        "test_rows": 0,
        "label_distribution": label_distribution,
        "best_threshold": None,
        "accuracy": None,
        "balanced_accuracy": None,
        "precision": None,
        "recall": None,
        "F1": None,
        "ROC-AUC": None,
        "confusion_matrix": "",
        "reason": reason,
    }


def train_experiment(
    df: pd.DataFrame,
    horizon: str,
    target: str,
    subset: str,
    split_kind: str,
    total: int,
) -> list[dict[str, Any]]:
    """Train all models for one horizon/subset/split experiment."""

    label_distribution = compact_counts(df[target])
    features = select_feature_columns(df, target)
    split = get_split(df, features, target, split_kind)
    X_train, X_test, y_train, y_test, split_method = split
    if X_train is None:
        return [
            skipped_row(
                horizon,
                subset,
                split_kind,
                "all",
                len(df),
                total,
                split_method,
                target,
                label_distribution,
            )
        ]

    rows: list[dict[str, Any]] = []
    for model_name, estimator in available_model_specs(RANDOM_STATE, include_xgboost=True).items():
        if estimator is None:
            rows.append(
                skipped_row(
                    horizon,
                    subset,
                    split_kind,
                    model_name,
                    len(df),
                    total,
                    "model_unavailable",
                    target,
                    label_distribution,
                )
            )
            continue
        LOGGER.info(
            "Training %s %s %s %s (%s samples)",
            horizon,
            split_kind,
            subset,
            model_name,
            len(df),
        )
        model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
        model.fit(X_train, y_train)
        probabilities = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)
        threshold, metrics = optimize_threshold(y_test, probabilities)
        rows.append(
            {
                "horizon": horizon,
                "subset": subset,
                "split_kind": split_kind,
                "split_method": split_method,
                "model": model_name,
                "status": "trained",
                "target": target,
                "samples": len(df),
                "coverage": len(df) / total if total else 0,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "label_distribution": label_distribution,
                "best_threshold": threshold,
                **metrics,
                "reason": "",
            }
        )
    return rows


def load_horizon_dataset(config: HorizonConfig) -> pd.DataFrame:
    """Load and prepare one horizon dataset."""

    df = add_event_specific_features(pd.read_csv(config.dataset)).replace({pd.NA: None})
    df = normalize_binary_target(df, config.target)
    validate_real_dataset(df, PRICE_DATA, config.target)
    return df


def main() -> None:
    """Run the complete experiment matrix and write reports."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for config in HORIZONS:
        LOGGER.info("Loading %s from %s", config.horizon, config.dataset)
        df = load_horizon_dataset(config)
        masks = subset_masks(df)
        for subset_name, mask in masks.items():
            subset_df = df.loc[mask].copy()
            for split_kind in ["time", "random"]:
                rows.extend(
                    train_experiment(
                        subset_df,
                        config.horizon,
                        config.target,
                        subset_name,
                        split_kind,
                        len(df),
                    )
                )

    results = pd.DataFrame(rows)
    order_horizon = {"T+1": 1, "T+3": 3, "T+7": 7, "T+10": 10}
    order_subset = {
        "all_events_full": 0,
        "cash_dividend": 1,
        "rights_issue": 2,
        "mixed_event_bearish_pretrend": 3,
        "bearish_pretrend": 4,
    }
    order_split = {"time": 0, "random": 1}
    order_model = {
        "Logistic Regression": 0,
        "Random Forest": 1,
        "LightGBM": 2,
        "XGBoost": 3,
        "all": 99,
    }
    results["_h"] = results["horizon"].map(order_horizon)
    results["_s"] = results["subset"].map(order_subset)
    results["_split"] = results["split_kind"].map(order_split)
    results["_m"] = results["model"].map(order_model)
    results = results.sort_values(["_h", "_s", "_split", "_m"]).drop(columns=["_h", "_s", "_split", "_m"])

    output_csv = REPORTS_DIR / "horizon_split_model_matrix.csv"
    results.to_csv(output_csv, index=False)
    results.to_csv(ASSETS_DIR / "table_horizon_split_model_matrix.csv", index=False)

    completeness = (
        results.groupby(["horizon", "subset", "split_kind"], as_index=False)
        .agg(
            trained_models=("status", lambda values: int((values == "trained").sum())),
            total_rows=("status", "size"),
            samples=("samples", "max"),
            train_rows=("train_rows", "max"),
            test_rows=("test_rows", "max"),
            reason=("reason", lambda values: "; ".join(sorted({str(v) for v in values if str(v)}))),
        )
    )
    completeness.to_csv(REPORTS_DIR / "horizon_split_completeness_matrix.csv", index=False)
    completeness.to_csv(ASSETS_DIR / "table_horizon_split_completeness_matrix.csv", index=False)

    trained = results[results["status"].eq("trained")].copy()
    trained["_h"] = trained["horizon"].map(order_horizon)
    trained["_s"] = trained["subset"].map(order_subset)
    trained["_split"] = trained["split_kind"].map(order_split)
    best_by_group = (
        trained.sort_values(
            ["_h", "_s", "_split", "accuracy", "ROC-AUC"],
            ascending=[True, True, True, False, False],
        )
        .groupby(["horizon", "subset", "split_kind"], as_index=False)
        .head(1)
        .drop(columns=["_h", "_s", "_split"])
    )
    best_by_group.to_csv(REPORTS_DIR / "horizon_split_best_models.csv", index=False)
    best_by_group.to_csv(ASSETS_DIR / "table_horizon_split_best_models.csv", index=False)

    md_lines = [
        "# Horizon/Split Model Matrix",
        "",
        "This report was generated from existing processed datasets only. No news crawling, extraction, LLM call, price collection, or feature rebuild was run.",
        "",
        "## Completeness Matrix",
        "",
        dataframe_to_markdown(completeness),
        "",
        "## Best Model Per Horizon/Subset/Split",
        "",
        dataframe_to_markdown(
            best_by_group[
                [
                    "horizon",
                    "subset",
                    "split_kind",
                    "model",
                    "samples",
                    "train_rows",
                    "test_rows",
                    "best_threshold",
                    "accuracy",
                    "precision",
                    "recall",
                    "F1",
                    "ROC-AUC",
                ]
            ]
        ),
    ]
    (REPORTS_DIR / "horizon_split_model_matrix.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"matrix_rows={len(results)}")
    print(f"trained_rows={len(trained)}")
    print(f"outputs={output_csv}, reports/horizon_split_completeness_matrix.csv, reports/horizon_split_best_models.csv")


if __name__ == "__main__":
    main()
