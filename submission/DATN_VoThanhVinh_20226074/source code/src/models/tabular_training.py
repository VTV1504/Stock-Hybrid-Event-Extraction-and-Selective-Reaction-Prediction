"""Shared leakage-safe tabular training utilities for final experiments."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

LOGGER = logging.getLogger(__name__)

RANDOM_STATE = 42
TIME_TEST_START = pd.Timestamp("2025-01-01")
MIN_TEST_ROWS = 30
MIN_CLASS_COUNT = 10

LEAKAGE_PREFIXES = (
    "close_a_plus_",
    "post_return_",
    "stock_return_",
    "abnormal_return_",
    "label_",
    "target_",
)
LEAKAGE_CONTAINS = ("return_T10", "label_T10")
TEXT_METADATA_COLUMNS = {
    "source_url",
    "source_title",
    "event_description",
    "validation_errors",
    "raw_evidence",
    "recovery_notes",
}
DATE_METADATA_COLUMNS = {
    "event_id",
    "ex_right_date",
    "record_date",
    "payment_date",
    "parsed_ex_right_date",
    "adjusted_event_date",
    "source_published_date",
    "announcement_date",
    "adjusted_exright_trading_date",
}


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a simple markdown table."""

    if df.empty:
        return "_No rows_"
    string_df = df.copy().fillna("").astype(str)
    headers = string_df.columns.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in string_df.iterrows():
        lines.append("| " + " | ".join(row[col].replace("\n", " ") for col in headers) + " |")
    return "\n".join(lines)


def validate_real_dataset(df: pd.DataFrame, price_path: Path | None = None, target_column: str | None = None) -> None:
    """Validate final real-data inputs before training."""

    if "is_mock_price" in df.columns and df["is_mock_price"].fillna(False).astype(bool).any():
        raise ValueError("Dataset contains is_mock_price=true. Refusing to train on mock/synthetic prices.")
    if target_column and target_column in df.columns:
        labels = df[target_column].dropna()
        if labels.nunique() < 2:
            raise ValueError(f"Target {target_column} has fewer than two classes: {labels.value_counts().to_dict()}")
    if price_path and price_path.exists():
        price = pd.read_csv(price_path, usecols=lambda col: col in {"is_mock_price", "price_source"})
        if "is_mock_price" in price.columns and price["is_mock_price"].fillna(False).astype(bool).any():
            raise ValueError(f"Price file {price_path} contains mock prices. Refusing to train.")


def make_one_hot_encoder() -> OneHotEncoder:
    """Create OneHotEncoder compatible with multiple sklearn versions."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def select_feature_columns(df: pd.DataFrame, target_column: str) -> list[str]:
    """Select leakage-safe feature columns."""

    excluded = set(TEXT_METADATA_COLUMNS) | set(DATE_METADATA_COLUMNS) | {target_column}
    for column in df.columns:
        if column == target_column:
            continue
        if any(column.startswith(prefix) for prefix in LEAKAGE_PREFIXES):
            excluded.add(column)
        if any(token in column for token in LEAKAGE_CONTAINS):
            excluded.add(column)
    features = [column for column in df.columns if column not in excluded]
    if not features:
        raise ValueError("No feature columns remain after leakage filtering.")
    return features


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build numeric/categorical preprocessing."""

    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_one_hot_encoder()),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def available_model_specs(random_state: int = RANDOM_STATE, include_xgboost: bool = False) -> dict[str, Any]:
    """Return available baseline estimator specs."""

    specs: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        specs["LightGBM"] = LGBMClassifier(
            objective="binary",
            learning_rate=0.1,
            n_estimators=100,
            num_leaves=31,
            min_child_samples=5,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        )
    except ImportError:
        specs["LightGBM"] = None
    if include_xgboost:
        try:
            from xgboost import XGBClassifier  # type: ignore

            specs["XGBoost"] = XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.07,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=1,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=2,
            )
        except ImportError:
            specs["XGBoost"] = None
    return specs


def subset_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return the required thesis subset masks."""

    event_type = df.get("event_type", pd.Series("", index=df.index)).astype(str)
    bearish = pd.to_numeric(df.get("bearish_pretrend", 0), errors="coerce").fillna(0).astype(int)
    return {
        "all_events_full": pd.Series(True, index=df.index),
        "cash_dividend": event_type.eq("cash_dividend"),
        "rights_issue": event_type.eq("rights_issue"),
        "mixed_event_bearish_pretrend": event_type.isin(["mixed_event", "mixed_dividend"]) & bearish.eq(1),
        "bearish_pretrend": bearish.eq(1),
    }


def split_model_data(
    df: pd.DataFrame,
    features: list[str],
    target_column: str,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    """Use time split when viable, otherwise reference stratified split."""

    model_df = df[df[target_column].isin([0, 1, "0", "1"])].copy()
    model_df[target_column] = model_df[target_column].astype(int)
    dates = pd.to_datetime(model_df.get("adjusted_event_date"), errors="coerce")
    train = model_df.loc[dates < TIME_TEST_START]
    test = model_df.loc[dates >= TIME_TEST_START]
    if (
        len(test) >= MIN_TEST_ROWS
        and train[target_column].nunique() == 2
        and test[target_column].nunique() == 2
        and train[target_column].value_counts().min() >= MIN_CLASS_COUNT
        and test[target_column].value_counts().min() >= 5
    ):
        return train[features], test[features], train[target_column], test[target_column], "time_split_adjusted_event_date"
    X = model_df[features]
    y = model_df[target_column]
    if y.nunique() < 2:
        raise ValueError("Cannot split single-class subset.")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, "reference_stratified_random_80_20"


def evaluate_predictions(y_true: pd.Series, probabilities: pd.Series | None, predictions: pd.Series) -> dict[str, Any]:
    """Compute binary metrics."""

    metrics: dict[str, Any] = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC-AUC": None,
    }
    if probabilities is not None and y_true.nunique() == 2:
        metrics["ROC-AUC"] = roc_auc_score(y_true, probabilities)
    return metrics


def train_and_evaluate_model(
    estimator: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Pipeline, dict[str, Any], list[list[int]]]:
    """Fit a pipeline and evaluate at threshold 0.5."""

    model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        probabilities = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)
        predictions = (probabilities >= 0.5).astype(int)
    else:
        probabilities = None
        predictions = pd.Series(model.predict(X_test), index=y_test.index).astype(int)
    metrics = evaluate_predictions(y_test, probabilities, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
    return model, metrics, matrix


def train_model_grid(
    df: pd.DataFrame,
    target_column: str,
    subset_name: str,
    include_xgboost: bool = False,
    min_samples: int = 50,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Train all available models on a subset and return metric rows."""

    if len(df) < min_samples:
        return [skip_row(subset_name, "all", len(df), "insufficient_samples")]
    if df[target_column].nunique() < 2 or df[target_column].value_counts().min() < MIN_CLASS_COUNT:
        return [skip_row(subset_name, "all", len(df), "insufficient_class_counts")]
    features = select_feature_columns(df, target_column)
    X_train, X_test, y_train, y_test, split_method = split_model_data(df, features, target_column, random_state)
    coverage = len(df) / len(df) if len(df) else 0
    rows: list[dict[str, Any]] = []
    for model_name, estimator in available_model_specs(random_state, include_xgboost=include_xgboost).items():
        if estimator is None:
            rows.append(skip_row(subset_name, model_name, len(df), "model_unavailable", split_method=split_method))
            continue
        LOGGER.info("Training %s on %s (%s rows)", model_name, subset_name, len(df))
        _, metrics, matrix = train_and_evaluate_model(estimator, X_train, X_test, y_train, y_test)
        rows.append(
            {
                "subset": subset_name,
                "model": model_name,
                "status": "trained",
                "samples": len(df),
                "coverage": coverage,
                "split_method": split_method,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "label_distribution": dict_to_compact_string(df[target_column].value_counts().sort_index().to_dict()),
                "confusion_matrix": matrix,
                **metrics,
                "reason": "",
            }
        )
    return rows


def train_baselines_for_subsets(
    df: pd.DataFrame,
    target_column: str,
    min_samples: int = 50,
    include_xgboost: bool = False,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Train baseline models on required subsets."""

    all_rows: list[dict[str, Any]] = []
    masks = subset_masks(df)
    for subset_name, mask in masks.items():
        subset_df = df.loc[mask].copy()
        rows = train_model_grid(
            subset_df,
            target_column=target_column,
            subset_name=subset_name,
            include_xgboost=include_xgboost,
            min_samples=min_samples,
            random_state=random_state,
        )
        total = len(df)
        for row in rows:
            row["coverage"] = len(subset_df) / total if total else 0
        all_rows.extend(rows)
    return pd.DataFrame(all_rows)


def skip_row(
    subset_name: str,
    model_name: str,
    samples: int,
    reason: str,
    split_method: str = "",
) -> dict[str, Any]:
    """Return a skipped metric row."""

    return {
        "subset": subset_name,
        "model": model_name,
        "status": "skipped",
        "samples": samples,
        "coverage": None,
        "split_method": split_method,
        "train_rows": 0,
        "test_rows": 0,
        "label_distribution": "",
        "accuracy": None,
        "precision": None,
        "recall": None,
        "F1": None,
        "ROC-AUC": None,
        "confusion_matrix": "",
        "reason": reason,
    }


def dict_to_compact_string(values: dict[Any, Any]) -> str:
    """Format dictionaries for CSV cells."""

    return "; ".join(f"{key}:{value}" for key, value in values.items())


def write_markdown_report(path: Path, title: str, df: pd.DataFrame, notes: list[str] | None = None) -> None:
    """Write a compact markdown report."""

    lines = [f"# {title}", ""]
    if notes:
        lines.extend(notes)
        lines.append("")
    lines.append(dataframe_to_markdown(df))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def save_bar_chart(
    df: pd.DataFrame,
    output_path: Path,
    value_column: str,
    title: str,
    label_column: str = "model",
) -> None:
    """Save a simple thesis-ready bar chart."""

    plot_df = df[df[value_column].notna()].copy()
    if plot_df.empty:
        return
    labels = plot_df[label_column].astype(str)
    if "subset" in plot_df.columns and plot_df["subset"].nunique() > 1:
        labels = plot_df["subset"].astype(str) + " / " + labels
    plt.figure(figsize=(max(8, min(16, len(plot_df) * 0.45)), 4.8))
    plt.bar(labels, plot_df[value_column].astype(float))
    plt.title(title)
    plt.ylabel(value_column)
    plt.xticks(rotation=45, ha="right")
    plt.ylim(0, min(1.0, np.nanmax(plot_df[value_column].astype(float).values) * 1.15))
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def read_xgboost_reference_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read existing XGBoost final rows for comparison tables."""

    final_rows: list[dict[str, Any]] = []
    subset_rows: list[dict[str, Any]] = []
    final_eval = Path("reports/final_evaluation_table.csv")
    if final_eval.exists():
        df = pd.read_csv(final_eval)
        all_row = df[df["group"].eq("all_events_full")]
        if not all_row.empty:
            row = all_row.iloc[0].to_dict()
            final_rows.append(
                {
                    "model": "XGBoost",
                    "status": "reference",
                    "samples": row.get("samples"),
                    "coverage": row.get("coverage"),
                    "accuracy": row.get("accuracy"),
                    "precision": row.get("precision"),
                    "recall": row.get("recall"),
                    "F1": row.get("F1"),
                    "ROC-AUC": row.get("ROC-AUC"),
                    "source": "reports/final_evaluation_table.csv",
                }
            )
        for _, row in df.iterrows():
            subset_rows.append(
                {
                    "subset": row.get("group"),
                    "model": "XGBoost",
                    "status": "reference",
                    "samples": row.get("samples"),
                    "coverage": row.get("coverage"),
                    "accuracy": row.get("accuracy"),
                    "precision": row.get("precision"),
                    "recall": row.get("recall"),
                    "F1": row.get("F1"),
                    "ROC-AUC": row.get("ROC-AUC"),
                    "source": "reports/final_evaluation_table.csv",
                }
            )
    event_specific = Path("reports/event_specific_model_results.csv")
    if event_specific.exists():
        df = pd.read_csv(event_specific)
        for _, row in df[df["status"].eq("trained")].iterrows():
            subset_rows.append(
                {
                    "subset": row.get("event_model"),
                    "model": "XGBoost",
                    "status": "reference",
                    "samples": row.get("sample_count"),
                    "coverage": row.get("coverage"),
                    "accuracy": row.get("accuracy"),
                    "precision": row.get("precision"),
                    "recall": row.get("recall"),
                    "F1": row.get("F1"),
                    "ROC-AUC": row.get("ROC-AUC"),
                    "source": "reports/event_specific_model_results.csv",
                }
            )
    return pd.DataFrame(final_rows), pd.DataFrame(subset_rows)
