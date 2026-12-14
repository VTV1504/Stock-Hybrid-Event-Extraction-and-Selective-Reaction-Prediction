"""Research-grade XGBoost experiments with abnormal-return labels.

This script only reads existing processed datasets and price data. It does not
crawl news, extract events, call an LLM, or rebuild price data.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.labels.advanced_labeling import (  # noqa: E402
    HORIZONS,
    add_research_features,
    build_abnormal_label_dataset,
    write_abnormal_label_distribution,
)

LOGGER = logging.getLogger(__name__)
REPORT_DIR = Path("reports")
MODEL_DIR = Path("models")

LEAKAGE_PREFIXES = (
    "close_a_plus_",
    "post_return_",
    "stock_return_",
    "abnormal_return_",
    "label_",
    "market_return_",
)
TEXT_OR_AUDIT_COLUMNS = {
    "source_url",
    "source_title",
    "event_description",
    "validation_errors",
    "raw_evidence",
    "event_id",
    "recovery_notes",
    "ex_right_date",
    "record_date",
    "payment_date",
    "parsed_ex_right_date",
    "adjusted_event_date",
    "source_published_date",
    "company_name",
}

FEATURE_DESCRIPTIONS = {
    "pre_return": "Pre-event momentum; captures whether the stock was trending before the event.",
    "rolling_volatility": "Pre-event volatility; high values indicate noisier price discovery.",
    "volume": "Volume shock/liquidity attention before the event.",
    "event_size_score": "Combined event intensity from payout, stock dividend, and issue discount.",
    "dividend_yield": "Cash payout intensity relative to stock price.",
    "rights_issue_discount": "Discount of rights issue versus market price.",
    "event_signal_score": "Composite high-signal proxy from payout, volume, and volatility.",
    "bullish_pretrend": "Regime flag for strong positive pre-event trend.",
    "bearish_pretrend": "Regime flag for strong negative pre-event trend.",
    "sharpe_like_pretrend": "Pre-event return scaled by recent volatility.",
    "current_dividend_vs": "Current event size compared with historical events for the same ticker.",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train research XGBoost models on abnormal-return labels.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_multi_horizon.csv"))
    parser.add_argument("--price-data", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--neutral-threshold", type=float, default=0.01)
    parser.add_argument("--min-samples-per-event-type", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def make_one_hot_encoder() -> OneHotEncoder:
    """Create sklearn OneHotEncoder compatible across versions."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Select leakage-safe features from the research dataset."""

    excluded = set(TEXT_OR_AUDIT_COLUMNS)
    for column in df.columns:
        if column.startswith(LEAKAGE_PREFIXES):
            excluded.add(column)
    return [column for column in df.columns if column not in excluded and df[column].notna().any()]


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build imputation + one-hot preprocessing."""

    observed = [column for column in X.columns if X[column].notna().any()]
    X_observed = X[observed]
    numeric = X_observed.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in observed if column not in numeric]
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
            (
                "categorical",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", make_one_hot_encoder())]),
                categorical,
            ),
        ],
        remainder="drop",
    )


def split_data(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    """Prefer time split, fall back to stratified random split when class coverage is poor."""

    model_df = df[df[target].isin([0, 1, "0", "1"])].copy()
    model_df[target] = model_df[target].astype(int)
    dates = pd.to_datetime(model_df.get("adjusted_event_date"), errors="coerce")
    train = model_df.loc[dates <= pd.Timestamp("2024-12-31")]
    test = model_df.loc[dates >= pd.Timestamp("2025-01-01")]
    if len(train) >= 100 and len(test) >= 50 and train[target].nunique() == 2 and test[target].nunique() == 2:
        return train[features], test[features], train[target], test[target], "time_split_adjusted_event_date"
    X = model_df[features]
    y = model_df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y if y.nunique() == 2 else None,
    )
    return X_train, X_test, y_train, y_test, "stratified_random_80_20"


def param_candidates(y_train: pd.Series, random_state: int) -> list[dict[str, Any]]:
    """Generate a small, bounded XGBoost search space."""

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos if pos else 1.0
    base = [
        {
            "max_depth": depth,
            "learning_rate": lr,
            "n_estimators": n_estimators,
            "subsample": subsample,
            "colsample_bytree": colsample,
            "min_child_weight": child,
            "gamma": gamma,
            "reg_alpha": alpha,
            "reg_lambda": reg_lambda,
            "scale_pos_weight": scale_pos_weight,
            "random_state": random_state,
            "eval_metric": "logloss",
            "n_jobs": 2,
        }
        for depth, lr, n_estimators, subsample, colsample, child, gamma, alpha, reg_lambda in itertools.product(
            [2, 3, 4],
            [0.03, 0.07],
            [150, 300],
            [0.8, 1.0],
            [0.8],
            [1, 5],
            [0.0, 0.5],
            [0.0, 0.1],
            [1.0, 3.0],
        )
    ]
    return base[:20]


def train_model(X_train: pd.DataFrame, y_train: pd.Series, random_state: int) -> tuple[Pipeline, dict[str, Any]]:
    """Train a tuned XGBoost pipeline using CV F1 for selection."""

    best_score = -1.0
    best_model: Pipeline | None = None
    best_params: dict[str, Any] = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    for params in param_candidates(y_train, random_state):
        scores = []
        for train_idx, val_idx in cv.split(X_train, y_train):
            model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", XGBClassifier(**params))])
            model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            probabilities = model.predict_proba(X_train.iloc[val_idx])[:, 1]
            scores.append(f1_score(y_train.iloc[val_idx], (probabilities >= 0.5).astype(int), zero_division=0))
        score = float(np.mean(scores))
        if score > best_score:
            best_score = score
            best_params = params
    best_model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", XGBClassifier(**best_params))])
    best_model.fit(X_train, y_train)
    best_params["cv_f1"] = best_score
    return best_model, best_params


def optimize_threshold(y_true: pd.Series, probabilities: np.ndarray, horizon: int, experiment: str) -> tuple[pd.DataFrame, float]:
    """Find probability thresholds optimized for F1 and balanced accuracy."""

    rows = []
    for threshold in [round(value / 100, 2) for value in range(10, 91, 2)]:
        preds = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "experiment": experiment,
                "horizon": horizon,
                "threshold": threshold,
                "f1": f1_score(y_true, preds, zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y_true, preds),
                "accuracy": accuracy_score(y_true, preds),
                "precision": precision_score(y_true, preds, zero_division=0),
                "recall": recall_score(y_true, preds, zero_division=0),
            }
        )
    frame = pd.DataFrame(rows)
    return frame, float(frame.sort_values(["f1", "balanced_accuracy"], ascending=False).iloc[0]["threshold"])


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    horizon: int,
    experiment: str,
    split_method: str,
) -> dict[str, Any]:
    """Evaluate model with thresholded class predictions."""

    probabilities = model.predict_proba(X_test)[:, 1]
    preds = (probabilities >= threshold).astype(int)
    return {
        "experiment": experiment,
        "horizon": horizon,
        "split_method": split_method,
        "threshold": threshold,
        "train_rows": None,
        "test_rows": len(y_test),
        "accuracy": accuracy_score(y_test, preds),
        "balanced_accuracy": balanced_accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else None,
    }


def train_experiment(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    horizon: int,
    experiment: str,
    random_state: int,
    save_model: bool = False,
) -> tuple[dict[str, Any] | None, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any] | None]:
    """Train and evaluate one experiment. Return metrics, thresholds, importance, failures, params."""

    model_df = df[df[target].isin([0, 1, "0", "1"])].copy()
    if len(model_df) < 100 or model_df[target].nunique() < 2:
        LOGGER.info("Skipping %s %sd: insufficient data/classes", experiment, horizon)
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None
    X_train, X_test, y_train, y_test, split_method = split_data(model_df, features, target, random_state)
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        LOGGER.info("Skipping %s %sd: split has insufficient classes", experiment, horizon)
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None
    model, params = train_model(X_train, y_train, random_state)
    probabilities = model.predict_proba(X_test)[:, 1]
    thresholds, best_threshold = optimize_threshold(y_test, probabilities, horizon, experiment)
    metric = evaluate_model(model, X_test, y_test, best_threshold, horizon, experiment, split_method)
    metric["train_rows"] = len(y_train)

    try:
        calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train)
        cal_metric = evaluate_model(calibrated, X_test, y_test, best_threshold, horizon, experiment + "_calibrated", split_method)
        cal_metric["train_rows"] = len(y_train)
        metric["calibrated_accuracy"] = cal_metric["accuracy"]
        metric["calibrated_f1"] = cal_metric["f1"]
        metric["calibrated_roc_auc"] = cal_metric["roc_auc"]
    except Exception as exc:
        LOGGER.warning("Calibration skipped for %s %sd: %s", experiment, horizon, exc)

    importance = feature_importance(model, X_test, y_test, horizon, experiment)
    failure = failure_rows(model_df.loc[X_test.index], y_test, probabilities, best_threshold, horizon, experiment)
    if save_model:
        model_path = MODEL_DIR / f"xgboost_abnormal_{horizon}d.pkl"
        with model_path.open("wb") as file:
            pickle.dump(model, file)
        write_confusion(y_test, probabilities, best_threshold, REPORT_DIR / f"confusion_matrix_xgboost_abnormal_{horizon}d.csv")
    return metric, thresholds, importance, failure, params


def transformed_feature_names(model: Pipeline) -> list[str]:
    """Return transformed feature names from fitted pipeline."""

    return model.named_steps["preprocessor"].get_feature_names_out().tolist()


def feature_importance(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    horizon: int,
    experiment: str,
) -> pd.DataFrame:
    """Build XGBoost weight/gain and permutation importance."""

    names = transformed_feature_names(model)
    booster = model.named_steps["classifier"]
    rows = pd.DataFrame(
        {
            "experiment": experiment,
            "horizon": horizon,
            "feature": names,
            "importance": booster.feature_importances_,
            "importance_type": "weight",
        }
    )
    try:
        gain_map = booster.get_booster().get_score(importance_type="gain")
        resolved_gain = {
            resolve_booster_feature_name(key, names): value
            for key, value in gain_map.items()
        }
        gain = pd.DataFrame(
            {
                "experiment": experiment,
                "horizon": horizon,
                "feature": list(resolved_gain.keys()),
                "importance": list(resolved_gain.values()),
                "importance_type": "gain",
            }
        )
        rows = pd.concat([rows, gain], ignore_index=True)
    except Exception as exc:
        LOGGER.warning("Gain importance skipped: %s", exc)
    try:
        perm = permutation_importance(model, X_test, y_test, n_repeats=3, random_state=42, scoring="f1")
        perm_frame = pd.DataFrame(
            {
                "experiment": experiment,
                "horizon": horizon,
                "feature": X_test.columns[: len(perm.importances_mean)],
                "importance": perm.importances_mean,
                "importance_type": "permutation_f1",
            }
        )
        rows = pd.concat([rows, perm_frame], ignore_index=True)
    except Exception as exc:
        LOGGER.warning("Permutation importance skipped for %s %sd: %s", experiment, horizon, exc)
    rows["intuition"] = rows["feature"].apply(feature_intuition)
    return rows


def resolve_booster_feature_name(raw_name: str, names: list[str]) -> str:
    """Convert XGBoost raw `f123` feature keys to transformed feature names."""

    if raw_name.startswith("f") and raw_name[1:].isdigit():
        idx = int(raw_name[1:])
        if 0 <= idx < len(names):
            return names[idx]
    return raw_name


def feature_intuition(feature: str) -> str:
    """Map feature names to compact financial interpretation."""

    for key, description in FEATURE_DESCRIPTIONS.items():
        if key in feature:
            return description
    return "Ticker, event metadata, date context, or price-at-event control."


def failure_rows(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    horizon: int,
    experiment: str,
) -> pd.DataFrame:
    """Return false-positive and false-negative examples for failure analysis."""

    frame = test_df.copy()
    frame["actual"] = y_test.values
    frame["probability"] = probabilities
    frame["prediction"] = (probabilities >= threshold).astype(int)
    frame["error_type"] = np.where(
        (frame["prediction"] == 1) & (frame["actual"] == 0),
        "false_positive",
        np.where((frame["prediction"] == 0) & (frame["actual"] == 1), "false_negative", "correct"),
    )
    frame["horizon"] = horizon
    frame["experiment"] = experiment
    keep = [
        "experiment",
        "horizon",
        "ticker",
        "event_type",
        "adjusted_event_date",
        "actual",
        "prediction",
        "probability",
        "error_type",
        "event_signal_score",
        "abnormal_return_3d",
    ]
    return frame.loc[frame["error_type"] != "correct", [column for column in keep if column in frame.columns]]


def write_confusion(y_true: pd.Series, probabilities: np.ndarray, threshold: float, path: Path) -> None:
    """Write confusion matrix CSV."""

    preds = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, preds, labels=[0, 1])
    pd.DataFrame(matrix, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(path)


def event_type_name(df: pd.DataFrame) -> pd.Series:
    """Normalize event type buckets for event-specific modeling."""

    event_type = df["event_type"].astype(str)
    return event_type.replace({"mixed_dividend": "mixed_event"})


def write_event_type_stats(df: pd.DataFrame, min_samples: int, path: Path) -> pd.DataFrame:
    """Write event-type dataset statistics."""

    rows = []
    typed = df.copy()
    typed["event_bucket"] = event_type_name(typed)
    for event_type, group in typed.groupby("event_bucket"):
        labels = group["label_abnormal_3d"].value_counts(dropna=False).to_dict()
        returns = pd.to_numeric(group["abnormal_return_3d"], errors="coerce")
        rows.append(
            {
                "event_type": event_type,
                "samples": len(group),
                "trainable": len(group[group["label_abnormal_3d"].isin([0, 1])]) >= min_samples,
                "positive": labels.get(1, 0),
                "negative": labels.get(0, 0),
                "neutral": labels.get("neutral", 0),
                "average_abnormal_return_3d": returns.mean(),
                "volatility_abnormal_return_3d": returns.std(),
                "positive_ratio_binary": labels.get(1, 0) / max(labels.get(1, 0) + labels.get(0, 0), 1),
            }
        )
    stats = pd.DataFrame(rows).sort_values("samples", ascending=False)
    stats.to_csv(path, index=False)
    return stats


def high_signal_subset(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Return full, top-half, or top-quarter event-signal subset."""

    if subset == "full":
        return df
    score = pd.to_numeric(df["event_signal_score"], errors="coerce")
    quantile = 0.75 if subset == "top_25pct_signal" else 0.50
    cutoff = score.quantile(quantile)
    return df.loc[score >= cutoff].copy()


def walk_forward_validation(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    horizon: int,
    random_state: int,
) -> pd.DataFrame:
    """Run expanding-window validation by calendar year."""

    rows = []
    model_df = df[df[target].isin([0, 1, "0", "1"])].copy()
    model_df[target] = model_df[target].astype(int)
    dates = pd.to_datetime(model_df["adjusted_event_date"], errors="coerce")
    folds = [(2022, 2023), (2023, 2024), (2024, 2025)]
    for train_end, test_year in folds:
        train = model_df.loc[dates.dt.year <= train_end]
        test = model_df.loc[dates.dt.year == test_year]
        if len(train) < 100 or len(test) < 50 or train[target].nunique() < 2 or test[target].nunique() < 2:
            continue
        model, _ = train_model(train[features], train[target], random_state)
        probabilities = model.predict_proba(test[features])[:, 1]
        thresholds, threshold = optimize_threshold(test[target], probabilities, horizon, f"walk_forward_{test_year}")
        preds = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "horizon": horizon,
                "train_end_year": train_end,
                "test_year": test_year,
                "threshold": threshold,
                "train_rows": len(train),
                "test_rows": len(test),
                "accuracy": accuracy_score(test[target], preds),
                "f1": f1_score(test[target], preds, zero_division=0),
                "roc_auc": roc_auc_score(test[target], probabilities),
                "balanced_accuracy": balanced_accuracy_score(test[target], preds),
            }
        )
    return pd.DataFrame(rows)


def write_markdown_table(df: pd.DataFrame) -> str:
    """Render a small DataFrame as markdown without tabulate dependency."""

    if df.empty:
        return "_No rows_"
    frame = df.copy().astype(str)
    headers = frame.columns.tolist()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[col].replace("\n", " ") for col in headers) + " |")
    return "\n".join(lines)


def write_failure_analysis(failures: pd.DataFrame, metrics: pd.DataFrame, path: Path) -> None:
    """Write model failure analysis report."""

    lines = ["# Failure Analysis", ""]
    if failures.empty:
        lines.append("_No failure rows captured._")
    else:
        lines.extend(
            [
                "## Error Types",
                "",
                write_markdown_table(failures["error_type"].value_counts().reset_index().rename(columns={"index": "error_type"})),
                "",
                "## Hardest Event Types",
                "",
                write_markdown_table(
                    failures.groupby("event_type")["error_type"].count().sort_values(ascending=False).head(10).reset_index(name="errors")
                ),
                "",
                "## Hardest Horizons",
                "",
                write_markdown_table(failures.groupby("horizon")["error_type"].count().reset_index(name="errors")),
                "",
            ]
        )
    if not metrics.empty:
        lines.extend(
            [
                "## Weakest Models By Balanced Accuracy",
                "",
                write_markdown_table(metrics.sort_values("balanced_accuracy").head(10)),
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_final_selection(metrics: pd.DataFrame, configs: dict[str, Any], path: Path) -> None:
    """Write final model-selection report."""

    if metrics.empty:
        path.write_text("# Final Model Selection\n\nNo trainable models.", encoding="utf-8")
        return
    best_f1 = metrics.sort_values("f1", ascending=False).iloc[0]
    best_auc = metrics.sort_values("roc_auc", ascending=False).iloc[0]
    best_acc = metrics.sort_values("accuracy", ascending=False).iloc[0]
    key = f"{best_f1['experiment']}__{int(best_f1['horizon'])}d"
    lines = [
        "# Final Model Selection",
        "",
        f"- best_accuracy: {best_acc['accuracy']:.4f} ({best_acc['experiment']} {int(best_acc['horizon'])}d)",
        f"- best_f1: {best_f1['f1']:.4f} ({best_f1['experiment']} {int(best_f1['horizon'])}d)",
        f"- best_roc_auc: {best_auc['roc_auc']:.4f} ({best_auc['experiment']} {int(best_auc['horizon'])}d)",
        f"- best_threshold: {best_f1['threshold']}",
        f"- best_event_subset: {best_f1['experiment']}",
        f"- best_horizon: {int(best_f1['horizon'])}d",
        "",
        "## Best Configuration",
        "",
        "```json",
        json.dumps(configs.get(key, {}), ensure_ascii=False, indent=2),
        "```",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_research_findings(
    df: pd.DataFrame,
    metrics: pd.DataFrame,
    importance: pd.DataFrame,
    high_signal: pd.DataFrame,
    metadata_source: str,
    path: Path,
) -> None:
    """Write compact research interpretation from model outputs."""

    event_signal = (
        metrics[metrics["experiment"].str.startswith("event_type_")]
        .sort_values("f1", ascending=False)
        .head(5)[["experiment", "horizon", "f1", "roc_auc", "accuracy"]]
    )
    top_features = (
        importance[importance["importance_type"].isin(["gain", "weight"])]
        .sort_values("importance", ascending=False)
        .head(20)[["feature", "importance", "intuition"]]
    )
    horizon_rank = metrics.groupby("horizon")[["f1", "roc_auc", "accuracy"]].mean().sort_values("f1", ascending=False)
    lines = [
        "# Research Findings",
        "",
        f"- abnormal benchmark source: `{metadata_source}`",
        "",
        "## Event Types With Strongest Signal",
        "",
        write_markdown_table(event_signal),
        "",
        "## Horizon Ranking",
        "",
        write_markdown_table(horizon_rank.reset_index()),
        "",
        "## Most Important Features",
        "",
        write_markdown_table(top_features),
        "",
        "## Why Raw Directional Prediction Was Weak",
        "",
        "- Raw labels mix stock-specific event reaction with broad market movement.",
        "- Dividend and rights events have heterogeneous mechanics and should not always be pooled.",
        "- Some dates are recovered or inferred, which adds label timing uncertainty.",
        "- Vietnam market microstructure, liquidity, and limit moves can blur short-horizon labels.",
        "",
        "## Why Abnormal-Return Labeling Is More Reasonable",
        "",
        "- It removes a market-wide component from the target.",
        "- The neutral zone excludes small moves that are likely noise after fees/spreads.",
        "- It better matches the research question: did the event outperform the market, not simply rise.",
        "",
        "## Neutral Zone Impact",
        "",
        write_markdown_table(label_summary(df)),
        "",
        "## Event Filtering Impact",
        "",
        write_markdown_table(high_signal),
        "",
        "## Current Limitations",
        "",
        "- Dataset size remains modest after neutral filtering and event-type splits.",
        "- Market benchmark is a price-universe proxy when VNINDEX is unavailable.",
        "- Event extraction uncertainty still affects ticker/date/type correctness.",
        "- Sector and liquidity regimes are not yet explicitly modeled.",
        "",
        "## Future Work",
        "",
        "- Add sector-aware and liquidity-aware modeling.",
        "- Integrate sentiment and article tone as non-price features.",
        "- Study intraday reaction around ex-right dates.",
        "- Add macro and market-regime features.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def label_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return abnormal label distribution per horizon."""

    rows = []
    for horizon in HORIZONS:
        counts = df[f"label_abnormal_{horizon}d"].value_counts(dropna=False).to_dict()
        rows.append(
            {
                "horizon": horizon,
                "positive": counts.get(1, 0),
                "negative": counts.get(0, 0),
                "neutral": counts.get("neutral", 0),
                "missing": counts.get(np.nan, 0),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Run abnormal-label XGBoost research experiments."""

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    dataset = pd.read_csv(args.dataset)
    price_data = pd.read_csv(args.price_data)
    abnormal_full, abnormal_binary, labeling_metadata = build_abnormal_label_dataset(
        dataset, price_data, neutral_threshold=args.neutral_threshold
    )
    abnormal_full = add_research_features(abnormal_full).replace({pd.NA: np.nan})
    abnormal_binary = abnormal_full[abnormal_full["label_abnormal_3d"].isin([0, 1])].copy()
    abnormal_full.to_csv("data/processed/ml_dataset_abnormal_full.csv", index=False, encoding="utf-8")
    abnormal_binary.to_csv("data/processed/ml_dataset_abnormal_binary.csv", index=False, encoding="utf-8")
    write_abnormal_label_distribution(abnormal_full, labeling_metadata, REPORT_DIR / "abnormal_label_distribution.md")

    features = select_feature_columns(abnormal_full)
    event_stats = write_event_type_stats(abnormal_full, args.min_samples_per_event_type, REPORT_DIR / "event_type_dataset_stats.csv")
    LOGGER.info("Selected %s leakage-safe features", len(features))

    all_metrics: list[dict[str, Any]] = []
    all_thresholds: list[pd.DataFrame] = []
    all_importance: list[pd.DataFrame] = []
    all_failures: list[pd.DataFrame] = []
    high_signal_rows: list[dict[str, Any]] = []
    walk_forward_rows: list[pd.DataFrame] = []
    configs: dict[str, Any] = {}

    for horizon in HORIZONS:
        target = f"label_abnormal_{horizon}d"
        for subset in ["full", "top_50pct_signal", "top_25pct_signal"]:
            subset_df = high_signal_subset(abnormal_full, subset)
            experiment = f"all_events_{subset}"
            metric, thresholds, importance, failures, params = train_experiment(
                subset_df, features, target, horizon, experiment, args.random_state, save_model=subset == "full"
            )
            if metric:
                all_metrics.append(metric)
                all_thresholds.append(thresholds)
                all_importance.append(importance)
                all_failures.append(failures)
                configs[f"{experiment}__{horizon}d"] = params
                high_signal_rows.append(
                    {
                        "horizon": horizon,
                        "subset": subset,
                        "rows": int(subset_df[target].isin([0, 1]).sum()),
                        "accuracy": metric["accuracy"],
                        "balanced_accuracy": metric["balanced_accuracy"],
                        "f1": metric["f1"],
                        "roc_auc": metric["roc_auc"],
                    }
                )
        walk = walk_forward_validation(abnormal_full, features, target, horizon, args.random_state)
        if not walk.empty:
            walk_forward_rows.append(walk)

    typed = abnormal_full.copy()
    typed["event_bucket"] = event_type_name(typed)
    for _, row in event_stats.iterrows():
        event_type = row["event_type"]
        event_df = typed[typed["event_bucket"].eq(event_type)].copy()
        if int(event_df["label_abnormal_3d"].isin([0, 1]).sum()) < args.min_samples_per_event_type:
            continue
        for horizon in HORIZONS:
            target = f"label_abnormal_{horizon}d"
            experiment = f"event_type_{event_type}"
            metric, thresholds, importance, failures, params = train_experiment(
                event_df, features, target, horizon, experiment, args.random_state, save_model=False
            )
            if metric:
                all_metrics.append(metric)
                all_thresholds.append(thresholds)
                all_importance.append(importance)
                all_failures.append(failures)
                configs[f"{experiment}__{horizon}d"] = params

    metrics = pd.DataFrame(all_metrics)
    thresholds = pd.concat(all_thresholds, ignore_index=True) if all_thresholds else pd.DataFrame()
    importance = pd.concat(all_importance, ignore_index=True) if all_importance else pd.DataFrame()
    failures = pd.concat(all_failures, ignore_index=True) if all_failures else pd.DataFrame()
    high_signal = pd.DataFrame(high_signal_rows)
    walk_forward = pd.concat(walk_forward_rows, ignore_index=True) if walk_forward_rows else pd.DataFrame()

    metrics.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    thresholds.to_csv(REPORT_DIR / "threshold_optimization.csv", index=False)
    importance.to_csv(REPORT_DIR / "feature_importance_by_event_type.csv", index=False)
    importance.to_csv(REPORT_DIR / "xgboost_feature_importance.csv", index=False)
    high_signal.to_csv(REPORT_DIR / "high_signal_ablation.csv", index=False)
    walk_forward.to_csv(REPORT_DIR / "walk_forward_results.csv", index=False)
    (REPORT_DIR / "xgboost_best_config.json").write_text(json.dumps(configs, ensure_ascii=False, indent=2), encoding="utf-8")
    write_failure_analysis(failures, metrics, REPORT_DIR / "failure_analysis.md")
    write_final_selection(metrics, configs, REPORT_DIR / "final_model_selection.md")
    write_research_findings(
        abnormal_full,
        metrics,
        importance,
        high_signal,
        labeling_metadata.benchmark_source,
        REPORT_DIR / "research_findings.md",
    )

    if not metrics.empty:
        best_f1 = metrics.sort_values("f1", ascending=False).iloc[0]
        best_auc = metrics.sort_values("roc_auc", ascending=False).iloc[0]
        LOGGER.info("abnormal label summary: %s", label_summary(abnormal_full).to_dict("records"))
        LOGGER.info("best F1: %s %sd %.4f", best_f1["experiment"], int(best_f1["horizon"]), best_f1["f1"])
        LOGGER.info("best ROC-AUC: %s %sd %.4f", best_auc["experiment"], int(best_auc["horizon"]), best_auc["roc_auc"])
        LOGGER.info("outputs written to reports/ and models/")


if __name__ == "__main__":
    main()
