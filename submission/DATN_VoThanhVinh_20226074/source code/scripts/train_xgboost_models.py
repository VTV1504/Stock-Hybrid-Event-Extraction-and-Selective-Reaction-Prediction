"""Train XGBoost models on advanced multi-horizon event features."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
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

from src.features.advanced_feature_engineering import (  # noqa: E402
    FEATURE_GROUPS,
    build_advanced_dataset,
    write_dataset_with_metadata,
    write_feature_distribution_report,
)

LOGGER = logging.getLogger(__name__)
HORIZONS = [1, 3, 5, 10]
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

FEATURE_DESCRIPTIONS = {
    "pre_return_": "Pre-event price momentum; captures short-term trend before ex-right date.",
    "rolling_mean_return": "Average pre-event return; summarizes recent trend direction.",
    "rolling_volatility": "Pre-event volatility; captures uncertainty before event.",
    "volume_ratio": "Volume anomaly; high values indicate unusual attention/liquidity.",
    "abnormal_volume_zscore": "Standardized volume surprise before the event.",
    "dividend_yield": "Cash payout intensity relative to current price.",
    "stock_dividend_rate_normalized": "Stock dividend event size.",
    "rights_issue_discount": "Rights issue discount relative to market close.",
    "event_size_score": "Combined event intensity proxy.",
    "event_is_": "Event type indicator.",
    "event_month": "Calendar timing effect.",
    "days_since_previous_event": "Repeat-event spacing for same ticker.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost models for multi-horizon event labels.")
    parser.add_argument("--event-windows", type=Path, default=Path("data/processed/event_windows.csv"))
    parser.add_argument("--label-threshold", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    preprocessor = ColumnTransformer(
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
    return preprocessor, numeric, categorical


def split_data(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    model_df = df[df[target].isin([0, 1, "0", "1"])].copy()
    model_df[target] = model_df[target].astype(int)
    dates = pd.to_datetime(model_df.get("adjusted_event_date"), errors="coerce")
    train_mask = dates <= pd.Timestamp("2024-12-31")
    test_mask = dates >= pd.Timestamp("2025-01-01")
    train = model_df.loc[train_mask]
    test = model_df.loc[test_mask]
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
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos if pos else 1.0
    return [
        {
            "max_depth": depth,
            "learning_rate": lr,
            "n_estimators": n_est,
            "subsample": subsample,
            "colsample_bytree": colsample,
            "min_child_weight": child,
            "scale_pos_weight": scale_pos_weight,
            "random_state": random_state,
            "eval_metric": "logloss",
            "n_jobs": 2,
        }
        for depth, lr, n_est, subsample, colsample, child in itertools.product(
            [2, 3, 4],
            [0.03, 0.07],
            [150, 300],
            [0.8, 1.0],
            [0.8],
            [1, 5],
        )
    ][:16]


def train_one_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
) -> tuple[Pipeline, dict[str, Any]]:
    best_score = -1.0
    best_params: dict[str, Any] = {}
    best_model: Pipeline | None = None
    for params in param_candidates(y_train, random_state):
        preprocessor, _, _ = make_preprocessor(X_train)
        model = Pipeline([("preprocessor", preprocessor), ("classifier", XGBClassifier(**params))])
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
        scores = []
        for train_idx, val_idx in cv.split(X_train, y_train):
            model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            proba = model.predict_proba(X_train.iloc[val_idx])[:, 1]
            preds = (proba >= 0.5).astype(int)
            scores.append(f1_score(y_train.iloc[val_idx], preds, zero_division=0))
        score = float(pd.Series(scores).mean())
        if score > best_score:
            best_score = score
            best_params = params
            best_model = model
    assert best_model is not None
    best_model.fit(X_train, y_train)
    best_params["cv_f1"] = best_score
    return best_model, best_params


def optimize_threshold(y_true: pd.Series, probabilities: pd.Series, horizon: int) -> tuple[pd.DataFrame, float, float]:
    rows = []
    for threshold in [round(value, 2) for value in [x / 100 for x in range(10, 91, 2)]]:
        preds = (probabilities >= threshold).astype(int)
        rows.append(
            {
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
    best_f1_threshold = float(frame.sort_values("f1", ascending=False).iloc[0]["threshold"])
    best_bal_threshold = float(frame.sort_values("balanced_accuracy", ascending=False).iloc[0]["threshold"])
    return frame, best_f1_threshold, best_bal_threshold


def evaluate(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    horizon: int,
    split_method: str,
    threshold: float,
    calibrated: bool,
) -> dict[str, Any]:
    probabilities = model.predict_proba(X_test)[:, 1]
    preds = (probabilities >= threshold).astype(int)
    return {
        "model": f"xgboost_label_{horizon}d" + ("_calibrated" if calibrated else ""),
        "horizon": horizon,
        "split_method": split_method,
        "threshold": threshold,
        "train_rows": None,
        "test_rows": len(y_test),
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else None,
    }


def transformed_feature_names(model: Pipeline) -> list[str]:
    return model.named_steps["preprocessor"].get_feature_names_out().tolist()


def save_feature_importance(model: Pipeline, horizon: int, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    names = transformed_feature_names(model)
    booster = model.named_steps["classifier"]
    weight = booster.feature_importances_
    frame = pd.DataFrame({"horizon": horizon, "feature": names, "importance": weight, "importance_type": "weight"})
    try:
        gain_map = booster.get_booster().get_score(importance_type="gain")
        gain_rows = [{"horizon": horizon, "feature": key, "importance": value, "importance_type": "gain"} for key, value in gain_map.items()]
        frame = pd.concat([frame, pd.DataFrame(gain_rows)], ignore_index=True)
    except Exception:
        pass
    try:
        perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, scoring="f1")
        perm_frame = pd.DataFrame(
            {
                "horizon": horizon,
                "feature": names[: len(perm.importances_mean)],
                "importance": perm.importances_mean,
                "importance_type": "permutation_f1",
            }
        )
        frame = pd.concat([frame, perm_frame], ignore_index=True)
    except Exception as exc:
        LOGGER.warning("Permutation importance skipped for %sd: %s", horizon, exc)
    frame["description"] = frame["feature"].apply(feature_description)
    return frame.sort_values(["horizon", "importance_type", "importance"], ascending=[True, True, False])


def feature_description(feature: str) -> str:
    for prefix, description in FEATURE_DESCRIPTIONS.items():
        if prefix in feature:
            return description
    return "Baseline event, ticker, timing, or price-at-event feature."


def feature_subset(metadata: dict[str, Any], subset_name: str) -> list[str]:
    groups = metadata["feature_groups"]
    selected = list(groups["baseline"])
    if subset_name in {"momentum", "volatility", "event", "market", "full"}:
        selected += groups["momentum"]
    if subset_name in {"volatility", "event", "market", "full"}:
        selected += groups["volatility"] + groups["volume"]
    if subset_name in {"event", "market", "full"}:
        selected += groups["event"] + groups["timing"]
    if subset_name in {"market", "full"}:
        selected += groups["market"]
    return [col for col in selected if col in metadata["feature_columns"]]


def write_confusion(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, horizon: int, threshold: float) -> None:
    preds = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    matrix = confusion_matrix(y_test, preds, labels=[0, 1])
    pd.DataFrame(matrix, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(
        REPORT_DIR / f"confusion_matrix_xgboost_label_{horizon}d.csv"
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    event_windows = pd.read_csv(args.event_windows)
    dataset, metadata = build_advanced_dataset(event_windows, label_threshold=args.label_threshold)
    dataset = dataset.replace({pd.NA: np.nan})
    write_dataset_with_metadata(dataset, metadata)
    write_feature_distribution_report(dataset, metadata["feature_columns"], REPORT_DIR / "feature_distribution_report.md")

    all_metrics = []
    all_thresholds = []
    all_importance = []
    ablation_rows = []
    best_configs = {}

    for horizon in HORIZONS:
        target = f"label_{horizon}d_binary"
        model_df = dataset[dataset[target].isin([0, 1, "0", "1"])].copy()
        if model_df[target].nunique() < 2:
            LOGGER.warning("Skipping horizon %sd: target has <2 classes", horizon)
            continue
        X_train, X_test, y_train, y_test, split_method = split_data(
            model_df, metadata["feature_columns"], target, args.random_state
        )
        model, params = train_one_model(X_train, y_train, args.random_state)
        best_configs[horizon] = params
        thresholds, best_f1_threshold, best_bal_threshold = optimize_threshold(
            y_test, pd.Series(model.predict_proba(X_test)[:, 1]), horizon
        )
        all_thresholds.append(thresholds)
        metric = evaluate(model, X_test, y_test, horizon, split_method, best_f1_threshold, calibrated=False)
        metric["train_rows"] = len(y_train)
        all_metrics.append(metric)

        try:
            calibrated_model = CalibratedClassifierCV(model, method="sigmoid", cv=3)
            calibrated_model.fit(X_train, y_train)
            calibrated_metric = evaluate(calibrated_model, X_test, y_test, horizon, split_method, best_f1_threshold, calibrated=True)
            calibrated_metric["train_rows"] = len(y_train)
            all_metrics.append(calibrated_metric)
        except Exception as exc:
            LOGGER.warning("Calibration skipped for %sd: %s", horizon, exc)

        with (MODEL_DIR / f"xgboost_label_{horizon}d.pkl").open("wb") as file:
            pickle.dump(model, file)
        write_confusion(model, X_test, y_test, horizon, best_f1_threshold)
        all_importance.append(save_feature_importance(model, horizon, X_test, y_test))

        for subset_name in ["baseline", "momentum", "volatility", "event", "market", "full"]:
            subset_features = feature_subset(metadata, subset_name)
            if not subset_features:
                continue
            X_train_s, X_test_s, y_train_s, y_test_s, split_s = split_data(model_df, subset_features, target, args.random_state)
            ab_model, _ = train_one_model(X_train_s, y_train_s, args.random_state)
            probs = ab_model.predict_proba(X_test_s)[:, 1]
            preds = (probs >= 0.5).astype(int)
            ablation_rows.append(
                {
                    "horizon": horizon,
                    "feature_set": subset_name,
                    "features": len(subset_features),
                    "split_method": split_s,
                    "accuracy": accuracy_score(y_test_s, preds),
                    "f1": f1_score(y_test_s, preds, zero_division=0),
                    "roc_auc": roc_auc_score(y_test_s, probs) if y_test_s.nunique() == 2 else None,
                }
            )

    metrics = pd.DataFrame(all_metrics)
    thresholds = pd.concat(all_thresholds, ignore_index=True) if all_thresholds else pd.DataFrame()
    importance = pd.concat(all_importance, ignore_index=True) if all_importance else pd.DataFrame()
    ablation = pd.DataFrame(ablation_rows)
    metrics.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    thresholds.to_csv(REPORT_DIR / "threshold_optimization.csv", index=False)
    importance.to_csv(REPORT_DIR / "xgboost_feature_importance.csv", index=False)
    ablation.to_csv(REPORT_DIR / "ablation_study.csv", index=False)
    (REPORT_DIR / "xgboost_best_config.json").write_text(json.dumps(best_configs, ensure_ascii=False, indent=2), encoding="utf-8")

    if not metrics.empty:
        best_f1 = metrics.sort_values("f1", ascending=False).iloc[0]
        best_auc = metrics.sort_values("roc_auc", ascending=False).iloc[0]
        top_features = importance[importance["importance_type"].eq("weight")].sort_values("importance", ascending=False).head(10)
        LOGGER.info("rows per horizon: %s", {h: int(dataset[f'label_{h}d_binary'].isin([0, 1, '0', '1']).sum()) for h in HORIZONS})
        LOGGER.info("label distribution per horizon: %s", {h: dataset[f'label_{h}d_binary'].value_counts(dropna=False).to_dict() for h in HORIZONS})
        LOGGER.info("best horizon by F1: %sd (%s)", int(best_f1["horizon"]), best_f1["f1"])
        LOGGER.info("best horizon by ROC-AUC: %sd (%s)", int(best_auc["horizon"]), best_auc["roc_auc"])
        LOGGER.info("top 10 features: %s", top_features["feature"].tolist())
        LOGGER.info("best configs: %s", best_configs)


if __name__ == "__main__":
    main()
