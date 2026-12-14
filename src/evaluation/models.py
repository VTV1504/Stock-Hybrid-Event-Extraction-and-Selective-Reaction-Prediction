"""Comparable baseline and XGBoost model definitions for revision experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class MajorityClassClassifier(BaseEstimator, ClassifierMixin):
    """Probability baseline equal to the training positive prevalence."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "MajorityClassClassifier":
        labels = np.asarray(y, dtype=int)
        self.positive_probability_ = float(labels.mean())
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probability = np.full(len(X), self.positive_probability_, dtype=float)
        return np.column_stack([1.0 - probability, probability])


class EventPriorClassifier(BaseEstimator, ClassifierMixin):
    """Smoothed event-type prior learned from training events only."""

    def __init__(self, event_column: str = "event_type", smoothing: float = 5.0) -> None:
        self.event_column = event_column
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "EventPriorClassifier":
        labels = pd.Series(np.asarray(y, dtype=int), index=X.index)
        self.global_prior_ = float(labels.mean())
        frame = pd.DataFrame({"event": X[self.event_column].astype(str), "label": labels})
        stats = frame.groupby("event")["label"].agg(["sum", "count"])
        self.priors_ = (
            stats["sum"] + self.smoothing * self.global_prior_
        ) / (stats["count"] + self.smoothing)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probability = X[self.event_column].astype(str).map(self.priors_).fillna(self.global_prior_).to_numpy(dtype=float)
        return np.column_stack([1.0 - probability, probability])


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a cross-version compatible one-hot encoder."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create train-fitted numeric and categorical preprocessing."""

    observed = [column for column in X.columns if X[column].notna().any()]
    observed_frame = X[observed]
    numeric = observed_frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in observed if column not in numeric]
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_one_hot_encoder()),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


@dataclass(frozen=True)
class ModelCandidate:
    """Named estimator candidate and serialized hyperparameters."""

    name: str
    candidate_id: str
    estimator: Any
    parameters: dict[str, Any]


def model_candidates(name: str, config: dict[str, Any], random_seed: int) -> list[ModelCandidate]:
    """Build bounded model candidates; selection is performed on train-only CV."""

    if name == "majority_class":
        return [ModelCandidate(name, "majority", MajorityClassClassifier(), {})]
    if name == "event_prior":
        return [ModelCandidate(name, "event_prior", EventPriorClassifier(), {"smoothing": 5.0})]
    if name == "logistic_regression":
        return [
            ModelCandidate(
                name,
                f"C={value}",
                LogisticRegression(
                    C=float(value),
                    class_weight=config.get("class_weight", "balanced"),
                    max_iter=int(config.get("max_iter", 2000)),
                    random_state=random_seed,
                ),
                {"C": float(value)},
            )
            for value in config["C"]
        ]
    if name == "random_forest":
        return [
            ModelCandidate(
                name,
                f"depth={depth}",
                RandomForestClassifier(
                    n_estimators=int(config["n_estimators"]),
                    max_depth=int(depth),
                    min_samples_leaf=int(config["min_samples_leaf"]),
                    class_weight=config.get("class_weight", "balanced"),
                    random_state=random_seed,
                    n_jobs=-1,
                ),
                {"max_depth": int(depth), "n_estimators": int(config["n_estimators"])},
            )
            for depth in config["max_depth"]
        ]
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("xgboost is required for the revision experiment") from exc
        candidates = []
        for estimators, depth in zip(config["n_estimators"], config["max_depth"]):
            params = {
                "n_estimators": int(estimators),
                "max_depth": int(depth),
                "learning_rate": float(config["learning_rate"]),
                "subsample": float(config["subsample"]),
                "colsample_bytree": float(config["colsample_bytree"]),
                "min_child_weight": float(config["min_child_weight"]),
                "reg_alpha": float(config["reg_alpha"]),
                "reg_lambda": float(config["reg_lambda"]),
                "random_state": random_seed,
                "eval_metric": "logloss",
                "n_jobs": 2,
            }
            candidates.append(ModelCandidate(name, f"n={estimators},depth={depth}", XGBClassifier(**params), params))
        return candidates
    raise ValueError(f"Unknown model: {name}")


def wrap_pipeline(candidate: ModelCandidate, X_train: pd.DataFrame) -> Any:
    """Wrap feature-based estimators in train-fitted preprocessing."""

    if candidate.name in {"majority_class", "event_prior"}:
        return candidate.estimator
    return Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", candidate.estimator)])
