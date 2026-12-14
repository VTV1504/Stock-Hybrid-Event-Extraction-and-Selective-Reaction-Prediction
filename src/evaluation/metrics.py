"""Robust binary and selective prediction metrics."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .prediction import binary_predictions


def safe_binary_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute metrics gracefully for empty and single-class samples."""

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0:
        return _empty_metrics()
    predictions = binary_predictions(p, threshold)
    two_classes = np.unique(y).size == 2
    return {
        "n": int(len(y)),
        "positive_prevalence": float(y.mean()),
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)) if two_classes else float("nan"),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if two_classes else float("nan"),
        "brier_score": float(brier_score_loss(y, p)),
    }


def choose_classification_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    objective: str = "balanced_accuracy",
    partition_name: str = "calibration_policy",
) -> tuple[float, pd.DataFrame]:
    """Select classification threshold using calibration-policy labels only."""

    if partition_name != "calibration_policy":
        raise ValueError("Classification threshold selection may only use calibration_policy.")
    rows = []
    for threshold in np.linspace(0.10, 0.90, 81):
        metrics = safe_binary_metrics(y_true, probabilities, float(threshold))
        rows.append({"threshold": float(threshold), **metrics})
    table = pd.DataFrame(rows)
    if objective not in table.columns:
        raise ValueError(f"Unknown threshold objective: {objective}")
    eligible = table.replace([np.inf, -np.inf], np.nan).dropna(subset=[objective])
    if eligible.empty:
        return 0.5, table
    best = eligible.sort_values([objective, "f1", "accuracy"], ascending=False).iloc[0]
    return float(best["threshold"]), table


def confidence_score(probabilities: np.ndarray) -> np.ndarray:
    """Return max(p, 1-p), the confidence used by the selection function."""

    p = np.asarray(probabilities, dtype=float)
    return np.maximum(p, 1.0 - p)


def evaluate_selective_predictions(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    classification_threshold: float,
    selection_threshold: float,
) -> dict[str, Any]:
    """Evaluate coverage, abstention, risk, and metrics on selected samples."""

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    selected = confidence_score(p) >= float(selection_threshold)
    selected_n = int(selected.sum())
    total = len(y)
    coverage = selected_n / total if total else 0.0
    abstained_n = total - selected_n
    if selected_n == 0:
        metrics = _empty_metrics()
        risk = float("nan")
        selective_accuracy = float("nan")
    else:
        metrics = safe_binary_metrics(y[selected], p[selected], classification_threshold)
        selective_accuracy = float(metrics["accuracy"])
        risk = 1.0 - selective_accuracy
    return {
        "selection_threshold": float(selection_threshold),
        "coverage": float(coverage),
        "selected_n": selected_n,
        "abstained_n": abstained_n,
        "abstention_rate": float(1.0 - coverage),
        "risk": risk,
        "selective_accuracy": selective_accuracy,
        "balanced_accuracy": metrics["balanced_accuracy"],
        "f1": metrics["f1"],
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
    }


def choose_selection_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    classification_threshold: float,
    minimum_coverage: float,
    minimum_samples: int,
    partition_name: str = "calibration_policy",
) -> tuple[float, pd.DataFrame]:
    """Choose confidence cutoff on calibration only with explicit coverage constraints."""

    if partition_name != "calibration_policy":
        raise ValueError("Selection threshold may only be selected on calibration_policy.")
    candidates = sorted(set(np.round(confidence_score(probabilities), 6).tolist() + [0.5]))
    rows = [
        evaluate_selective_predictions(y_true, probabilities, classification_threshold, value)
        for value in candidates
    ]
    table = pd.DataFrame(rows)
    eligible = table[
        (table["coverage"] >= minimum_coverage)
        & (table["selected_n"] >= minimum_samples)
        & table["selective_accuracy"].notna()
    ]
    if eligible.empty:
        return 0.5, table
    best = eligible.sort_values(
        ["selective_accuracy", "balanced_accuracy", "coverage"], ascending=[False, False, False]
    ).iloc[0]
    return float(best["selection_threshold"]), table


def risk_coverage_curve(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    classification_threshold: float,
    coverages: Iterable[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
) -> tuple[pd.DataFrame, float]:
    """Evaluate fixed coverage levels and compute trapezoidal AURC."""

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0:
        return pd.DataFrame(), float("nan")
    confidence = confidence_score(p)
    order = np.argsort(-confidence, kind="stable")
    rows = []
    for requested in coverages:
        selected_n = max(1, min(len(y), int(np.ceil(len(y) * float(requested)))))
        keep = order[:selected_n]
        metrics = safe_binary_metrics(y[keep], p[keep], classification_threshold)
        actual_coverage = selected_n / len(y)
        rows.append(
            {
                "requested_coverage": float(requested),
                "coverage": float(actual_coverage),
                "selected_n": selected_n,
                "abstained_n": len(y) - selected_n,
                "abstention_rate": 1.0 - actual_coverage,
                "risk": 1.0 - float(metrics["accuracy"]),
                "selective_accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "f1": metrics["f1"],
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
            }
        )
    table = pd.DataFrame(rows).sort_values("coverage")
    aurc = float(np.trapezoid(table["risk"], table["coverage"]))
    return table.sort_values("coverage", ascending=False).reset_index(drop=True), aurc


def _empty_metrics() -> dict[str, Any]:
    return {
        "n": 0,
        "positive_prevalence": float("nan"),
        "accuracy": float("nan"),
        "balanced_accuracy": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "brier_score": float("nan"),
    }
