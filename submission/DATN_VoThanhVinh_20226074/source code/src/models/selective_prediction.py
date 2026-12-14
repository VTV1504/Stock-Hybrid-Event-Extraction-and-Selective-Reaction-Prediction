"""Coverage-aware selective prediction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


@dataclass(frozen=True)
class SelectiveInputs:
    """Inputs for selective prediction evaluation."""

    y_true: pd.Series
    probabilities: np.ndarray
    threshold: float
    event_signal_score: pd.Series | None = None
    calibrated_probabilities: np.ndarray | None = None


def probability_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Compute Bernoulli entropy for model probabilities."""

    clipped = np.clip(probabilities, 1e-9, 1 - 1e-9)
    return -(clipped * np.log2(clipped) + (1 - clipped) * np.log2(1 - clipped))


def prediction_margin(probabilities: np.ndarray) -> np.ndarray:
    """Return distance from the decision boundary, larger means more certain."""

    return np.abs(probabilities - 0.5)


def coverage_evaluation(
    inputs: SelectiveInputs,
    coverages: Iterable[float] = (1.0, 0.75, 0.5, 0.25),
) -> pd.DataFrame:
    """Evaluate accuracy/F1/AUC after keeping only high-confidence events."""

    rows = []
    strategies: dict[str, np.ndarray] = {
        "probability_margin": prediction_margin(inputs.probabilities),
        "low_entropy": -probability_entropy(inputs.probabilities),
    }
    if inputs.calibrated_probabilities is not None:
        strategies["calibrated_probability_margin"] = prediction_margin(inputs.calibrated_probabilities)
        strategies["calibrated_low_entropy"] = -probability_entropy(inputs.calibrated_probabilities)
    if inputs.event_signal_score is not None:
        strategies["event_signal_score"] = pd.to_numeric(inputs.event_signal_score, errors="coerce").fillna(0).to_numpy()
        strategies["hybrid_margin_signal"] = rank_average(
            prediction_margin(inputs.probabilities),
            strategies["event_signal_score"],
        )

    y_true = inputs.y_true.astype(int).reset_index(drop=True)
    probabilities = pd.Series(inputs.probabilities).reset_index(drop=True)
    for strategy, score in strategies.items():
        score_series = pd.Series(score).replace([np.inf, -np.inf], np.nan).fillna(-np.inf).reset_index(drop=True)
        order = score_series.sort_values(ascending=False).index
        for coverage in coverages:
            keep_count = max(1, int(round(len(order) * coverage)))
            keep = order[:keep_count]
            y_subset = y_true.iloc[keep]
            p_subset = probabilities.iloc[keep]
            preds = (p_subset >= inputs.threshold).astype(int)
            rows.append(
                {
                    "subset_strategy": strategy,
                    "coverage": coverage,
                    "sample_count": len(keep),
                    "threshold": inputs.threshold,
                    "accuracy": accuracy_score(y_subset, preds),
                    "f1": f1_score(y_subset, preds, zero_division=0),
                    "roc_auc": roc_auc_score(y_subset, p_subset) if y_subset.nunique() == 2 else None,
                    "positive_rate": float(y_subset.mean()) if len(y_subset) else None,
                }
            )
    return pd.DataFrame(rows)


def rank_average(*scores: np.ndarray) -> np.ndarray:
    """Average percentile ranks from multiple confidence scores."""

    ranked = []
    for score in scores:
        series = pd.Series(score)
        ranked.append(series.rank(pct=True).fillna(0.0).to_numpy())
    return np.vstack(ranked).mean(axis=0)

