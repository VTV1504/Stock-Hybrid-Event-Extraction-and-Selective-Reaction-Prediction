"""Prediction and calibration abstractions with calibration-only fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def predict_probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities from a fitted model."""

    if not hasattr(model, "predict_proba"):
        raise TypeError("Model does not expose predict_proba().")
    probabilities = np.asarray(model.predict_proba(X), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("predict_proba() must return two class columns.")
    return np.clip(probabilities[:, 1], 0.0, 1.0)


def binary_predictions(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Convert probabilities to binary predictions using a frozen threshold."""

    if not 0 <= threshold <= 1:
        raise ValueError("classification threshold must be in [0, 1].")
    return (np.asarray(probabilities, dtype=float) >= threshold).astype(int)


@dataclass
class PlattProbabilityCalibrator:
    """One-dimensional sigmoid calibrator fit only on calibration data."""

    random_state: int = 42
    estimator: LogisticRegression | None = None
    fit_partition: str | None = None

    def fit(
        self,
        raw_probabilities: np.ndarray,
        y_true: pd.Series | np.ndarray,
        partition_name: str = "calibration_fit",
    ) -> "PlattProbabilityCalibrator":
        """Fit Platt scaling and record the authorized source partition."""

        if partition_name != "calibration_fit":
            raise ValueError("Probability calibration may only fit on calibration_fit.")
        y = np.asarray(y_true, dtype=int)
        if np.unique(y).size < 2:
            raise ValueError("Calibration requires both target classes.")
        logits = probability_logits(raw_probabilities).reshape(-1, 1)
        self.estimator = LogisticRegression(random_state=self.random_state, solver="lbfgs")
        self.estimator.fit(logits, y)
        self.fit_partition = partition_name
        return self

    def transform(self, raw_probabilities: np.ndarray) -> np.ndarray:
        """Calibrate raw probabilities after a successful authorized fit."""

        if self.estimator is None or self.fit_partition != "calibration_fit":
            raise RuntimeError("Calibrator is not fitted on the authorized calibration partition.")
        logits = probability_logits(raw_probabilities).reshape(-1, 1)
        return self.estimator.predict_proba(logits)[:, 1]


def probability_logits(probabilities: np.ndarray) -> np.ndarray:
    """Convert probabilities to numerically stable logits."""

    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def expected_calibration_error(y_true: pd.Series | np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    """Compute equal-width expected calibration error."""

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (p >= lower) & (p < upper if index < bins - 1 else p <= upper)
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def calibration_curve_table(
    y_true: pd.Series | np.ndarray,
    raw_probabilities: np.ndarray,
    calibrated_probabilities: np.ndarray,
    bins: int = 10,
) -> pd.DataFrame:
    """Return reliability-bin statistics for raw and calibrated probabilities."""

    rows: list[dict[str, Any]] = []
    y = np.asarray(y_true, dtype=int)
    for probability_type, values in [
        ("raw", np.asarray(raw_probabilities, dtype=float)),
        ("calibrated", np.asarray(calibrated_probabilities, dtype=float)),
    ]:
        edges = np.linspace(0.0, 1.0, bins + 1)
        for index in range(bins):
            lower, upper = edges[index], edges[index + 1]
            mask = (values >= lower) & (values < upper if index < bins - 1 else values <= upper)
            if mask.any():
                rows.append(
                    {
                        "probability_type": probability_type,
                        "bin": index,
                        "lower": lower,
                        "upper": upper,
                        "n": int(mask.sum()),
                        "mean_probability": float(values[mask].mean()),
                        "observed_rate": float(y[mask].mean()),
                    }
                )
    return pd.DataFrame(rows)
