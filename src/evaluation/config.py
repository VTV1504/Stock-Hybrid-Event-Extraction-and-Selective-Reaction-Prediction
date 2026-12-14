"""Centralized revision evaluation configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class RevisionConfig:
    """Immutable chronological evaluation configuration."""

    protocol_version: str
    dataset_path: Path
    price_path: Path
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    calibration_start: pd.Timestamp
    calibration_fit_end: pd.Timestamp
    calibration_end: pd.Timestamp
    final_test_start: pd.Timestamp
    final_test_end: pd.Timestamp
    horizons: tuple[int, ...]
    max_horizon: int
    purge_window: int
    embargo_window: int
    random_seed: int
    neutral_zone: float
    classification_threshold: float | None
    classification_threshold_objective: str
    selection_method: str
    selection_threshold: float | None
    selection_min_coverage: float
    selection_min_samples: int
    calibration_method: str
    bootstrap_method: str
    bootstrap_iterations: int
    include_ticker_feature: bool
    feature_policy_version: str
    target_version: str
    prediction_timestamp_policy: str
    models: dict[str, Any]
    source_path: Path
    raw: dict[str, Any]


def load_revision_config(path: str | Path = "configs/revision_evaluation.json") -> RevisionConfig:
    """Load and validate the centralized revision protocol."""

    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    timestamps = {
        key: pd.Timestamp(raw[key])
        for key in [
            "train_start",
            "train_end",
            "calibration_start",
            "calibration_fit_end",
            "calibration_end",
            "final_test_start",
            "final_test_end",
        ]
    }
    if not (
        timestamps["train_start"] <= timestamps["train_end"]
        < timestamps["calibration_start"]
        <= timestamps["calibration_fit_end"]
        < timestamps["calibration_end"]
        < timestamps["final_test_start"]
        <= timestamps["final_test_end"]
    ):
        raise ValueError("Revision split dates are not strictly chronological.")
    if int(raw["purge_window"]) < int(raw["max_horizon"]):
        raise ValueError("purge_window must be at least max_horizon.")
    if not 0 < float(raw["selection_min_coverage"]) <= 1:
        raise ValueError("selection_min_coverage must be in (0, 1].")
    return RevisionConfig(
        protocol_version=str(raw["protocol_version"]),
        dataset_path=Path(raw["dataset_path"]),
        price_path=Path(raw["price_path"]),
        horizons=tuple(int(value) for value in raw["horizons"]),
        max_horizon=int(raw["max_horizon"]),
        purge_window=int(raw["purge_window"]),
        embargo_window=int(raw["embargo_window"]),
        random_seed=int(raw["random_seed"]),
        neutral_zone=float(raw["neutral_zone"]),
        classification_threshold=(
            None if raw["classification_threshold"] is None else float(raw["classification_threshold"])
        ),
        classification_threshold_objective=str(raw["classification_threshold_objective"]),
        selection_method=str(raw["selection_method"]),
        selection_threshold=None if raw["selection_threshold"] is None else float(raw["selection_threshold"]),
        selection_min_coverage=float(raw["selection_min_coverage"]),
        selection_min_samples=int(raw["selection_min_samples"]),
        calibration_method=str(raw["calibration_method"]),
        bootstrap_method=str(raw["bootstrap_method"]),
        bootstrap_iterations=int(raw["bootstrap_iterations"]),
        include_ticker_feature=bool(raw["include_ticker_feature"]),
        feature_policy_version=str(raw["feature_policy_version"]),
        target_version=str(raw["target_version"]),
        prediction_timestamp_policy=str(raw["prediction_timestamp_policy"]),
        models=dict(raw["models"]),
        source_path=source,
        raw=raw,
        **timestamps,
    )
