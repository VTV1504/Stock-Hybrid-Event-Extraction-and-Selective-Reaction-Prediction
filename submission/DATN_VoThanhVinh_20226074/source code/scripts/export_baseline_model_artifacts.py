"""Export fitted baseline model artifacts for the DATN submission package.

This script does not crawl, extract events, or rebuild prices. It trains the
three baseline models on the final prepared datasets and saves fitted sklearn
pipelines for reproducibility.
"""

from __future__ import annotations

import logging
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.event_specific_features import add_event_specific_features  # noqa: E402
from src.models.tabular_training import (  # noqa: E402
    TIME_TEST_START,
    available_model_specs,
    make_preprocessor,
    select_feature_columns,
    subset_masks,
    validate_real_dataset,
)


LOGGER = logging.getLogger(__name__)
OUTPUT_DIR = Path("models/baseline")
MANIFEST_PATH = OUTPUT_DIR / "baseline_model_manifest.csv"
PRICE_DATA = Path("data/raw/price_data_real.csv")


@dataclass(frozen=True)
class HorizonConfig:
    """Dataset and target metadata for one baseline export horizon."""

    horizon: str
    dataset: Path
    target: str


HORIZONS = [
    HorizonConfig("T+1", Path("data/processed/ml_dataset_abnormal_full.csv"), "label_abnormal_1d"),
    HorizonConfig("T+3", Path("data/processed/ml_dataset_abnormal_full.csv"), "label_abnormal_3d"),
    HorizonConfig("T+7", Path("data/processed/ml_dataset_T7_exright_binary.csv"), "label_T7_binary"),
    HorizonConfig("T+10", Path("data/processed/ml_dataset_T10_exright_binary.csv"), "label_T10_binary"),
]

SUBSETS_TO_EXPORT = {
    "all_events_full",
    "cash_dividend",
    "rights_issue",
    "mixed_event_bearish_pretrend",
    "bearish_pretrend",
}
SPLITS_TO_EXPORT = {"time", "random"}
BASELINE_MODELS = {"Logistic Regression", "Random Forest", "LightGBM"}
MIN_TRAIN_ROWS = 30
MIN_TEST_ROWS = 10
MIN_CLASS_COUNT = 5
RANDOM_STATE = 42


def slug(value: str) -> str:
    """Convert a label into a stable filename component."""

    value = value.lower().replace("+", "plus")
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def fit_pipeline(estimator: Any, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
    """Fit a leakage-safe preprocessing and classifier pipeline."""

    from sklearn.pipeline import Pipeline

    X_train = X_train.replace({pd.NA: np.nan})
    model = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
    model.fit(X_train, y_train)
    return model


def normalize_binary_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Keep binary target rows and normalize target to integer 0/1."""

    if target not in df.columns:
        raise ValueError(f"Missing target column: {target}")
    result = df[df[target].isin([0, 1, "0", "1"])].copy()
    result[target] = result[target].astype(int)
    return result


def get_split(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    split_kind: str,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.Series | None, pd.Series | None, str]:
    """Return the requested split or a reason why it is unavailable."""

    from sklearn.model_selection import train_test_split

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
        X_train, X_test, y_train, y_test = train_test_split(
            df[features],
            df[target],
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=df[target],
        )
        return X_train, X_test, y_train, y_test, "stratified_random_80_20"

    raise ValueError(f"Unsupported split kind: {split_kind}")


def main() -> None:
    """Train and save baseline model artifacts."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []

    for horizon in HORIZONS:
        if not horizon.dataset.exists():
            LOGGER.warning("Dataset missing: %s", horizon.dataset)
            continue
        df = pd.read_csv(horizon.dataset)
        df = normalize_binary_target(df, horizon.target)
        df = add_event_specific_features(df)
        validate_real_dataset(df, PRICE_DATA if PRICE_DATA.exists() else None, horizon.target)

        masks = subset_masks(df)
        total_rows = len(df)
        for subset_name in SUBSETS_TO_EXPORT:
            if subset_name not in masks:
                continue
            subset_df = df.loc[masks[subset_name]].copy()
            if len(subset_df) < 50 or subset_df[horizon.target].nunique() < 2:
                manifest_rows.append(
                    {
                        "horizon": horizon.horizon,
                        "subset": subset_name,
                        "split_kind": "",
                        "model": "",
                        "status": "skipped",
                        "reason": "insufficient_samples_or_classes",
                        "samples": len(subset_df),
                        "artifact_path": "",
                    }
                )
                continue

            features = select_feature_columns(subset_df, horizon.target)
            for split_kind in SPLITS_TO_EXPORT:
                split = get_split(subset_df, features, horizon.target, split_kind)
                X_train, X_test, y_train, y_test, split_method = split
                if X_train is None or y_train is None:
                    manifest_rows.append(
                        {
                            "horizon": horizon.horizon,
                            "subset": subset_name,
                            "split_kind": split_kind,
                            "model": "",
                            "status": "skipped",
                            "reason": split_method,
                            "samples": len(subset_df),
                            "artifact_path": "",
                        }
                    )
                    continue

                for model_name, estimator in available_model_specs().items():
                    if model_name not in BASELINE_MODELS:
                        continue
                    if estimator is None:
                        manifest_rows.append(
                            {
                                "horizon": horizon.horizon,
                                "subset": subset_name,
                                "split_kind": split_kind,
                                "model": model_name,
                                "status": "skipped",
                                "reason": "model_unavailable",
                                "samples": len(subset_df),
                                "artifact_path": "",
                            }
                        )
                        continue

                    LOGGER.info(
                        "Training %s %s %s %s",
                        model_name,
                        horizon.horizon,
                        subset_name,
                        split_kind,
                    )
                    model = fit_pipeline(estimator, X_train, y_train)
                    filename = (
                        f"{slug(model_name)}_{slug(horizon.horizon)}_"
                        f"{slug(subset_name)}_{slug(split_kind)}.pkl"
                    )
                    artifact_path = OUTPUT_DIR / filename
                    with artifact_path.open("wb") as file:
                        pickle.dump(model, file)
                    manifest_rows.append(
                        {
                            "horizon": horizon.horizon,
                            "subset": subset_name,
                            "split_kind": split_kind,
                            "split_method": split_method,
                            "model": model_name,
                            "status": "trained",
                            "reason": "",
                            "samples": len(subset_df),
                            "coverage": len(subset_df) / total_rows if total_rows else 0,
                            "train_rows": len(X_train),
                            "test_rows": len(X_test),
                            "target": horizon.target,
                            "artifact_path": str(artifact_path),
                        }
                    )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(MANIFEST_PATH, index=False)
    trained = int((manifest.get("status") == "trained").sum()) if not manifest.empty else 0
    LOGGER.info("Saved %s trained baseline artifacts to %s", trained, OUTPUT_DIR)
    LOGGER.info("Manifest: %s", MANIFEST_PATH)


if __name__ == "__main__":
    main()
