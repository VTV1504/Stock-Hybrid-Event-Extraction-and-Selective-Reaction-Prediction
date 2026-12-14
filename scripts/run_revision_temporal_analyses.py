"""Rolling-origin evaluation and temporal distribution-shift analysis."""

from __future__ import annotations

import logging
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for location in [ROOT, SCRIPT_DIR]:
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from run_revision_experiments import prepare_horizon_dataset, sanitize_features, select_candidate_train_only  # noqa: E402
from src.evaluation.config import load_revision_config  # noqa: E402
from src.evaluation.features import select_revision_features  # noqa: E402
from src.evaluation.metrics import choose_classification_threshold, safe_binary_metrics  # noqa: E402
from src.evaluation.models import model_candidates, wrap_pipeline  # noqa: E402
from src.evaluation.prediction import (  # noqa: E402
    PlattProbabilityCalibrator,
    expected_calibration_error,
    predict_probabilities,
)
from src.evaluation.splitting import chronological_revision_split  # noqa: E402

LOGGER = logging.getLogger(__name__)
HORIZON = 3


def main() -> None:
    """Run expanding-window tests and quantify temporal drift."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    base = load_revision_config()
    full = pd.read_csv(base.dataset_path, low_memory=False).replace([np.inf, -np.inf], np.nan)
    prices = pd.read_csv(base.price_path, low_memory=False)
    features = select_revision_features(full, base.include_ticker_feature)
    full = sanitize_features(full, features)
    dataset, target = prepare_horizon_dataset(full, HORIZON, base.neutral_zone)

    fold_configs = [
        replace(
            base,
            train_end=pd.Timestamp("2022-12-31"),
            calibration_start=pd.Timestamp("2023-01-01"),
            calibration_fit_end=pd.Timestamp("2023-06-30"),
            calibration_end=pd.Timestamp("2023-12-31"),
            final_test_start=pd.Timestamp("2024-01-01"),
            final_test_end=pd.Timestamp("2024-12-31"),
        ),
        replace(base, final_test_end=pd.Timestamp("2025-12-31")),
        replace(
            base,
            train_end=pd.Timestamp("2024-12-31"),
            calibration_start=pd.Timestamp("2025-01-01"),
            calibration_fit_end=pd.Timestamp("2025-06-30"),
            calibration_end=pd.Timestamp("2025-12-31"),
            final_test_start=pd.Timestamp("2026-01-01"),
            final_test_end=pd.Timestamp("2026-05-20"),
        ),
    ]
    rows = []
    for fold in fold_configs:
        split = chronological_revision_split(dataset, prices, fold)
        test_year = fold.final_test_start.year
        row = {
            "test_year": test_year,
            "train_n": len(split.train),
            "calibration_fit_n": len(split.calibration_fit),
            "calibration_policy_n": len(split.calibration_policy),
            "test_n": len(split.final_test),
            "test_positive_prevalence": split.final_test[target].mean() if not split.final_test.empty else np.nan,
            "status": "ok",
        }
        partitions = [split.train, split.calibration_fit, split.calibration_policy, split.final_test]
        if any(frame.empty or frame[target].nunique() < 2 for frame in partitions):
            row["status"] = "insufficient_classes_or_samples"
            rows.append(row)
            continue
        candidates = model_candidates("xgboost", fold.models["xgboost"], fold.random_seed)
        selected, _ = select_candidate_train_only("xgboost", candidates, split.train, features, target)
        model = wrap_pipeline(deepcopy(selected), split.train[features])
        model.fit(split.train[features], split.train[target])
        raw_cal_fit = predict_probabilities(model, split.calibration_fit[features])
        calibrator = PlattProbabilityCalibrator(fold.random_seed).fit(
            raw_cal_fit, split.calibration_fit[target], "calibration_fit"
        )
        calibration_probability = calibrator.transform(predict_probabilities(model, split.calibration_policy[features]))
        classification_threshold, _ = choose_classification_threshold(
            split.calibration_policy[target], calibration_probability, fold.classification_threshold_objective
        )
        raw_test = predict_probabilities(model, split.final_test[features])
        calibrated_test = calibrator.transform(raw_test)
        metrics = safe_binary_metrics(split.final_test[target], calibrated_test, classification_threshold)
        row.update(
            {
                "selected_candidate": selected.candidate_id,
                "classification_threshold": classification_threshold,
                "raw_ece": expected_calibration_error(split.final_test[target], raw_test),
                "calibrated_ece": expected_calibration_error(split.final_test[target], calibrated_test),
                **metrics,
            }
        )
        rows.append(row)
        LOGGER.info("rolling-origin test=%s status=%s n=%s", test_year, row["status"], row["test_n"])
    rolling = pd.DataFrame(rows)
    temporal_dir = Path("reports/results/temporal")
    temporal_dir.mkdir(parents=True, exist_ok=True)
    rolling.to_csv(temporal_dir / "rolling_origin_tplus3.csv", index=False)

    controlling_split = chronological_revision_split(dataset, prices, base)
    drift = temporal_drift(controlling_split, features, target)
    drift.to_csv(temporal_dir / "temporal_distribution_shift.csv", index=False)
    write_report(rolling, drift)


def temporal_drift(split, features: list[str], target: str) -> pd.DataFrame:
    """Compute simple train-to-later standardized mean and category drift."""

    train = split.train
    comparisons = {"calibration_2024": split.calibration_policy, "final_test_2025_plus": split.final_test}
    rows = []
    numeric = [column for column in features if pd.api.types.is_numeric_dtype(train[column])]
    categorical = [column for column in features if column not in numeric]
    for name, later in comparisons.items():
        for column in numeric:
            train_values = pd.to_numeric(train[column], errors="coerce")
            later_values = pd.to_numeric(later[column], errors="coerce")
            pooled = np.sqrt((train_values.var() + later_values.var()) / 2)
            smd = (later_values.mean() - train_values.mean()) / pooled if pooled and not pd.isna(pooled) else np.nan
            rows.append({"comparison": name, "feature": column, "type": "numeric", "drift_metric": "smd", "value": smd})
        for column in categorical:
            train_dist = train[column].fillna("<NA>").astype(str).value_counts(normalize=True)
            later_dist = later[column].fillna("<NA>").astype(str).value_counts(normalize=True)
            categories = train_dist.index.union(later_dist.index)
            tvd = 0.5 * sum(abs(train_dist.get(value, 0.0) - later_dist.get(value, 0.0)) for value in categories)
            rows.append(
                {"comparison": name, "feature": column, "type": "categorical", "drift_metric": "total_variation", "value": tvd}
            )
        rows.append(
            {
                "comparison": name,
                "feature": target,
                "type": "label",
                "drift_metric": "positive_prevalence_change",
                "value": float(later[target].mean() - train[target].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_report(rolling: pd.DataFrame, drift: pd.DataFrame) -> None:
    """Write concise rolling-origin and temporal-shift findings."""

    strongest = drift.assign(abs_value=pd.to_numeric(drift["value"], errors="coerce").abs()).sort_values(
        "abs_value", ascending=False
    ).head(20)
    lines = [
        "# Rolling-Origin and Temporal Shift Revision",
        "",
        "## Rolling-Origin XGBoost T+3",
        "",
        dataframe_markdown(rolling),
        "",
        "Each fold uses earlier years for model fitting, the immediately preceding year for sigmoid calibration and threshold policy, and the named year only for evaluation. No random-split fallback is used.",
        "",
        "## Largest Observed Distribution Shifts",
        "",
        dataframe_markdown(strongest.drop(columns=["abs_value"])),
        "",
        "Numeric drift is reported as standardized mean difference; categorical drift is total-variation distance. These diagnostics are descriptive and do not trigger post-test feature or subgroup changes.",
    ]
    Path("reports/rolling_origin_temporal_shift_revision.md").write_text("\n".join(lines), encoding="utf-8")


def dataframe_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows_"
    shown = df.copy().fillna("").astype(str)
    columns = shown.columns.tolist()
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(row[column].replace("\n", " ") for column in columns) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
