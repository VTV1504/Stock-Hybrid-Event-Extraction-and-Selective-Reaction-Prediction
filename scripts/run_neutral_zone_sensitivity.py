"""Run the pre-specified neutral-zone robustness grid under the clean protocol."""

from __future__ import annotations

import logging
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for location in [ROOT, SCRIPT_DIR]:
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from run_revision_experiments import (  # noqa: E402
    prepare_horizon_dataset,
    sanitize_features,
    select_candidate_train_only,
)
from src.evaluation.config import load_revision_config  # noqa: E402
from src.evaluation.features import select_revision_features  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    choose_classification_threshold,
    choose_selection_threshold,
    evaluate_selective_predictions,
    risk_coverage_curve,
    safe_binary_metrics,
)
from src.evaluation.models import model_candidates, wrap_pipeline  # noqa: E402
from src.evaluation.prediction import PlattProbabilityCalibrator, predict_probabilities  # noqa: E402
from src.evaluation.splitting import chronological_revision_split  # noqa: E402

LOGGER = logging.getLogger(__name__)
NEUTRAL_ZONES = (0.0, 0.005, 0.01, 0.015, 0.02)
HORIZON = 3


def main() -> None:
    """Run and report the fixed sensitivity grid without selecting on final test."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_revision_config()
    full = pd.read_csv(config.dataset_path, low_memory=False).replace([np.inf, -np.inf], np.nan)
    prices = pd.read_csv(config.price_path, low_memory=False)
    features = select_revision_features(full, config.include_ticker_feature)
    full = sanitize_features(full, features)
    rows = []
    curves = []
    for neutral_zone in NEUTRAL_ZONES:
        dataset, target = prepare_horizon_dataset(full, HORIZON, neutral_zone)
        split = chronological_revision_split(dataset, prices, config)
        all_returns = pd.to_numeric(full[f"abnormal_return_{HORIZON}d"], errors="coerce")
        neutral_n = int(all_returns.between(-neutral_zone, neutral_zone, inclusive="both").sum())
        row = {
            "neutral_zone": neutral_zone,
            "total_binary_n": len(dataset),
            "excluded_neutral_n": neutral_n,
            "positive_n": int(dataset[target].eq(1).sum()),
            "negative_n": int(dataset[target].eq(0).sum()),
            "positive_prevalence": float(dataset[target].mean()),
            "train_n": len(split.train),
            "calibration_fit_n": len(split.calibration_fit),
            "calibration_policy_n": len(split.calibration_policy),
            "final_test_n": len(split.final_test),
            "status": "ok",
        }
        partitions = [split.train, split.calibration_fit, split.calibration_policy, split.final_test]
        if any(frame.empty or frame[target].nunique() < 2 for frame in partitions):
            row["status"] = "insufficient_classes_in_authorized_partition"
            rows.append(row)
            continue
        candidates = model_candidates("xgboost", config.models["xgboost"], config.random_seed)
        selected, _ = select_candidate_train_only("xgboost", candidates, split.train, features, target)
        model = wrap_pipeline(deepcopy(selected), split.train[features])
        model.fit(split.train[features], split.train[target])
        calibrator = PlattProbabilityCalibrator(config.random_seed).fit(
            predict_probabilities(model, split.calibration_fit[features]),
            split.calibration_fit[target],
            partition_name="calibration_fit",
        )
        calibration_probability = calibrator.transform(predict_probabilities(model, split.calibration_policy[features]))
        classification_threshold, _ = choose_classification_threshold(
            split.calibration_policy[target], calibration_probability, config.classification_threshold_objective
        )
        selection_threshold, _ = choose_selection_threshold(
            split.calibration_policy[target],
            calibration_probability,
            classification_threshold,
            config.selection_min_coverage,
            config.selection_min_samples,
        )
        final_probability = calibrator.transform(predict_probabilities(model, split.final_test[features]))
        metrics = safe_binary_metrics(split.final_test[target], final_probability, classification_threshold)
        selective = evaluate_selective_predictions(
            split.final_test[target], final_probability, classification_threshold, selection_threshold
        )
        curve, aurc = risk_coverage_curve(split.final_test[target], final_probability, classification_threshold)
        curve["neutral_zone"] = neutral_zone
        curves.append(curve)
        row.update(
            {
                "selected_candidate": selected.candidate_id,
                "classification_threshold": classification_threshold,
                "selection_threshold": selection_threshold,
                **metrics,
                **{f"selective_{key}": value for key, value in selective.items()},
                "aurc": aurc,
            }
        )
        rows.append(row)
        LOGGER.info("neutral=%s status=%s final_n=%s", neutral_zone, row["status"], row["final_test_n"])

    result = pd.DataFrame(rows)
    output = Path("reports/results/sensitivity")
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "neutral_zone_sensitivity.csv", index=False)
    if curves:
        pd.concat(curves, ignore_index=True).to_csv(output / "neutral_zone_risk_coverage.csv", index=False)
    lines = [
        "# Neutral-Zone Sensitivity Revision",
        "",
        "The grid was fixed before execution: 0%, +/-0.5%, +/-1.0%, +/-1.5%, and +/-2.0%. XGBoost hyperparameters are selected by train-only chronological CV; calibration and thresholds use 2024 only. Final-test results are robustness outputs and are not used to choose the neutral zone.",
        "",
        dataframe_markdown(result),
        "",
        "The controlling neutral zone remains the configured +/-1.0%. Any apparent final-test improvement at another setting is descriptive and cannot trigger a protocol change.",
    ]
    Path("reports/neutral_zone_sensitivity_revision.md").write_text("\n".join(lines), encoding="utf-8")


def dataframe_markdown(df: pd.DataFrame) -> str:
    """Render a compact Markdown table."""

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
