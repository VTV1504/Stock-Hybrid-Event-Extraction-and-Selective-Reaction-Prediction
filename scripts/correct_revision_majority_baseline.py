"""Correct majority-baseline semantics without changing learned-model results."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for location in [ROOT, SCRIPT_DIR]:
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from run_revision_experiments import prepare_horizon_dataset  # noqa: E402
from src.evaluation.config import load_revision_config  # noqa: E402
from src.evaluation.metrics import risk_coverage_curve, safe_binary_metrics  # noqa: E402
from src.evaluation.splitting import chronological_revision_split  # noqa: E402
from src.evaluation.uncertainty import summarize_bootstrap, ticker_clustered_bootstrap  # noqa: E402


def main() -> None:
    """Evaluate the fixed training-majority rule on authorized final partitions."""

    config = load_revision_config()
    full = pd.read_csv(config.dataset_path, low_memory=False)
    prices = pd.read_csv(config.price_path, low_memory=False)
    rows = []
    ci_rows = []
    for horizon in config.horizons:
        dataset, target = prepare_horizon_dataset(full, horizon, config.neutral_zone)
        split = chronological_revision_split(dataset, prices, config)
        if split.train.empty or split.final_test.empty:
            continue
        train_probability = float(split.train[target].mean())
        final_probability = np.full(len(split.final_test), train_probability)
        metrics = safe_binary_metrics(split.final_test[target], final_probability, 0.5)
        _, aurc = risk_coverage_curve(split.final_test[target], final_probability, 0.5)
        rows.append(
            {
                "model": "majority_class",
                "horizon": horizon,
                "definition": "fixed training-majority class; no calibration; no threshold tuning; no abstention",
                "train_n": len(split.train),
                "final_test_n": len(split.final_test),
                "train_positive_prevalence": train_probability,
                "predicted_class": int(train_probability >= 0.5),
                "classification_threshold": 0.5,
                "selection_threshold": 0.5,
                "coverage": 1.0,
                "selective_risk": 1.0 - metrics["accuracy"],
                "aurc": aurc,
                **metrics,
            }
        )
        predictions = split.final_test[["ticker", target]].copy().rename(columns={target: "target"})
        predictions["probability"] = final_probability
        bootstrap = ticker_clustered_bootstrap(
            predictions,
            "probability",
            "target",
            "ticker",
            0.5,
            config.bootstrap_iterations,
            config.random_seed,
        )
        ci = summarize_bootstrap(bootstrap, ["accuracy", "balanced_accuracy", "f1", "pr_auc"])
        ci.insert(0, "model", "majority_class")
        ci.insert(1, "horizon", horizon)
        ci_rows.append(ci)
    output = Path("reports/results/baseline")
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output / "revision-v1-clean-20260826-r2_majority_correction.csv", index=False)
    pd.concat(ci_rows, ignore_index=True).to_csv(
        output / "revision-v1-clean-20260826-r2_majority_correction_ci.csv", index=False
    )
    note = [
        "# Majority Baseline Correction",
        "",
        "The original revision run incorrectly passed the majority baseline through probability calibration and calibration-threshold optimization. Those majority rows are invalid. Learned-model rows are unaffected.",
        "",
        "The corrected baseline predicts the majority class observed in 2020-2023 training data, uses threshold 0.5, never abstains, and has no tunable hyperparameters. This correction is methodological and was not chosen to improve final-test performance.",
        "",
        dataframe_markdown(result),
    ]
    Path("reports/majority_baseline_correction.md").write_text("\n".join(note), encoding="utf-8")


def dataframe_markdown(df: pd.DataFrame) -> str:
    shown = df.copy().fillna("").astype(str)
    columns = shown.columns.tolist()
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(row[column].replace("\n", " ") for column in columns) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
