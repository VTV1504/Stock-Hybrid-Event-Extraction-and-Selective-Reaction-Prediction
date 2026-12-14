"""Analyze probability uncertainty, calibration, and selective prediction."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_research_xgboost import select_feature_columns, split_data, train_model  # noqa: E402
from src.models.selective_prediction import SelectiveInputs, coverage_evaluation, prediction_margin  # noqa: E402

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze XGBoost uncertainty and selective prediction.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_full.csv"))
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.26)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def expected_calibration_error(y_true: pd.Series, probabilities: np.ndarray, bins: int = 10) -> float:
    bin_edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for left, right in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (probabilities >= left) & (probabilities < right if right < 1 else probabilities <= right)
        if not mask.any():
            continue
        bin_acc = y_true.iloc[mask].mean()
        bin_conf = probabilities[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def reliability_rows(y_true: pd.Series, probabilities: np.ndarray, model_name: str) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y_true, probabilities, n_bins=10, strategy="uniform")
    return pd.DataFrame({"model": model_name, "mean_predicted_probability": mean_pred, "fraction_positive": frac_pos})


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows_"
    frame = df.copy().astype(str)
    headers = frame.columns.tolist()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[col] for col in headers) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Path("reports").mkdir(exist_ok=True)
    df = pd.read_csv(args.dataset)
    features = select_feature_columns(df)
    target = f"label_abnormal_{args.horizon}d"
    model_df = df[df[target].isin([0, 1, "0", "1"])].copy()
    model_df[target] = model_df[target].astype(int)
    X_train, X_test, y_train, y_test, split_method = split_data(model_df, features, target, args.random_state)
    model, _ = train_model(X_train, y_train, args.random_state)
    probabilities = model.predict_proba(X_test)[:, 1]
    calibrated_probabilities = None
    try:
        calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train)
        calibrated_probabilities = calibrated.predict_proba(X_test)[:, 1]
    except Exception as exc:
        LOGGER.warning("Calibration skipped: %s", exc)

    rows = []
    reliability = [reliability_rows(y_test, probabilities, "uncalibrated")]
    for name, probs in [("uncalibrated", probabilities), ("calibrated", calibrated_probabilities)]:
        if probs is None:
            continue
        preds = (probs >= args.threshold).astype(int)
        rows.append(
            {
                "model": name,
                "split_method": split_method,
                "accuracy": accuracy_score(y_test, preds),
                "f1": f1_score(y_test, preds, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probs),
                "brier_score": brier_score_loss(y_test, probs),
                "ece": expected_calibration_error(y_test.reset_index(drop=True), probs),
                "mean_margin_correct": prediction_margin(probs)[preds == y_test.to_numpy()].mean(),
                "mean_margin_wrong": prediction_margin(probs)[preds != y_test.to_numpy()].mean(),
            }
        )
        if name == "calibrated":
            reliability.append(reliability_rows(y_test, probs, name))
    pd.DataFrame(rows).to_csv("reports/uncertainty_metrics.csv", index=False)
    pd.concat(reliability, ignore_index=True).to_csv("reports/reliability_curve_points.csv", index=False)

    selective = coverage_evaluation(
        SelectiveInputs(
            y_true=y_test.reset_index(drop=True),
            probabilities=probabilities,
            calibrated_probabilities=calibrated_probabilities,
            threshold=args.threshold,
            event_signal_score=X_test.get("event_signal_score"),
        )
    )
    selective.to_csv("reports/selective_prediction_results.csv", index=False)

    metrics = pd.DataFrame(rows)
    best_selective = selective.sort_values(["accuracy", "coverage"], ascending=[False, True]).head(8)
    lines = [
        "# Uncertainty Analysis",
        "",
        f"- horizon: {args.horizon}d",
        f"- threshold: {args.threshold}",
        f"- split_method: {split_method}",
        "",
        "## Calibration Metrics",
        "",
        markdown_table(metrics),
        "",
        "## Best Selective Prediction Rows",
        "",
        markdown_table(best_selective),
        "",
        "## Interpretation",
        "",
        "- If calibrated accuracy is lower but Brier/ECE improves, calibration is making probabilities more honest rather than more aggressive.",
        "- Selective prediction should be evaluated by coverage and not only by top-line accuracy.",
    ]
    Path("reports/uncertainty_analysis.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
