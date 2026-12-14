"""Run leakage-controlled revision experiments without touching legacy outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.config import RevisionConfig, load_revision_config
from src.evaluation.features import assert_no_future_features, select_revision_features
from src.evaluation.metrics import (
    choose_classification_threshold,
    choose_selection_threshold,
    confidence_score,
    evaluate_selective_predictions,
    risk_coverage_curve,
    safe_binary_metrics,
)
from src.evaluation.models import ModelCandidate, model_candidates, wrap_pipeline
from src.evaluation.prediction import (
    PlattProbabilityCalibrator,
    calibration_curve_table,
    expected_calibration_error,
    predict_probabilities,
)
from src.evaluation.splitting import RevisionSplit, chronological_revision_split
from src.evaluation.timestamp import get_prediction_timestamp
from src.evaluation.uncertainty import summarize_bootstrap, ticker_clustered_bootstrap

LOGGER = logging.getLogger(__name__)
MODEL_NAMES = ("majority_class", "event_prior", "logistic_regression", "random_forest", "xgboost")


def parse_args() -> argparse.Namespace:
    """Parse revision runner arguments."""

    parser = argparse.ArgumentParser(description="Run clean chronological revision experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/revision_evaluation.json"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument(
        "--write-global-reports",
        action="store_true",
        help="Also replace the global revision summaries; experiment-local artifacts are always written.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return a stable input digest."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_experiment_id(config: RevisionConfig) -> str:
    """Build a deterministic ID from protocol and input hashes."""

    payload = json.dumps(config.raw, sort_keys=True).encode("utf-8")
    payload += file_sha256(config.dataset_path).encode("ascii")
    return f"{config.protocol_version}-{hashlib.sha256(payload).hexdigest()[:10]}"


def label_from_abnormal_return(series: pd.Series, neutral_zone: float) -> pd.Series:
    """Create binary/neutral targets from the fixed abnormal-return definition."""

    values = pd.to_numeric(series, errors="coerce")
    target = pd.Series(pd.NA, index=series.index, dtype="object")
    target.loc[values > neutral_zone] = 1
    target.loc[values < -neutral_zone] = 0
    target.loc[values.between(-neutral_zone, neutral_zone, inclusive="both")] = "neutral"
    return target


def prepare_horizon_dataset(full: pd.DataFrame, horizon: int, neutral_zone: float) -> tuple[pd.DataFrame, str]:
    """Filter a horizon-specific binary dataset from the non-imputed full artifact."""

    return_column = f"abnormal_return_{horizon}d"
    if return_column not in full.columns:
        raise KeyError(f"Missing target return column: {return_column}")
    target = f"revision_target_{horizon}d"
    output = full.copy()
    output[target] = label_from_abnormal_return(output[return_column], neutral_zone)
    output = output[output[target].isin([0, 1])].copy()
    output[target] = output[target].astype(int)
    return output, target


def sanitize_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Replace infinities while preserving missing values for train-fitted imputation."""

    output = frame.copy()
    numeric = [column for column in features if column in output.columns and pd.api.types.is_numeric_dtype(output[column])]
    output[numeric] = output[numeric].replace([np.inf, -np.inf], np.nan)
    return output


def train_only_folds(frame: pd.DataFrame) -> list[tuple[pd.Index, pd.Index, str]]:
    """Return expanding chronological folds entirely within the train period."""

    years = pd.to_datetime(frame["event_date_revision"], errors="coerce").dt.year
    folds: list[tuple[pd.Index, pd.Index, str]] = []
    for validation_year in [2022, 2023]:
        train_idx = frame.index[years < validation_year]
        validation_idx = frame.index[years.eq(validation_year)]
        if len(train_idx) >= 80 and len(validation_idx) >= 20:
            folds.append((train_idx, validation_idx, f"train_before_{validation_year}_validate_{validation_year}"))
    return folds


def select_candidate_train_only(
    name: str,
    candidates: list[ModelCandidate],
    train: pd.DataFrame,
    features: list[str],
    target: str,
) -> tuple[ModelCandidate, pd.DataFrame]:
    """Select hyperparameters using only expanding folds inside 2020-2023."""

    folds = train_only_folds(train)
    if len(candidates) == 1 or not folds:
        return candidates[0], pd.DataFrame(
            [{"model": name, "candidate_id": candidates[0].candidate_id, "fold": "fixed_or_no_fold", "score": np.nan}]
        )
    rows = []
    for candidate in candidates:
        for train_idx, validation_idx, fold_name in folds:
            fold_train = train.loc[train_idx]
            fold_validation = train.loc[validation_idx]
            if fold_train[target].nunique() < 2 or fold_validation[target].nunique() < 2:
                continue
            model = wrap_pipeline(deepcopy(candidate), fold_train[features])
            model.fit(fold_train[features], fold_train[target])
            probability = predict_probabilities(model, fold_validation[features])
            prediction = (probability >= 0.5).astype(int)
            score = balanced_accuracy_score(fold_validation[target], prediction)
            rows.append(
                {
                    "model": name,
                    "candidate_id": candidate.candidate_id,
                    "fold": fold_name,
                    "score": float(score),
                }
            )
    scores = pd.DataFrame(rows)
    if scores.empty:
        return candidates[0], scores
    mean_scores = scores.groupby("candidate_id")["score"].mean().sort_values(ascending=False)
    selected_id = str(mean_scores.index[0])
    return next(candidate for candidate in candidates if candidate.candidate_id == selected_id), scores


def train_one_model(
    name: str,
    split: RevisionSplit,
    features: list[str],
    target: str,
    horizon: int,
    config: RevisionConfig,
    output_dir: Path,
) -> dict[str, Any] | None:
    """Train, calibrate, freeze policy, and evaluate one model/horizon."""

    partitions = [split.train, split.calibration_fit, split.calibration_policy, split.final_test]
    if any(frame.empty or frame[target].nunique() < 2 for frame in partitions):
        LOGGER.warning("Skipping %s T+%s: an authorized partition lacks both classes", name, horizon)
        return None
    candidates = model_candidates(name, config.models.get(name, {}), config.random_seed)
    selected_candidate, cv_scores = select_candidate_train_only(name, candidates, split.train, features, target)
    model = wrap_pipeline(deepcopy(selected_candidate), split.train[features])
    model.fit(split.train[features], split.train[target])

    raw_cal_fit = predict_probabilities(model, split.calibration_fit[features])
    raw_cal_policy = predict_probabilities(model, split.calibration_policy[features])
    if name == "majority_class":
        # A majority-class baseline must remain the training majority rule; it
        # is not a tunable probability model or a selective predictor.
        calibrator = None
        calibrated_cal_policy = raw_cal_policy
        classification_threshold = 0.5
        selection_threshold = 0.5
        classification_scan = pd.DataFrame(
            [{"threshold": 0.5, "source": "fixed_majority_baseline"}]
        )
        selection_scan = pd.DataFrame(
            [{"selection_threshold": 0.5, "source": "no_abstention_majority_baseline"}]
        )
    else:
        calibrator = PlattProbabilityCalibrator(config.random_seed).fit(
            raw_cal_fit, split.calibration_fit[target], partition_name="calibration_fit"
        )
        calibrated_cal_policy = calibrator.transform(raw_cal_policy)
        classification_threshold, classification_scan = choose_classification_threshold(
            split.calibration_policy[target],
            calibrated_cal_policy,
            objective=config.classification_threshold_objective,
            partition_name="calibration_policy",
        )
        if config.classification_threshold is not None:
            classification_threshold = config.classification_threshold
        selection_threshold, selection_scan = choose_selection_threshold(
            split.calibration_policy[target],
            calibrated_cal_policy,
            classification_threshold,
            minimum_coverage=config.selection_min_coverage,
            minimum_samples=config.selection_min_samples,
            partition_name="calibration_policy",
        )
        if config.selection_threshold is not None:
            selection_threshold = config.selection_threshold

    raw_final = predict_probabilities(model, split.final_test[features])
    calibrated_final = raw_final if calibrator is None else calibrator.transform(raw_final)
    raw_metrics = safe_binary_metrics(split.final_test[target], raw_final, classification_threshold)
    final_metrics = safe_binary_metrics(split.final_test[target], calibrated_final, classification_threshold)
    selective = evaluate_selective_predictions(
        split.final_test[target], calibrated_final, classification_threshold, selection_threshold
    )
    risk_curve, aurc = risk_coverage_curve(split.final_test[target], calibrated_final, classification_threshold)

    key = f"{name}_tplus{horizon}"
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / f"{key}.pkl").open("wb") as handle:
        pickle.dump({"model": model, "calibrator": calibrator}, handle)
    cv_scores.to_csv(output_dir / f"{key}_train_cv.csv", index=False)
    classification_scan.to_csv(output_dir / f"{key}_classification_threshold_calibration.csv", index=False)
    selection_scan.to_csv(output_dir / f"{key}_selection_threshold_calibration.csv", index=False)

    prediction_frame = split.final_test[
        [column for column in ["event_id", "ticker", "event_type", "adjusted_event_date", target] if column in split.final_test]
    ].copy()
    prediction_frame["raw_probability"] = raw_final
    prediction_frame["calibrated_probability"] = calibrated_final
    prediction_frame["confidence"] = confidence_score(calibrated_final)
    prediction_frame["selected"] = prediction_frame["confidence"] >= selection_threshold
    prediction_frame.to_csv(output_dir / f"{key}_final_predictions.csv", index=False)

    risk_curve.insert(0, "model", name)
    risk_curve.insert(1, "horizon", horizon)
    risk_curve["aurc"] = aurc
    risk_curve.to_csv(output_dir / f"{key}_risk_coverage.csv", index=False)
    plot_risk_coverage(risk_curve, output_dir / f"{key}_risk_coverage.png", name, horizon)

    calibration_table = calibration_curve_table(split.final_test[target], raw_final, calibrated_final)
    calibration_table.insert(0, "model", name)
    calibration_table.insert(1, "horizon", horizon)
    calibration_table.to_csv(output_dir / f"{key}_calibration_curve.csv", index=False)

    bootstrap_source = prediction_frame.rename(columns={target: "target"})
    bootstrap = ticker_clustered_bootstrap(
        bootstrap_source,
        "calibrated_probability",
        "target",
        "ticker",
        classification_threshold,
        config.bootstrap_iterations,
        config.random_seed,
    )
    ci_all = summarize_bootstrap(bootstrap, ["accuracy", "balanced_accuracy", "f1", "pr_auc"])
    selected_mask = bootstrap_source["selected"].astype(bool)
    selective_bootstrap = ticker_clustered_bootstrap(
        bootstrap_source,
        "calibrated_probability",
        "target",
        "ticker",
        classification_threshold,
        config.bootstrap_iterations,
        config.random_seed,
        selected_mask=selected_mask,
    )
    ci_selected = summarize_bootstrap(selective_bootstrap, ["selective_accuracy", "risk"])
    ci_all["scope"] = "all_final_test"
    ci_selected["scope"] = "selected_final_test"
    confidence_intervals = pd.concat([ci_all, ci_selected], ignore_index=True)
    confidence_intervals.insert(0, "model", name)
    confidence_intervals.insert(1, "horizon", horizon)
    confidence_intervals.to_csv(output_dir / f"{key}_confidence_intervals.csv", index=False)

    return {
        "model": name,
        "horizon": horizon,
        "target": target,
        "selected_candidate": selected_candidate.candidate_id,
        "hyperparameters": json.dumps(selected_candidate.parameters, sort_keys=True),
        "train_n": len(split.train),
        "calibration_fit_n": len(split.calibration_fit),
        "calibration_policy_n": len(split.calibration_policy),
        "final_test_n": len(split.final_test),
        "classification_threshold": classification_threshold,
        "selection_threshold": selection_threshold,
        "raw_accuracy": raw_metrics["accuracy"],
        "raw_brier": raw_metrics["brier_score"],
        "raw_ece": expected_calibration_error(split.final_test[target], raw_final),
        **{f"final_{key}": value for key, value in final_metrics.items()},
        "calibrated_ece": expected_calibration_error(split.final_test[target], calibrated_final),
        **{f"selective_{key}": value for key, value in selective.items()},
        "aurc": aurc,
    }


def plot_risk_coverage(table: pd.DataFrame, path: Path, model: str, horizon: int) -> None:
    """Persist a reproducible risk-coverage figure."""

    plt.figure(figsize=(6.4, 4.2))
    plt.plot(table["coverage"], table["risk"], marker="o")
    plt.xlabel("Coverage")
    plt.ylabel("Selective risk")
    plt.title(f"Risk-Coverage: {model}, T+{horizon}")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def report_split(split: RevisionSplit, config: RevisionConfig, path: Path) -> None:
    """Write purge/embargo evidence."""

    rows = []
    for partition, values in split.audit["partitions"].items():
        rows.append({"partition": partition, **values})
    table = pd.DataFrame(rows)
    lines = [
        "# Purged and Embargoed Split Report",
        "",
        f"- Maximum label horizon: T+{config.max_horizon} trading sessions",
        f"- Purge duration: {config.purge_window} trading sessions",
        f"- Embargo duration: {config.embargo_window} trading sessions",
        f"- Train: {config.train_start.date()} to {config.train_end.date()}",
        f"- Calibration: {config.calibration_start.date()} to {config.calibration_end.date()}",
        f"- Final test: {config.final_test_start.date()} to {config.final_test_end.date()}",
        "",
        dataframe_markdown(table),
        "",
        "All retained train/calibration outcome windows end within their own partition. Final-test rows were never used for model, hyperparameter, probability-calibration, classification-threshold, or selection-threshold decisions.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def report_timestamp(dataset: pd.DataFrame, config: RevisionConfig, path: Path) -> None:
    """Write prediction timestamp audit."""

    published = pd.to_datetime(dataset.get("source_published_date"), errors="coerce")
    event_dates = pd.to_datetime(dataset.get("adjusted_event_date"), errors="coerce")
    before_or_on = int((published.dt.normalize() <= event_dates.dt.normalize()).fillna(False).sum())
    sample_timestamp = get_prediction_timestamp(event_dates.dropna().iloc[0], config.prediction_timestamp_policy)
    lines = [
        "# Prediction Timestamp Audit",
        "",
        "## Controlling Policy",
        "",
        "The revision prediction timestamp is after the close of adjusted event session T (conservatively represented as 15:00 Asia/Ho_Chi_Minh). This is required because close_a and volume_a are model features.",
        "",
        f"- Example timestamp: `{sample_timestamp}`",
        f"- Rows with publication date on/before event session: {before_or_on}/{len(dataset)}",
        f"- Rows missing publication date: {int(published.isna().sum())}",
        "",
        "## Limitations",
        "",
        "CafeF records do not provide a consistently reliable intraday publication timestamp. Therefore the repository cannot distinguish pre-close from post-close article availability for each record. The revision model must not be described as a pre-close trading signal, and no same-day feature is treated as available before session close.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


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


def write_manifest(
    output_dir: Path,
    config: RevisionConfig,
    features: list[str],
    split_audits: dict[str, Any],
    metrics: pd.DataFrame,
) -> None:
    """Write the complete experiment provenance manifest."""

    manifest = {
        "experiment_id": output_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": config.protocol_version,
        "config_path": config.source_path.as_posix(),
        "config_sha256": file_sha256(config.source_path),
        "input_dataset": config.dataset_path.as_posix(),
        "input_dataset_sha256": file_sha256(config.dataset_path),
        "price_dataset": config.price_path.as_posix(),
        "price_dataset_sha256": file_sha256(config.price_path),
        "feature_policy_version": config.feature_policy_version,
        "feature_columns": features,
        "target_version": config.target_version,
        "split_dates": {
            "train": [str(config.train_start.date()), str(config.train_end.date())],
            "calibration": [str(config.calibration_start.date()), str(config.calibration_end.date())],
            "final_test": [str(config.final_test_start.date()), str(config.final_test_end.date())],
        },
        "purge_window": config.purge_window,
        "embargo_window": config.embargo_window,
        "random_seed": config.random_seed,
        "neutral_zone": config.neutral_zone,
        "calibration_method": config.calibration_method,
        "classification_threshold_source": "calibration_policy",
        "selection_method": config.selection_method,
        "selection_threshold_source": "calibration_policy",
        "split_audits_by_horizon": split_audits,
        "models": metrics.to_dict("records"),
        "final_test_usage": "evaluation_only",
        "protocol_amendment": config.raw.get("protocol_amendment"),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def write_calibration_report(metrics: pd.DataFrame, path: Path) -> None:
    """Summarize independent per-model calibration."""

    columns = [
        "model",
        "horizon",
        "calibration_fit_n",
        "calibration_policy_n",
        "raw_brier",
        "final_brier_score",
        "raw_ece",
        "calibrated_ece",
    ]
    lines = [
        "# Calibration Revision",
        "",
        "Each base model is fitted on 2020-2023 only. A separate sigmoid calibrator is fitted on the first 2024 calibration segment. Classification and abstention thresholds are selected on the later 2024 policy segment. The 2025+ final test is transformed once after all choices are frozen.",
        "",
        dataframe_markdown(metrics[[column for column in columns if column in metrics.columns]]),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Execute the clean revision protocol."""

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_revision_config(args.config)
    experiment_id = args.experiment_id or default_experiment_id(config)
    output_dir = Path("reports/experiments") / experiment_id
    if output_dir.exists():
        raise FileExistsError(f"Experiment output already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    full = pd.read_csv(config.dataset_path, low_memory=False).replace([np.inf, -np.inf], np.nan)
    prices = pd.read_csv(config.price_path, low_memory=False)
    if "is_mock_price" in prices and prices["is_mock_price"].astype(str).str.lower().isin({"1", "true", "yes"}).any():
        raise ValueError("Revision protocol refuses mock price data.")
    features = select_revision_features(full, include_ticker=config.include_ticker_feature)
    assert_no_future_features(features)
    full = sanitize_features(full, features)

    all_metrics = []
    all_risk_curves = []
    all_cis = []
    split_audits: dict[str, Any] = {}
    first_split: RevisionSplit | None = None
    for horizon in config.horizons:
        horizon_data, target = prepare_horizon_dataset(full, horizon, config.neutral_zone)
        split = chronological_revision_split(horizon_data, prices, config)
        if first_split is None:
            first_split = split
        split_audits[f"tplus{horizon}"] = split.audit
        LOGGER.info(
            "T+%s split: train=%s cal_fit=%s cal_policy=%s final=%s",
            horizon,
            len(split.train),
            len(split.calibration_fit),
            len(split.calibration_policy),
            len(split.final_test),
        )
        for model_name in MODEL_NAMES:
            LOGGER.info("Training %s at T+%s", model_name, horizon)
            result = train_one_model(model_name, split, features, target, horizon, config, output_dir)
            if result:
                all_metrics.append(result)
                key = f"{model_name}_tplus{horizon}"
                all_risk_curves.append(pd.read_csv(output_dir / f"{key}_risk_coverage.csv"))
                all_cis.append(pd.read_csv(output_dir / f"{key}_confidence_intervals.csv"))

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(output_dir / "revision_model_metrics.csv", index=False)
    risk_curves = pd.concat(all_risk_curves, ignore_index=True) if all_risk_curves else pd.DataFrame()
    risk_curves.to_csv(output_dir / "risk_coverage_all.csv", index=False)
    confidence_intervals = pd.concat(all_cis, ignore_index=True) if all_cis else pd.DataFrame()
    confidence_intervals.to_csv(output_dir / "confidence_intervals_all.csv", index=False)
    write_manifest(output_dir, config, features, split_audits, metrics)
    write_calibration_report(metrics, output_dir / "calibration_report.md")
    if first_split is not None:
        report_split(first_split, config, output_dir / "purged_embargo_split_report.md")
    report_timestamp(full, config, output_dir / "prediction_timestamp_audit.md")
    if args.write_global_reports:
        write_calibration_report(metrics, Path("reports/calibration_revision.md"))
        if first_split is not None:
            report_split(first_split, config, Path("reports/purged_embargo_split_report.md"))
        report_timestamp(full, config, Path("reports/prediction_timestamp_audit.md"))

    result_root = Path("reports/results")
    (result_root / "baseline").mkdir(parents=True, exist_ok=True)
    (result_root / "selective_prediction").mkdir(parents=True, exist_ok=True)
    metrics.to_csv(result_root / "baseline" / f"{experiment_id}_metrics.csv", index=False)
    risk_curves.to_csv(result_root / "selective_prediction" / f"{experiment_id}_risk_coverage.csv", index=False)
    confidence_intervals.to_csv(result_root / "selective_prediction" / f"{experiment_id}_confidence_intervals.csv", index=False)
    figure_root = Path("reports/figures/risk_coverage") / experiment_id
    figure_root.mkdir(parents=True, exist_ok=True)
    for image in output_dir.glob("*_risk_coverage.png"):
        (figure_root / image.name).write_bytes(image.read_bytes())
    LOGGER.info("Revision experiment complete: %s", output_dir)


if __name__ == "__main__":
    main()
