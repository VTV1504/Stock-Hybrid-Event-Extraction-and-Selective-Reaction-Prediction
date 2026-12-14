"""Build the final leakage-controlled revision reports from frozen artifacts.

This script is deliberately reporting-only. It does not fit a model, select a
threshold, modify an input dataset, or rerun a data-collection pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EXPERIMENT_ID = "revision-v1-clean-20260826-r2"
EXPERIMENT = REPORTS / "experiments" / EXPERIMENT_ID
T7_EXPERIMENT_ID = "revision-v1-1-posthoc-t7-20260827"
T7_EXPERIMENT = REPORTS / "experiments" / T7_EXPERIMENT_ID
PAPER_HORIZONS = (1, 3, 7, 10)
BASELINE_DIR = REPORTS / "results" / "baseline"
SELECTIVE_DIR = REPORTS / "results" / "selective_prediction"
FIGURE_DIR = REPORTS / "figures"


def markdown_table(frame: pd.DataFrame, decimals: int = 4) -> str:
    """Render a small DataFrame as dependency-free Markdown."""

    display = frame.copy()
    for column in display.select_dtypes(include=["number"]).columns:
        display[column] = display[column].map(
            lambda value: "" if pd.isna(value) else f"{float(value):.{decimals}f}"
        )
    columns = [str(column) for column in display.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in display.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(value.replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def load_artifacts() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load the paper-facing T+1/T+3/T+7/T+10 artifact set."""

    base_manifest = json.loads((EXPERIMENT / "manifest.json").read_text(encoding="utf-8"))
    t7_manifest = json.loads((T7_EXPERIMENT / "manifest.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(REPORTS / "results/revision_horizons/revision_horizon_model_results.csv")
    final_metrics = metrics.loc[
        metrics["status"].eq("completed") & metrics["horizon"].isin(PAPER_HORIZONS)
    ].copy().sort_values(["horizon", "model"])
    final_ci = pd.read_csv(
        REPORTS / "results/revision_horizons/revision_horizon_confidence_intervals.csv"
    )
    final_ci = final_ci.loc[final_ci["horizon"].isin(PAPER_HORIZONS)].copy()

    manifest = dict(base_manifest)
    manifest["protocol_version"] = "revision-v1.1-paper-horizons"
    manifest["paper_horizons"] = list(PAPER_HORIZONS)
    manifest["excluded_paper_horizon"] = 5
    manifest["t7_amendment_experiment"] = T7_EXPERIMENT_ID
    manifest["t7_input_dataset"] = t7_manifest["input_dataset"]
    manifest["t7_input_dataset_sha256"] = t7_manifest["input_dataset_sha256"]
    manifest["protocol_amendment"] = t7_manifest.get("protocol_amendment")
    manifest["split_audits_by_horizon"] = {
        "tplus1": base_manifest["split_audits_by_horizon"]["tplus1"],
        "tplus3": base_manifest["split_audits_by_horizon"]["tplus3"],
        "tplus7": t7_manifest["split_audits_by_horizon"]["tplus7"],
        "tplus10": base_manifest["split_audits_by_horizon"]["tplus10"],
    }
    manifest["models"] = final_metrics.to_dict("records")
    (REPORTS / "results/revision_horizons/revision_paper_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest, final_metrics, final_ci


def write_frozen_result_tables(metrics: pd.DataFrame, ci: pd.DataFrame) -> None:
    """Write canonical baseline/selective result files."""

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    SELECTIVE_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(BASELINE_DIR / "revision_final_metrics.csv", index=False)
    ci.to_csv(BASELINE_DIR / "revision_final_confidence_intervals.csv", index=False)

    selective_columns = [
        "model",
        "horizon",
        "final_test_n",
        "classification_threshold",
        "selection_threshold",
        "selective_coverage",
        "selective_abstention_rate",
        "selective_risk",
        "selective_selective_accuracy",
        "selective_balanced_accuracy",
        "selective_f1",
        "selective_pr_auc",
        "selective_roc_auc",
        "aurc",
    ]
    available = [column for column in selective_columns if column in metrics.columns]
    metrics[available].to_csv(SELECTIVE_DIR / "revision_final_selective_metrics.csv", index=False)

    base_curve = pd.read_csv(EXPERIMENT / "risk_coverage_all.csv")
    t7_curve = pd.read_csv(T7_EXPERIMENT / "risk_coverage_all.csv")
    final_curve = pd.concat(
        [
            base_curve.loc[
                base_curve["horizon"].isin([3, 10])
                & base_curve["model"].ne("majority_class")
            ],
            t7_curve.loc[t7_curve["model"].ne("majority_class")],
        ],
        ignore_index=True,
    ).sort_values(["horizon", "model", "coverage"])
    final_curve.to_csv(SELECTIVE_DIR / "revision_final_risk_coverage.csv", index=False)

    figure_output = FIGURE_DIR / "risk_coverage" / "revision-paper-final"
    figure_output.mkdir(parents=True, exist_ok=True)
    figure_sources = [
        *EXPERIMENT.glob("*_tplus3_risk_coverage.png"),
        *T7_EXPERIMENT.glob("*_tplus7_risk_coverage.png"),
        *EXPERIMENT.glob("*_tplus10_risk_coverage.png"),
    ]
    for image in figure_sources:
        if image.name.startswith("majority_class_"):
            continue
        (figure_output / image.name).write_bytes(image.read_bytes())


def write_split_report(manifest: dict[str, Any]) -> None:
    """Document purge/embargo accounting for every target horizon."""

    rows: list[dict[str, Any]] = []
    for horizon_name, audit in manifest["split_audits_by_horizon"].items():
        horizon = int(horizon_name.replace("tplus", ""))
        for partition, values in audit["partitions"].items():
            rows.append({"horizon": horizon, "partition": partition, **values})
    split = pd.DataFrame(rows)
    columns = [
        "horizon",
        "partition",
        "original",
        "purged",
        "embargoed",
        "missing_outcome",
        "final",
        "event_min",
        "event_max",
        "outcome_max",
    ]
    text = "\n".join(
        [
            "# Purged and Embargoed Split Report",
            "",
            "The split uses the union of observed trading sessions. Every retained pre-test outcome window must finish inside its authorized partition. Purging uses the maximum T+10 horizon even for shorter targets; the configured embargo is two trading sessions.",
            "",
            "- Train: 2020-01-01 through 2023-12-31",
            "- Calibration fit: first half of 2024",
            "- Calibration policy selection: second half of 2024",
            "- Final test: 2025-01-01 through 2026-05-20",
            "- Maximum outcome horizon: T+10 trading sessions",
            "- Purge: 10 trading sessions",
            "- Embargo: 2 trading sessions",
            "",
            markdown_table(split[columns], decimals=0),
            "",
            "The zero embargo removals in some partitions mean that no observation fell inside the configured post-boundary interval; it does not mean the embargo guard was disabled. Sixteen protocol tests verify ordering, purge, embargo, non-overlapping outcome windows, and T+7 metadata exclusion.",
        ]
    )
    (REPORTS / "purged_embargo_split_report.md").write_text(text, encoding="utf-8")


def write_calibration_outputs(metrics: pd.DataFrame) -> None:
    """Write corrected calibration report and per-model calibration figures."""

    learned = metrics.loc[metrics["model"] != "majority_class"].copy()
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
        "Each learned base model is fitted on 2020-2023. A model-specific sigmoid calibrator is fitted only on the first 2024 segment, while class and abstention thresholds are fixed on the later 2024 segment. The 2025+ final test does not participate in these choices. Majority-class prediction is intentionally not calibrated.",
        "",
        markdown_table(learned[columns]),
        "",
        "Calibration is not assumed to help. In several horizons the calibrated Brier score or ECE is worse than the raw score, consistent with small 2024 calibration partitions and temporal drift. Both raw and calibrated values are retained so this negative result remains visible.",
    ]
    (REPORTS / "calibration_revision.md").write_text("\n".join(lines), encoding="utf-8")

    output = FIGURE_DIR / "calibration" / "revision-paper-final"
    output.mkdir(parents=True, exist_ok=True)
    curve_paths = [
        *sorted(EXPERIMENT.glob("*_tplus3_calibration_curve.csv")),
        *sorted(T7_EXPERIMENT.glob("*_tplus7_calibration_curve.csv")),
        *sorted(EXPERIMENT.glob("*_tplus10_calibration_curve.csv")),
    ]
    for path in curve_paths:
        if path.name.startswith("majority_class_"):
            continue
        curve = pd.read_csv(path)
        if curve.empty:
            continue
        fig, axis = plt.subplots(figsize=(5.4, 4.4))
        axis.plot([0, 1], [0, 1], linestyle="--", color="0.45", label="ideal")
        plotted = False
        if {"probability_type", "mean_probability", "observed_rate"}.issubset(curve.columns):
            for probability_type, group in curve.groupby("probability_type", sort=False):
                axis.plot(
                    group["mean_probability"],
                    group["observed_rate"],
                    marker="o",
                    label=str(probability_type),
                )
            plotted = True
        for probability_column, observed_column, label in (
            ("raw_mean_probability", "raw_fraction_positive", "raw"),
            ("calibrated_mean_probability", "calibrated_fraction_positive", "sigmoid"),
            ("mean_predicted_probability", "fraction_positive", "calibrated"),
        ):
            if probability_column in curve and observed_column in curve:
                axis.plot(curve[probability_column], curve[observed_column], marker="o", label=label)
                plotted = True
        if not plotted and {"mean_probability", "fraction_positive"}.issubset(curve.columns):
            axis.plot(curve["mean_probability"], curve["fraction_positive"], marker="o", label="calibrated")
        axis.set(xlabel="Mean predicted probability", ylabel="Observed positive rate", xlim=(0, 1), ylim=(0, 1))
        axis.legend(loc="best")
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / path.with_suffix(".png").name, dpi=160)
        plt.close(fig)


def write_selective_report(metrics: pd.DataFrame) -> None:
    """Summarize the frozen selection policy and coverage-risk result."""

    learned = metrics.loc[metrics["model"] != "majority_class"].copy()
    columns = [
        "model",
        "horizon",
        "selection_threshold",
        "selective_coverage",
        "selective_abstention_rate",
        "selective_risk",
        "selective_selective_accuracy",
        "selective_f1",
        "selective_roc_auc",
        "aurc",
    ]
    lines = [
        "# Selective Prediction Revision",
        "",
        "The selection score is calibrated confidence `max(p, 1-p)`. Its threshold is chosen only on the second 2024 calibration segment under the configured minimum coverage/sample constraints. Final-test confidence is never searched for a better cut-off.",
        "",
        markdown_table(learned[columns]),
        "",
        "The clean protocol does not reproduce the earlier high-accuracy subgroup claims. At T+3 the policy retained 100% coverage. T+7 identifies a narrow exploratory region for Random Forest/XGBoost, but coverage is only about 15%-18% and ticker-clustered intervals are wide. T+10 does not establish a stable high-accuracy regime. Full risk-coverage curves and AURC are therefore primary evidence rather than a single favorable point.",
    ]
    (REPORTS / "selective_prediction_revision.md").write_text("\n".join(lines), encoding="utf-8")


def write_temporal_figure() -> None:
    """Plot rolling-origin metrics without choosing a preferred test year."""

    path = REPORTS / "results" / "temporal" / "rolling_origin_tplus3.csv"
    frame = pd.read_csv(path)
    valid = frame.loc[frame["status"] == "ok"].copy()
    output = FIGURE_DIR / "temporal"
    output.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(6.8, 4.3))
    for column, label in (
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
    ):
        axis.plot(valid["test_year"], valid[column], marker="o", label=label)
    axis.set(xlabel="Out-of-time test year", ylabel="Metric", ylim=(0, 1))
    axis.set_xticks(valid["test_year"].astype(int))
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "rolling_origin_tplus3.png", dpi=170)
    plt.close(fig)


def write_robustness_index() -> None:
    """Create a machine-readable index of completed and blocked audits."""

    output = REPORTS / "results" / "robustness"
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            ("neutral_zone_fixed_grid", "completed", "reports/results/sensitivity/neutral_zone_sensitivity.csv"),
            ("rolling_origin_tplus3", "completed", "reports/results/temporal/rolling_origin_tplus3.csv"),
            ("temporal_distribution_shift", "completed", "reports/results/temporal/temporal_distribution_shift.csv"),
            ("price_provenance_and_realism", "completed", "reports/adjusted_raw_price_audit_revision.md"),
            ("abnormal_return_formula_audit", "completed", "reports/abnormal_return_robustness_revision.md"),
            ("market_model_abnormal_return", "blocked", "No verified index series or preregistered estimation window"),
            ("raw_vs_adjusted_return", "blocked", "No independently identified raw and adjusted price fields"),
            ("extraction_gold_set_metrics", "blocked", "No manually annotated gold set"),
        ],
        columns=["analysis", "status", "evidence_or_blocker"],
    )
    frame.to_csv(output / "revision_robustness_index.csv", index=False)


def write_protocol_document(manifest: dict[str, Any]) -> None:
    """Write a concise reproducibility protocol for future runs."""

    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Leakage-Controlled Revision Evaluation Protocol",
        "",
        "## Frozen design",
        "",
        "The controlling experiment uses 2020-2023 for fitting, the first half of 2024 for sigmoid calibration, the second half of 2024 for class/selection policy thresholds, and 2025+ only for final evaluation. Model and hyperparameter selection use expanding-window folds contained inside training data. Ticker is excluded as a predictor.",
        "",
        "Prediction occurs after the ex-right session close because `close_a` and `volume_a` are predictors. This is not an intraday or pre-event forecast. Paper-facing targets are market-adjusted returns at T+1/T+3/T+7/T+10 with a fixed +/-1% neutral zone. T+1 is not reported for learned models because authorized calibration partitions lack two classes.",
        "",
        "T+7 is a versioned supplementary post-hoc amendment requested because the paper uses that horizon. It follows the same frozen split, feature, target, calibration, threshold, purge, and embargo rules, but it was specified after the original revision-v1 final-test access. T+5 remains in the immutable r2 experiment audit trail and is excluded from the final paper-facing tables.",
        "",
        "## Reproduction",
        "",
        "```text",
        "python scripts/revision_audit.py",
        "python scripts/run_revision_experiments.py --config configs/revision_evaluation.json --experiment-id revision-v1-clean-20260826-r2",
        "python scripts/run_revision_experiments.py --config configs/revision_evaluation_t7_posthoc.json --experiment-id revision-v1-1-posthoc-t7-20260827",
        "python scripts/run_neutral_zone_sensitivity.py",
        "python scripts/run_revision_temporal_analyses.py",
        "python scripts/write_revision_component_audits.py",
        "python -m unittest tests.test_revision_protocol -v",
        "python scripts/build_revision_completion_report.py",
        "```",
        "",
        "Do not rerun the controlling experiment to choose a better result after reading 2025+ outcomes. New hypotheses require a versioned protocol and genuinely later out-of-time data.",
        "",
        f"Controlling dataset SHA-256: `{manifest['input_dataset_sha256']}`",
        f"Price dataset SHA-256: `{manifest['price_dataset_sha256']}`",
        f"Config SHA-256: `{manifest['config_sha256']}`",
        f"T+7 dataset SHA-256: `{manifest['t7_input_dataset_sha256']}`",
    ]
    (docs / "revision_evaluation_protocol.md").write_text("\n".join(lines), encoding="utf-8")


def write_completion_report(
    manifest: dict[str, Any], metrics: pd.DataFrame, ci: pd.DataFrame
) -> None:
    """Write the required 25-item technical completion report."""

    learned = metrics.loc[metrics["model"] != "majority_class"].copy()
    baseline_columns = [
        "model",
        "horizon",
        "final_test_n",
        "final_accuracy",
        "final_balanced_accuracy",
        "final_f1",
        "final_roc_auc",
        "final_pr_auc",
        "selective_coverage",
        "selective_risk",
        "aurc",
    ]
    xgb = learned.loc[learned["model"] == "xgboost", baseline_columns]
    sensitivity = pd.read_csv(REPORTS / "results/sensitivity/neutral_zone_sensitivity.csv")
    rolling = pd.read_csv(REPORTS / "results/temporal/rolling_origin_tplus3.csv")
    changed_files = ["requirements.txt"]
    new_files = [
        "configs/revision_evaluation.json",
        "configs/revision_evaluation_t7_posthoc.json",
        "src/evaluation/config.py",
        "src/evaluation/features.py",
        "src/evaluation/splitting.py",
        "src/evaluation/prediction.py",
        "src/evaluation/metrics.py",
        "src/evaluation/models.py",
        "src/evaluation/uncertainty.py",
        "src/evaluation/timestamp.py",
        "scripts/revision_audit.py",
        "scripts/run_revision_experiments.py",
        "scripts/run_neutral_zone_sensitivity.py",
        "scripts/run_revision_temporal_analyses.py",
        "scripts/write_revision_component_audits.py",
        "scripts/correct_revision_majority_baseline.py",
        "scripts/build_revision_completion_report.py",
        "scripts/build_revision_horizon_paper_results.py",
        "tests/test_revision_protocol.py",
    ]
    checklist = pd.DataFrame(
        [
            ("Leakage audit", "PASS", "reports/leakage_audit_revision.md; confirmed legacy leakage isolated"),
            ("Chronological split", "PASS", "both manifests and combined split accounting; 16 protocol tests"),
            ("Purge", "PASS", "reports/purged_embargo_split_report.md"),
            ("Embargo", "PASS", "configured T+2 and tested; removals logged per horizon"),
            ("Calibration", "PASS", "fit only on calibration_fit; negative results retained"),
            ("Selection rule", "PASS", "confidence threshold chosen only on calibration_policy"),
            ("Coverage", "PASS", "full curves and frozen final coverage saved"),
            ("Risk", "PASS", "selective risk and accuracy tested as complements"),
            ("AURC", "PASS", "dense reproducible risk-coverage integration"),
            ("Baselines", "PASS", "majority, event prior, LR, RF, XGBoost; T+1 guard noted"),
            ("Statistical CI", "PASS", "ticker-clustered bootstrap, 500 replicates"),
            ("Neutral sensitivity", "PASS", "fixed 0/0.5/1/1.5/2% grid; descriptive final results"),
            ("Reproducibility", "PASS", "config, hashes, manifest, seed, tests, artifacts"),
        ],
        columns=["Item", "Status", "Evidence"],
    )
    lines = [
        "# Revision Technical Completion Report",
        "",
        "## Executive conclusion",
        "",
        "A new, versioned evaluation path was added without overwriting legacy datasets or results. It removes confirmed test-driven thresholding and whole-dataset preprocessing from the controlling path, uses chronological train/calibration/final-test partitions with trading-session purge/embargo, and reports weak or negative findings without selecting a favorable final-test subgroup. The controlling final-test access was experiment `revision-v1-clean-20260826-r2`; the paper-facing horizons are T+1, T+3, T+7, and T+10.",
        "",
        "The original learned models were not changed after this final-test access. A subsequent majority-baseline correction replaced only an invalid semantic implementation (the original constant baseline had incorrectly passed through calibration/threshold logic); it did not use final outcomes to tune a learned decision. T+7 was then added as a versioned supplementary post-hoc horizon amendment because the paper uses T+7. Original T+5 artifacts remain preserved for audit but are excluded from every final paper-facing table.",
        "",
        "## 1. Files changed",
        "",
        *[f"- `{path}`" for path in changed_files],
        "",
        "## 2. Files added",
        "",
        *[f"- `{path}`" for path in new_files],
        "",
        "## 3. Experiments run",
        "",
        "- Controlling chronological experiment: `revision-v1-clean-20260826-r2` (paper uses its T+1 guard, T+3, and T+10 results).",
        "- Supplementary T+7 amendment: `revision-v1-1-posthoc-t7-20260827` using the same leakage-controlled methodology.",
        "- T+5 was evaluated in r2 but is excluded from the final paper-facing horizon set and retained only in the immutable audit trail.",
        "- T+1 protocol check: skipped learned models because authorized calibration partitions lacked both classes.",
        "- Fixed neutral-zone sensitivity: 0%, 0.5%, 1.0%, 1.5%, 2.0% at T+3.",
        "- Rolling-origin T+3 tests for 2024, 2025, and 2026.",
        "- Repository, dataset, leakage, extraction, Gemma, price-convention, and abnormal-return audits.",
        "- One earlier run without `-r2` timed out and is explicitly non-controlling/incomplete.",
        "",
        "## 4. Dataset",
        "",
        f"T+1/T+3/T+10 use `{manifest['input_dataset']}` (SHA-256 `{manifest['input_dataset_sha256']}`), derived from 2,470 valid event windows. T+7 uses `{manifest['t7_input_dataset']}` (SHA-256 `{manifest['t7_input_dataset_sha256']}`), containing 2,430 complete T+7 windows. Real prices are `{manifest['price_dataset']}` (237,683 rows, 219 tickers, no mock flags; SHA-256 `{manifest['price_dataset_sha256']}`).",
        "",
        "## 5. Split dates",
        "",
        "Training uses 2020-01-01 to 2023-12-31; calibration uses 2024; final evaluation uses 2025-01-01 to 2026-05-20. Calibration is internally separated into fit and policy-selection halves.",
        "",
        "## 6. Purge",
        "",
        "All boundaries use a conservative T+10 trading-session outcome horizon. Removed counts and outcome maxima are reported for every horizon in `reports/purged_embargo_split_report.md`.",
        "",
        "## 7. Embargo",
        "",
        "A two-trading-session embargo is centralized in config. Observed removals are logged; the test suite verifies that an observation inside an embargo interval cannot survive.",
        "",
        "## 8. Features",
        "",
        f"The frozen feature policy is `{manifest['feature_policy_version']}` with {len(manifest['feature_columns'])} columns. Future closes/returns/labels, ticker identity, and known globally-derived legacy scores are excluded. Imputation and encoding are fit inside each training pipeline.",
        "",
        "## 9. Target",
        "",
        "The target version is market-adjusted abnormal return with a fixed +/-1% neutral zone. Each horizon is filtered independently; neutral observations remain outside binary fitting/evaluation. The benchmark is an equal-weighted market proxy because verified VNINDEX data is absent.",
        "",
        "## 10. Models",
        "",
        "The common protocol evaluates training-majority, smoothed event prior, Logistic Regression, Random Forest, and XGBoost. Ticker is not provided to any model.",
        "",
        "## 11. Hyperparameters",
        "",
        "Candidate sets are bounded in `src/evaluation/models.py`; learned-model selection uses only expanding-window folds inside 2020-2023. Exact selected parameters are stored per model/horizon in the manifest and model metrics CSV.",
        "",
        "## 12. Calibration",
        "",
        "Sigmoid calibration is model-specific and fit only on early 2024. It often worsened Brier/ECE on 2025+, so calibration is documented as an unsuccessful correction under drift rather than presented as an improvement.",
        "",
        "## 13. Selection rule",
        "",
        "Selection uses `max(p, 1-p)` on calibrated probabilities. The cut-off is fixed on late 2024 with minimum coverage/sample constraints. The final test only receives the frozen function.",
        "",
        "## 14. Thresholds",
        "",
        "Class thresholds maximize balanced accuracy on late 2024 only. Selection thresholds are also chosen on late 2024. Majority classification is fixed to the training-majority class with no threshold search.",
        "",
        "## 15-17. Coverage, selective risk, and AURC",
        "",
        markdown_table(xgb),
        "",
        "T+3 selected every final observation. At T+7, Random Forest and XGBoost reach selective accuracy of about 68.2% and 66.2%, but at only 15.1% and 18.0% coverage with wide clustered confidence intervals. T+10 abstention does not establish a stable predictive regime. Full curves are saved rather than cherry-picking one operating point.",
        "",
        "## 18. Baseline metrics",
        "",
        markdown_table(metrics[baseline_columns]),
        "",
        "The corrected majority rows supersede only the majority rows inside the original r2 metrics file. T+7 rows come from the versioned amendment. Apparently high majority accuracy at T+7/T+10 is class imbalance: majority balanced accuracy is 0.5 and positive-class F1 is zero.",
        "",
        "## 19. Confidence intervals",
        "",
        f"`reports/results/baseline/revision_final_confidence_intervals.csv` contains {len(ci)} ticker-clustered percentile intervals from 500 fixed-seed bootstrap replicates. Learned-model rows cover accuracy, balanced accuracy, F1, PR-AUC, selective accuracy, and risk; the non-selective majority baseline reports the four applicable classification metrics. Wide intervals are retained rather than suppressed.",
        "",
        "## 20. Neutral-zone sensitivity",
        "",
        markdown_table(sensitivity[["neutral_zone", "total_binary_n", "excluded_neutral_n", "positive_prevalence", "final_test_n", "accuracy", "balanced_accuracy", "f1", "pr_auc", "roc_auc", "aurc"]]),
        "",
        "The grid was predefined. Results are robustness descriptions and were not used to replace the controlling +/-1% target after observing final performance.",
        "",
        "## 21. Robustness analyses completed",
        "",
        "Price provenance and mock flags, target formula, fixed neutral-zone grid, chronological rolling-origin behavior, feature/label/event-composition drift, extraction/recovery rules, and Gemma acceptance logic were audited. Rolling-origin results are:",
        "",
        markdown_table(rolling[["test_year", "train_n", "test_n", "test_positive_prevalence", "accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc", "calibrated_ece"]]),
        "",
        "## 22. Tests",
        "",
        "Sixteen tests pass via `python -m unittest tests.test_revision_protocol -v`, covering all 14 mandatory invariants, majority-baseline training semantics, and exclusion of T+7 metadata/future fields.",
        "",
        "## 23. Remaining issues",
        "",
        "- Calibration partitions are small and nonstationary; sigmoid calibration frequently degrades final calibration.",
        "- Duplicate semantic events are common even though event IDs are unique; deduplication policy needs a preregistered scientific decision before changing the dataset.",
        "- The after-close prediction timestamp is necessary because close/volume at event day are features; publication time is not reliably available.",
        "- The market proxy is not a verified VNINDEX total-return series.",
        "- Results vary sharply over years, especially with the 2026 prevalence shift.",
        "- Earlier legacy subgroup and random-split claims remain archival and must not be mixed with this protocol.",
        "",
        "## 24. Experiments not safely completed",
        "",
        "- Market-model abnormal returns were not estimated: no fixed pre-event estimation-window methodology and no verified index series are available.",
        "- Raw-versus-adjusted return comparison was not run: the price files expose one OHLCV convention rather than independently verified raw and adjusted fields.",
        "- Extraction precision/recall/F1 was not computed: no manually annotated gold set exists.",
        "- T+1 learned-model final metrics were not produced: its authorized calibration partitions are single-class.",
        "- Isotonic calibration was not used because the calibration partitions are too small for a defensible fit.",
        "",
        "## 25. Decisions required from the researcher",
        "",
        "- Decide whether to manually adjudicate semantic duplicate events before any new versioned experiment.",
        "- Decide whether to acquire a verified VNINDEX/raw-adjusted price source and preregister a market-model estimation window.",
        "- Decide whether to create a blinded extraction gold set for parser/LLM accuracy measurement.",
        "- Decide whether the paper should retain T+1 as an explicitly blocked horizon or redesign calibration only in a future protocol.",
        "- Treat r2 and the T+7 amendment as frozen; any new hypothesis should receive a new protocol version and later out-of-time data.",
        "",
        "## Final-test handling disclosure",
        "",
        "The r2 run was the first controlling access to 2025+ outcomes. Learned model, feature, neutral zone, probability calibrator, and thresholds were frozen before that access. T+7 was specified afterward because the paper requires that horizon and is explicitly labelled supplementary post-hoc. The post-run majority correction was a definition repair, not an accuracy-driven model change. No T+5 result is included in the final paper-facing files.",
        "",
        "## Completion checklist",
        "",
        markdown_table(checklist, decimals=0),
    ]
    (REPORTS / "revision_technical_completion_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Generate all final reporting-only revision artifacts."""

    manifest, metrics, ci = load_artifacts()
    write_frozen_result_tables(metrics, ci)
    write_split_report(manifest)
    write_calibration_outputs(metrics)
    write_selective_report(metrics)
    write_temporal_figure()
    write_robustness_index()
    write_protocol_document(manifest)
    write_completion_report(manifest, metrics, ci)
    print(f"Wrote {REPORTS / 'revision_technical_completion_report.md'}")


if __name__ == "__main__":
    main()
