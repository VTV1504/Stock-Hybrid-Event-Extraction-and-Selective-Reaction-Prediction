"""Consolidate revised T+1/T+3/T+7/T+10 results for paper revision.

The script only reads frozen experiment artifacts. It does not fit models,
select thresholds, or modify any dataset.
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
RESULT_DIR = REPORTS / "results" / "revision_horizons"
FIGURE_DIR = REPORTS / "figures" / "revision_horizons"
BASE_METRICS = REPORTS / "results" / "baseline" / "revision_final_metrics.csv"
BASE_CI = REPORTS / "results" / "baseline" / "revision_final_confidence_intervals.csv"
BASE_MANIFEST = REPORTS / "experiments" / "revision-v1-clean-20260826-r2" / "manifest.json"
T7_EXPERIMENT = REPORTS / "experiments" / "revision-v1-1-posthoc-t7-20260827"
MODEL_ORDER = ["majority_class", "event_prior", "logistic_regression", "random_forest", "xgboost"]
HORIZON_ORDER = [1, 3, 7, 10]


def markdown_table(frame: pd.DataFrame, decimals: int = 3) -> str:
    """Render a DataFrame as a compact Markdown table."""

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


def combine_metrics() -> pd.DataFrame:
    """Combine frozen revision-v1 metrics and the versioned T+7 amendment."""

    base = pd.read_csv(BASE_METRICS)
    base = base.loc[base["horizon"].isin([1, 3, 10])].copy()
    t7 = pd.read_csv(T7_EXPERIMENT / "revision_model_metrics.csv")
    all_columns = sorted(set(base.columns).union(t7.columns).union({"status", "evidence_class", "reason"}))
    base = base.reindex(columns=all_columns)
    t7 = t7.reindex(columns=all_columns)
    base["status"] = "completed"
    base["evidence_class"] = "confirmatory_revision_v1"
    t7["status"] = "completed"
    t7["evidence_class"] = "supplementary_posthoc_horizon_amendment"
    combined = pd.concat([base, t7], ignore_index=True)
    if "positive_prevalence" in combined:
        combined["final_positive_prevalence"] = combined["final_positive_prevalence"].fillna(
            pd.to_numeric(combined["positive_prevalence"], errors="coerce")
        )
    if "n" in combined:
        combined["final_n"] = combined["final_n"].fillna(pd.to_numeric(combined["n"], errors="coerce"))
    completed_mask = combined["status"].eq("completed")
    missing_selected = completed_mask & combined["selective_selected_n"].isna()
    combined.loc[missing_selected, "selective_selected_n"] = (
        pd.to_numeric(combined.loc[missing_selected, "final_test_n"], errors="coerce")
        * pd.to_numeric(combined.loc[missing_selected, "selective_coverage"], errors="coerce")
    ).round()
    majority_mask = combined["model"].eq("majority_class")
    for selective_column, final_column in (
        ("selective_balanced_accuracy", "final_balanced_accuracy"),
        ("selective_f1", "final_f1"),
        ("selective_pr_auc", "final_pr_auc"),
        ("selective_roc_auc", "final_roc_auc"),
    ):
        combined.loc[majority_mask, selective_column] = combined.loc[majority_mask, selective_column].fillna(
            combined.loc[majority_mask, final_column]
        )

    present_t1 = set(combined.loc[combined["horizon"].eq(1), "model"])
    blocked_rows = []
    majority_t1 = combined.loc[
        combined["horizon"].eq(1) & combined["model"].eq("majority_class")
    ]
    t1_n = int(majority_t1["final_test_n"].iloc[0]) if not majority_t1.empty else 384
    prevalence = float(majority_t1["final_positive_prevalence"].iloc[0]) if not majority_t1.empty else np.nan
    for model in MODEL_ORDER:
        if model in present_t1:
            continue
        row = {column: np.nan for column in all_columns}
        row.update(
            {
                "model": model,
                "horizon": 1,
                "target": "revision_target_1d",
                "final_test_n": t1_n,
                "final_positive_prevalence": prevalence,
                "status": "blocked",
                "evidence_class": "confirmatory_revision_v1_protocol_guard",
                "reason": "At least one authorized 2024 calibration partition contains only one target class.",
            }
        )
        blocked_rows.append(row)
    combined = pd.concat([combined, pd.DataFrame(blocked_rows)], ignore_index=True)
    model_rank = {model: index for index, model in enumerate(MODEL_ORDER)}
    horizon_rank = {horizon: index for index, horizon in enumerate(HORIZON_ORDER)}
    combined["_horizon_rank"] = combined["horizon"].map(horizon_rank)
    combined["_model_rank"] = combined["model"].map(model_rank)
    return combined.sort_values(["_horizon_rank", "_model_rank"]).drop(
        columns=["_horizon_rank", "_model_rank"]
    )


def combine_confidence_intervals() -> pd.DataFrame:
    """Combine clustered-bootstrap confidence intervals."""

    base = pd.read_csv(BASE_CI)
    base = base.loc[base["horizon"].isin([1, 3, 10])].copy()
    t7 = pd.read_csv(T7_EXPERIMENT / "confidence_intervals_all.csv")
    base["evidence_class"] = "confirmatory_revision_v1"
    t7["evidence_class"] = "supplementary_posthoc_horizon_amendment"
    return pd.concat([base, t7], ignore_index=True).sort_values(["horizon", "model", "metric"])


def split_accounting() -> pd.DataFrame:
    """Collect split counts for all four requested horizons."""

    base = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))
    t7 = json.loads((T7_EXPERIMENT / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for horizon, manifest, evidence in [
        (1, base, "confirmatory_revision_v1"),
        (3, base, "confirmatory_revision_v1"),
        (7, t7, "supplementary_posthoc_horizon_amendment"),
        (10, base, "confirmatory_revision_v1"),
    ]:
        audit = manifest["split_audits_by_horizon"][f"tplus{horizon}"]
        for partition, values in audit["partitions"].items():
            rows.append({"horizon": horizon, "partition": partition, "evidence_class": evidence, **values})
    return pd.DataFrame(rows)


def copy_t7_figures() -> None:
    """Copy T+7 figures into the paper-facing figure directory."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for image in T7_EXPERIMENT.glob("*_risk_coverage.png"):
        destination = FIGURE_DIR / image.name
        destination.write_bytes(image.read_bytes())


def plot_horizon_metrics(metrics: pd.DataFrame) -> None:
    """Plot comparable final-test discrimination metrics."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    completed = metrics.loc[
        metrics["status"].eq("completed") & metrics["model"].isin(["logistic_regression", "random_forest", "xgboost"])
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True)
    for model, group in completed.groupby("model", sort=False):
        label = model.replace("_", " ").title()
        axes[0].plot(group["horizon"], group["final_balanced_accuracy"], marker="o", label=label)
        axes[1].plot(group["horizon"], group["final_roc_auc"], marker="o", label=label)
    for axis, title, ylabel in [
        (axes[0], "Balanced Accuracy", "Balanced accuracy"),
        (axes[1], "ROC-AUC", "ROC-AUC"),
    ]:
        axis.axhline(0.5, color="0.45", linestyle="--", linewidth=1)
        axis.set(title=title, xlabel="Horizon (trading sessions)", ylabel=ylabel, ylim=(0.25, 0.75))
        axis.set_xticks(HORIZON_ORDER)
        axis.grid(alpha=0.25)
        axis.annotate(
            "T+1 learned models\nprotocol-blocked",
            xy=(1, 0.5),
            xytext=(1.35, 0.69),
            fontsize=8,
            color="0.35",
            arrowprops={"arrowstyle": "->", "color": "0.45", "linewidth": 0.9},
        )
    axes[1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "revised_horizon_discrimination.png", dpi=180)
    plt.close(fig)


def write_report(metrics: pd.DataFrame, ci: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Write an English, paper-ready interpretation with explicit caveats."""

    completed = metrics.loc[metrics["status"].eq("completed")].copy()
    result_columns = [
        "horizon",
        "model",
        "evidence_class",
        "final_test_n",
        "final_positive_prevalence",
        "classification_threshold",
        "final_accuracy",
        "final_balanced_accuracy",
        "final_precision",
        "final_recall",
        "final_f1",
        "final_roc_auc",
        "final_pr_auc",
    ]
    selective_columns = [
        "horizon",
        "model",
        "selection_threshold",
        "selective_coverage",
        "selective_selected_n",
        "selective_abstention_rate",
        "selective_risk",
        "selective_selective_accuracy",
        "selective_balanced_accuracy",
        "selective_f1",
        "selective_roc_auc",
        "aurc",
    ]
    split_summary = splits.pivot_table(
        index="horizon", columns="partition", values="final", aggfunc="first"
    ).reset_index()
    calibration_columns = [
        "horizon",
        "model",
        "calibration_fit_n",
        "calibration_policy_n",
        "raw_brier",
        "final_brier_score",
        "raw_ece",
        "calibrated_ece",
    ]
    learned = completed.loc[completed["model"].isin(["event_prior", "logistic_regression", "random_forest", "xgboost"])]
    blocked = metrics.loc[metrics["status"].eq("blocked"), ["horizon", "model", "status", "reason"]]
    lines = [
        "# Revised Results for T+1, T+3, T+7, and T+10",
        "",
        "## Evidence Status and Evaluation Protocol",
        "",
        "All reported horizons use the same event-session-close prediction timestamp, real OHLCV data, leakage-safe feature policy, +/-1% abnormal-return neutral zone, 2020-2023 training period, and 2024 calibration period. The final evaluation period is 2025-01-01 through 2026-05-20. A conservative T+10 trading-session purge and a two-session embargo are applied at every boundary. Model candidates are selected only on expanding folds inside the training period; sigmoid calibration is fitted on the first half of 2024, and classification/selection thresholds are fixed on the second half of 2024.",
        "",
        "T+3 and T+10 belong to the original revision-v1 confirmatory protocol. T+1 also belongs to revision-v1 but learned models are blocked because at least one authorized 2024 calibration partition contains only one class. T+7 was added later because the paper already uses this horizon. It follows the same frozen methodology but was specified after revision-v1 final-test outcomes had been accessed; therefore T+7 must be labelled a supplementary post-hoc horizon amendment rather than untouched confirmatory evidence.",
        "",
        "LightGBM is not included because it was not part of the pre-specified revision baseline family. Its earlier results remain legacy evidence. The revised comparison consists of a training-majority baseline, an event-prior baseline, Logistic Regression, Random Forest, and XGBoost.",
        "",
        "## Dataset and Split Accounting",
        "",
        markdown_table(split_summary, decimals=0),
        "",
        "The binary sample count differs by horizon because the neutral zone is applied independently to each horizon and because future-price availability decreases near the end of the price history. Purge accounting is based on the maximum T+10 outcome window for all horizons.",
        "",
        "## Protocol-Blocked Results",
        "",
        markdown_table(blocked, decimals=0),
        "",
        "These missing cells are deliberate protocol outcomes. No random-split fallback or test-informed calibration rule was introduced to manufacture T+1 learned-model metrics.",
        "",
        "## Complete Final-Test Metrics",
        "",
        markdown_table(completed[result_columns]),
        "",
        "Accuracy must be read together with balanced accuracy, F1, ROC-AUC, PR-AUC, and positive prevalence. The majority baseline has comparatively high accuracy at T+7 and T+10 because negative labels dominate, but its balanced accuracy is exactly 0.5 and its positive-class F1 is zero.",
        "",
        "## Selective Prediction Results",
        "",
        markdown_table(completed[selective_columns]),
        "",
        "Coverage is the fraction of final-test events retained by the confidence rule fixed in 2024. Selective accuracy is not directly comparable without coverage: a higher value obtained from 15%-18% coverage describes a narrow operating region, not overall forecasting performance. AURC and full risk-coverage curves are retained to avoid reporting only the most favorable point.",
        "",
        "## Calibration Diagnostics",
        "",
        markdown_table(learned[calibration_columns]),
        "",
        "Calibration is evaluated as an empirical procedure, not assumed to improve probabilities. It degrades Brier score and ECE for several T+3/T+10 models, whereas T+7 Random Forest and XGBoost show lower calibrated ECE. The small 2024 calibration partitions make these estimates uncertain.",
        "",
        "## Horizon-Specific Interpretation",
        "",
        "### T+1",
        "",
        "The final-test partition contains 384 observations with a positive prevalence of approximately 43.5%. The majority baseline obtains 56.5% accuracy but 0.5 balanced accuracy and zero positive-class F1. No revised learned-model result is reported because one or more authorized 2024 calibration partitions are single-class. Replacing this guard with a random split would change the protocol and reintroduce the comparability problem identified in the leakage audit. T+1 should therefore be reported as technically blocked under the current chronological calibration design, not as evidence that the models failed or succeeded.",
        "",
        "### T+3",
        "",
        "T+3 provides the strongest discrimination among the original confirmatory horizons. Random Forest reaches 56.2% accuracy, 60.7% balanced accuracy, 62.5% F1, and 0.628 ROC-AUC. XGBoost reaches 54.6% accuracy, 59.3% balanced accuracy, 61.7% F1, 0.644 ROC-AUC, and 0.502 PR-AUC. XGBoost has the strongest ranking metrics, while Random Forest has slightly stronger thresholded balanced accuracy and F1. Neither model exceeds the 58.3% majority baseline in raw accuracy, illustrating why accuracy alone is misleading under class imbalance. The confidence policy retains 100% of T+3 observations, so it does not identify a defensible abstention region at this horizon.",
        "",
        "### T+7",
        "",
        "The T+7 final test contains 857 observations with a positive prevalence of 34.7%. Overall thresholded accuracy is low for Logistic Regression (35.0%), Random Forest (41.1%), and XGBoost (41.8%) because the calibration-selected thresholds prioritize the minority positive class: recall is 96.0%, 95.6%, and 97.0%, respectively. Balanced accuracy is approximately 49.3%, 53.9%, and 54.7%, while ROC-AUC is 0.549, 0.543, and 0.540. These values indicate weak pooled directional discrimination, not a robust high-accuracy horizon.",
        "",
        "The selective policy retains only 15.1% of Random Forest observations and 18.0% of XGBoost observations. Within those narrow subsets, selective accuracy is 68.2% and 66.2%, respectively. However, ticker-clustered confidence intervals are wide: Random Forest selective accuracy has a 95% interval of approximately 54.4%-82.6%, and XGBoost approximately 47.6%-82.7%. This is potentially useful exploratory evidence for abstention, but its low coverage, uncertainty, and post-hoc horizon status prevent a strong generalization claim.",
        "",
        "### T+10",
        "",
        "T+10 does not show reliable discrimination. XGBoost records 53.8% accuracy but only 43.9% balanced accuracy, 10.5% F1, and 0.429 ROC-AUC. Random Forest and Logistic Regression also remain below 0.5 ROC-AUC. The majority baseline reaches 63.6% accuracy because the positive prevalence is only 36.4%, yet its balanced accuracy is 0.5 and F1 is zero. Selective policies do not repair the ranking weakness; apparently acceptable selected accuracy is largely associated with predicting the dominant negative class.",
        "",
        "## Cross-Horizon Interpretation",
        "",
        "The revised evidence does not support a monotonic improvement with a longer horizon. T+3 contains modest but measurable ranking signal. T+7 contains weak pooled signal and a narrow exploratory selective region. T+10 is largely non-discriminative, and T+1 cannot be evaluated with learned models under the authorized calibration split. These differences are consistent with temporal drift, class-prevalence changes, heterogeneous corporate actions, and rapid decay of event-specific information.",
        "",
        "The revised results are materially lower than earlier random-split and test-selected subgroup results. This reduction is expected after enforcing chronological separation, train-fitted preprocessing, calibration-only policy selection, purge/embargo, and full coverage-risk reporting. The revised paper should not preserve legacy claims merely because they are numerically stronger.",
        "",
        "## Recommended Paper Presentation",
        "",
        "Use T+3 as the primary confirmatory result, T+10 as a negative longer-horizon robustness result, and T+1 as a documented calibration-data limitation. Present T+7 in a separate supplementary or additional-horizon subsection with an explicit post-hoc amendment statement. If T+7 must remain in the main comparison table, add an `Evidence status` column and identify it as `supplementary post-hoc`.",
        "",
        "A defensible summary is: the chronological evaluation finds modest pooled discrimination at T+3, weak pooled discrimination at T+7 with a low-coverage exploratory selective region, and no reliable signal at T+10. The current protocol cannot estimate T+1 learned models because of single-class calibration partitions. No result supports universal high-accuracy prediction across corporate actions or horizons.",
        "",
        "## Statistical Uncertainty",
        "",
        f"The file `reports/results/revision_horizons/revision_horizon_confidence_intervals.csv` contains {len(ci)} ticker-clustered percentile intervals based on 500 fixed-seed bootstrap replicates. Intervals must accompany selective T+7 claims because selected sample counts are only 129 for Random Forest and 154 for XGBoost.",
        "",
        "## Reproducibility and Audit Trail",
        "",
        "The controlling revision-v1 manifest is `reports/experiments/revision-v1-clean-20260826-r2/manifest.json`. The T+7 amendment manifest is `reports/experiments/revision-v1-1-posthoc-t7-20260827/manifest.json`. Both record input hashes, feature versions, target versions, split counts, model parameters, thresholds, calibration rules, random seed, purge, and embargo. The T+7 run did not crawl news, re-extract events, invoke an LLM, or collect prices.",
    ]
    (REPORTS / "revision_horizon_t1_t3_t7_t10_paper_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Build all paper-facing revised horizon artifacts."""

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = combine_metrics()
    ci = combine_confidence_intervals()
    splits = split_accounting()
    metrics.to_csv(RESULT_DIR / "revision_horizon_model_results.csv", index=False)
    ci.to_csv(RESULT_DIR / "revision_horizon_confidence_intervals.csv", index=False)
    splits.to_csv(RESULT_DIR / "revision_horizon_split_accounting.csv", index=False)
    selective_columns = [
        "horizon",
        "model",
        "status",
        "evidence_class",
        "final_test_n",
        "selection_threshold",
        "selective_coverage",
        "selective_selected_n",
        "selective_abstention_rate",
        "selective_risk",
        "selective_selective_accuracy",
        "selective_balanced_accuracy",
        "selective_f1",
        "selective_roc_auc",
        "aurc",
    ]
    metrics[selective_columns].to_csv(RESULT_DIR / "revision_horizon_selective_results.csv", index=False)
    paper_columns = [
        "horizon",
        "model",
        "status",
        "evidence_class",
        "final_test_n",
        "final_positive_prevalence",
        "classification_threshold",
        "final_accuracy",
        "final_balanced_accuracy",
        "final_precision",
        "final_recall",
        "final_f1",
        "final_roc_auc",
        "final_pr_auc",
        "selective_coverage",
        "selective_selected_n",
        "selective_selective_accuracy",
        "selective_risk",
        "aurc",
        "reason",
    ]
    metrics[paper_columns].to_csv(RESULT_DIR / "revision_horizon_paper_table.csv", index=False)
    copy_t7_figures()
    plot_horizon_metrics(metrics)
    write_report(metrics, ci, splits)
    print(f"Wrote {REPORTS / 'revision_horizon_t1_t3_t7_t10_paper_results.md'}")


if __name__ == "__main__":
    main()
