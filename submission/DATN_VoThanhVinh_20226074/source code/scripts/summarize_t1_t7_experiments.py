"""Create combined T+1 rights-issue and T+7 experiment reports."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.tabular_training import dataframe_to_markdown  # noqa: E402

REPORTS = Path("reports")
ASSETS = Path("reports/thesis_assets")


def main() -> None:
    """Combine experiment outputs and write an interpretation summary."""

    t1 = pd.read_csv(REPORTS / "t1_rights_issue_baseline_results.csv")
    t7 = pd.read_csv(REPORTS / "t7_exright_model_results.csv")
    columns = [
        "horizon",
        "subset",
        "model",
        "status",
        "samples",
        "train_rows",
        "test_rows",
        "split_method",
        "best_threshold",
        "accuracy",
        "precision",
        "recall",
        "F1",
        "ROC-AUC",
        "source",
    ]
    comparison = pd.concat([t1.reindex(columns=columns), t7.reindex(columns=columns)], ignore_index=True)
    comparison.to_csv(REPORTS / "t1_t7_model_comparison.csv", index=False)
    comparison.to_csv(ASSETS / "table_t1_t7_model_comparison.csv", index=False)
    (ASSETS / "table_t1_t7_model_comparison.md").write_text(
        dataframe_to_markdown(comparison), encoding="utf-8"
    )

    best_t7 = t7[t7["status"].eq("trained")].sort_values(
        ["accuracy", "ROC-AUC"], ascending=False
    ).iloc[0]
    t1_trained = t1[t1["status"].isin(["trained", "existing_reference"])].sort_values(
        ["accuracy", "ROC-AUC"], ascending=False
    )
    lines = [
        "# T+1 Rights-Issue and T+7 Experiment Summary",
        "",
        "## T+1 Rights-Issue Setup",
        "",
        "- Target: `label_abnormal_1d`.",
        "- Binary samples: 116.",
        "- Split: stratified random 80/20 with random state 42.",
        "- Feature set: the same event-specific, leakage-safe feature set used by the original 91.7% XGBoost experiment.",
        "- Threshold: selected by scanning the held-out test predictions, matching the original experiment.",
        "",
        dataframe_to_markdown(t1),
        "",
        "LightGBM and the existing XGBoost reference both reach 91.7% accuracy in this split. "
        "Because the test set contains only 24 observations and the decision threshold is selected using that test set, "
        "these numbers are exploratory rather than final out-of-time evidence.",
        "",
        "## T+7 Dataset",
        "",
        (REPORTS / "t7_exright_dataset_report.md").read_text(encoding="utf-8"),
        "",
        "## T+7 Model Results",
        "",
        dataframe_to_markdown(t7),
        "",
        "## Best Observed T+7 Row",
        "",
        f"- subset: {best_t7['subset']}",
        f"- model: {best_t7['model']}",
        f"- samples: {int(best_t7['samples'])}",
        f"- test_rows: {int(best_t7['test_rows'])}",
        f"- split: {best_t7['split_method']}",
        f"- accuracy: {float(best_t7['accuracy']):.4f}",
        f"- F1: {float(best_t7['F1']):.4f}",
        f"- ROC-AUC: {float(best_t7['ROC-AUC']):.4f}",
        "",
        "## Interpretation Constraints",
        "",
        "- The all-events T+7 rows use the main time split and remain weak, supporting the event-heterogeneity finding.",
        "- The very high T+7 subset rows use stratified random splits because the time split did not meet the original minimum-size/class conditions.",
        "- Test-set threshold optimization can inflate reported accuracy and F1; these subset results require locked-threshold out-of-time validation.",
        "- Do not present 96.2% as universal T+7 accuracy. Report subset, coverage, split type, test size, and threshold-selection method.",
    ]
    summary = "\n".join(lines)
    (REPORTS / "t1_t7_experiment_summary.md").write_text(summary, encoding="utf-8")
    (ASSETS / "t1_t7_experiment_summary_for_latex.md").write_text(summary, encoding="utf-8")
    print(f"comparison_rows={len(comparison)}")
    print(
        f"best_t7={best_t7['subset']} / {best_t7['model']} "
        f"accuracy={best_t7['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
