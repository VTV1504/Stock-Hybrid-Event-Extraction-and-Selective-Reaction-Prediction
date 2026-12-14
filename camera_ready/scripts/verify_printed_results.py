"""Check camera-ready numerical tables against existing controlling artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "camera_ready"
EXP = ROOT / "reports/experiments/revision-v1-clean-20260826-r2"
NAMES = {"Majority": "majority_class", "Event prior": "event_prior",
         "Logistic Regression": "logistic_regression", "Random Forest": "random_forest",
         "XGBoost": "xgboost", "RF": "random_forest", "XGB": "xgboost"}


def table_rows(source: str, label: str) -> list[list[str]]:
    """Extract simple, ampersand-separated data rows from a named LaTeX table."""
    section = source.split("\\label{" + label + "}")[1].split("\\end{tabular}")[0]
    rows = []
    for line in section.splitlines():
        if "&" not in line or not line.rstrip().endswith("\\\\"):
            continue
        cells = [re.sub(r"\\textbf\{([^}]+)\}", r"\1", cell.strip())
                 for cell in line.rstrip("\\ ").split("&")]
        if re.fullmatch(r"\d+", cells[-1]) or re.fullmatch(r"\.\d+", cells[-1]):
            rows.append(cells)
    return rows


def main() -> None:
    """Verify eight tables and the two reported clustered intervals."""
    main_tex = (OUT / "paper_camera_ready.tex").read_text(encoding="utf-8")
    supp_tex = (OUT / "supplementary_material.tex").read_text(encoding="utf-8")
    metrics = pd.read_csv(EXP / "revision_model_metrics.csv").set_index(["horizon", "model"])
    majority = pd.read_csv(ROOT / "reports/results/baseline/revision-v1-clean-20260826-r2_majority_correction.csv").set_index("horizon")
    t7 = pd.read_csv(ROOT / "reports/experiments/revision-v1-1-posthoc-t7-20260827/revision_model_metrics.csv").set_index("model")
    checks: list[dict] = []

    def check(table: str, row: str, column: str, printed: str, expected: float) -> None:
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        checks.append({"table": table, "row": row, "column": column, "printed": printed,
                       "artifact_value": expected, "pass": abs(float(printed) - expected) <= tolerance})

    pooled_columns = ["n", "positive_prevalence", "accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc"]
    for cells in table_rows(main_tex, "tab:main"):
        horizon, model = int(cells[0]), NAMES[cells[1]]
        row = majority.loc[horizon] if model == "majority_class" else metrics.loc[(horizon, model)]
        for column, printed in zip(pooled_columns, cells[2:]):
            expected = row[column if model == "majority_class" else "final_" + column]
            check("main_I", f"{horizon}/{model}", column, printed, expected)
    selective_columns = ["selective_coverage", "selective_selected_n", "selective_selective_accuracy", "selective_roc_auc", "aurc"]
    for cells in table_rows(main_tex, "tab:selective"):
        row = metrics.loc[(int(cells[0]), NAMES[cells[1]])]
        for column, printed in zip(selective_columns, cells[2:]):
            check("main_II", "/".join(cells[:2]), column, printed, row[column])
    neutral = pd.read_csv(ROOT / "reports/results/sensitivity/neutral_zone_sensitivity.csv")
    for cells in table_rows(main_tex, "tab:neutral"):
        threshold = float(cells[0].replace("\\%", "")) / 100
        row = neutral[np.isclose(neutral.neutral_zone, threshold)].iloc[0]
        for column, printed in zip(pooled_columns[:-1], cells[1:]):
            check("main_III", str(threshold), column, printed, row[column])
    rolling = pd.read_csv(ROOT / "reports/results/temporal/rolling_origin_tplus3.csv").set_index("test_year")
    for cells in table_rows(main_tex, "tab:rolling"):
        row = rolling.loc[int(cells[0])]
        for column, printed in zip([*pooled_columns[:-1], "calibrated_ece"], cells[1:]):
            check("main_IV", cells[0], column, printed, row[column])
    for cells in table_rows(supp_tex, "tab:t7-pooled"):
        row = t7.loc[NAMES[cells[0]]]
        for column, printed in zip([c for c in pooled_columns if c != "positive_prevalence"], cells[1:]):
            check("supp_I", cells[0], column, printed, row["final_" + column])
    for cells in table_rows(supp_tex, "tab:t7-selective"):
        row = t7.loc[NAMES[cells[0]]]
        columns = [*selective_columns[:3], "selective_f1", *selective_columns[3:]]
        for column, printed in zip(columns, cells[1:]):
            check("supp_II", cells[0], column, printed, row[column])
    splits = pd.read_csv(OUT / "audit/split_class_counts.csv").query("horizon == 1").set_index("partition")
    partitions = ["train", "calibration_fit", "calibration_policy", "final_test"]
    for cells, partition in zip(table_rows(supp_tex, "tab:t1-counts"), partitions):
        for column, printed in zip(["n", "negative", "positive"], cells[1:]):
            check("supp_III", partition, column, printed, splits.loc[partition, column])
    publication = pd.read_csv(OUT / "v2/publication_time_sensitivity.csv")
    masks = {"Frozen all": "frozen_all", "Not after": "on_or_before_date_proxy",
             "Before": "strict_before_date_proxy"}
    for cells in table_rows(supp_tex, "tab:publication"):
        row = publication[(publication.horizon == 3) & (publication.model == NAMES[cells[0]])
                          & (publication["mask"] == masks[cells[1]])].iloc[0]
        for column, printed in zip(["n", "positive_prevalence", "balanced_accuracy", "roc_auc", "pr_auc"], cells[2:]):
            check("supp_IV", "/".join(cells[:2]), column, printed, row[column])
    intervals = pd.read_csv(EXP / "confidence_intervals_all.csv")
    for model, metric, values in [("random_forest", "balanced_accuracy", ["0.5065", "0.6958"]),
                                  ("xgboost", "pr_auc", ["0.3227", "0.6842"])]:
        row = intervals[(intervals.model == model) & (intervals.horizon == 3) & (intervals.metric == metric)].iloc[0]
        for field, printed in zip(["ci_lower_95", "ci_upper_95"], values):
            assert printed in main_tex
            check("T3_CI", model + "/" + metric, field, printed, row[field])
    result = pd.DataFrame(checks)
    result.to_csv(OUT / "audit/all_printed_numeric_checks.csv", index=False)
    assert len(result) == 280, f"Unexpected count: {len(result)}"
    assert result["pass"].all(), result.loc[~result["pass"]].to_string(index=False)
    summary = {"numeric_cells_and_CI_endpoints": len(result), "all_pass": True,
               "per_table": result.groupby("table").size().to_dict()}
    (OUT / "audit/printed_result_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
