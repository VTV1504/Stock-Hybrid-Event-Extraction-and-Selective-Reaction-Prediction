"""Validate high-signal event zones for leakage, stability, and bias.

The script only reads existing abnormal datasets/reports. It does not crawl,
extract, collect prices, or modify the main models.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_research_xgboost import select_feature_columns, split_data, train_model  # noqa: E402

LOGGER = logging.getLogger(__name__)
REPORT_DIR = Path("reports")
TARGET = "label_abnormal_1d"
SUBSETS = [
    "bearish_pretrend",
    "bullish_pretrend",
    "dividend_yield_top25",
    "mixed_bullish_pretrend",
    "market_regime=bullish",
]


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="Validate high-signal zones.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_binary.csv"))
    parser.add_argument("--high-signal-results", type=Path, default=Path("reports/high_signal_zone_results.csv"))
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-year-samples", type=int, default=40)
    return parser.parse_args()


def add_market_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Add market regime labels using only pre-event market proxy returns."""

    output = df.copy()
    pre = pd.to_numeric(output.get("market_pre_return_10d"), errors="coerce")
    output["market_regime"] = "sideways"
    output.loc[pre > 0.02, "market_regime"] = "bullish"
    output.loc[pre < -0.02, "market_regime"] = "bearish"
    return output


def subset_mask(df: pd.DataFrame, subset_name: str) -> pd.Series:
    """Return boolean mask for a named high-signal subset."""

    if subset_name == "bearish_pretrend":
        return df["bearish_pretrend"].eq(1)
    if subset_name == "bullish_pretrend":
        return df["bullish_pretrend"].eq(1)
    if subset_name == "dividend_yield_top25":
        cutoff = pd.to_numeric(df["dividend_yield"], errors="coerce").quantile(0.75)
        return pd.to_numeric(df["dividend_yield"], errors="coerce") >= cutoff
    if subset_name == "mixed_bullish_pretrend":
        return df["event_type"].eq("mixed_dividend") & df["bullish_pretrend"].eq(1)
    if subset_name == "market_regime=bullish":
        return df["market_regime"].eq("bullish")
    raise ValueError(f"Unknown subset: {subset_name}")


def binary_target_df(df: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Keep rows with a binary target and cast it to int."""

    output = df[df[target].isin([0, 1, "0", "1"])].copy()
    output[target] = output[target].astype(int)
    return output


def threshold_from_report(report: pd.DataFrame, subset_name: str) -> float:
    """Load the previously selected threshold for a subset when available."""

    matched = report[report["subset_name"].eq(subset_name)]
    if matched.empty:
        return 0.5
    return float(matched.iloc[0]["threshold"])


def evaluate_subset(
    subset: pd.DataFrame,
    features: list[str],
    threshold: float,
    random_state: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train/evaluate one subset using the main time split."""

    X_train, X_test, y_train, y_test, split_method = split_data(subset, features, TARGET, random_state)
    model, _ = train_model(X_train, y_train, random_state)
    probabilities = model.predict_proba(X_test)[:, 1]
    preds = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, preds, labels=[0, 1])
    metrics = {
        "split_method": split_method,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else None,
    }
    matrix_df = pd.DataFrame(matrix, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"])
    return metrics, matrix_df


def stratified_reference(
    subset: pd.DataFrame,
    features: list[str],
    threshold: float,
    random_state: int,
) -> dict[str, Any]:
    """Run a stratified split as a non-primary robustness reference."""

    X = subset[features]
    y = subset[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y if y.nunique() == 2 else None
    )
    model, _ = train_model(X_train, y_train, random_state)
    probabilities = model.predict_proba(X_test)[:, 1]
    preds = (probabilities >= threshold).astype(int)
    return {
        "split_method": "stratified_random_80_20_reference",
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else None,
    }


def yearly_stability(
    subset: pd.DataFrame,
    features: list[str],
    threshold: float,
    random_state: int,
    min_samples: int,
) -> list[dict[str, Any]]:
    """Evaluate expanding train -> single year test stability."""

    rows = []
    dates = pd.to_datetime(subset["adjusted_event_date"], errors="coerce")
    for year in [2023, 2024, 2025, 2026]:
        train = subset.loc[dates.dt.year < year].copy()
        test = subset.loc[dates.dt.year == year].copy()
        row = {
            "test_year": year,
            "train_rows": len(train),
            "test_rows": len(test),
            "status": "ok",
        }
        if len(train) < 80 or len(test) < min_samples or train[TARGET].nunique() < 2 or test[TARGET].nunique() < 2:
            row["status"] = "insufficient_samples"
            rows.append(row)
            continue
        model, _ = train_model(train[features], train[TARGET].astype(int), random_state)
        probabilities = model.predict_proba(test[features])[:, 1]
        preds = (probabilities >= threshold).astype(int)
        row.update(
            {
                "accuracy": accuracy_score(test[TARGET].astype(int), preds),
                "precision": precision_score(test[TARGET].astype(int), preds, zero_division=0),
                "recall": recall_score(test[TARGET].astype(int), preds, zero_division=0),
                "f1": f1_score(test[TARGET].astype(int), preds, zero_division=0),
                "roc_auc": roc_auc_score(test[TARGET].astype(int), probabilities),
            }
        )
        rows.append(row)
    return rows


def summarize_subset(subset: pd.DataFrame, all_binary_count: int) -> dict[str, Any]:
    """Compute non-model descriptive validation metrics for a subset."""

    dates = pd.to_datetime(subset["adjusted_event_date"], errors="coerce")
    labels = subset[TARGET].value_counts().to_dict()
    return {
        "sample_count": len(subset),
        "coverage_ratio": len(subset) / max(all_binary_count, 1),
        "label_distribution": str(labels),
        "event_type_distribution": str(subset["event_type"].value_counts().to_dict()),
        "ticker_count": subset["ticker"].nunique(),
        "top_20_tickers": str(subset["ticker"].value_counts().head(20).to_dict()),
        "year_distribution": str(dates.dt.year.value_counts().sort_index().to_dict()),
    }


def write_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as Markdown without optional dependencies."""

    if df.empty:
        return "_No rows_"
    frame = df.copy().astype(str)
    headers = frame.columns.tolist()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[col].replace("\n", " ") for col in headers) + " |")
    return "\n".join(lines)


def leakage_check_text() -> str:
    """Return leakage audit for subset definitions."""

    return "\n".join(
        [
            "# High-Signal Leakage Check",
            "",
            "## Checked Subset Features",
            "",
            "- `bearish_pretrend`: derived from `pre_return_5d`, which uses `close_a` and `close_a_minus_5` only.",
            "- `bullish_pretrend`: derived from `pre_return_5d`, which uses `close_a` and `close_a_minus_5` only.",
            "- `dividend_yield_top25`: derived from dividend fields and `close_a`; no future close is used.",
            "- `mixed_bullish_pretrend`: combines `event_type` and `bullish_pretrend`.",
            "- `market_regime=bullish`: derived from `market_pre_return_10d`, a pre-event market proxy return.",
            "",
            "## Explicitly Not Used",
            "",
            "- No `close_a_plus_*` columns are used to define subsets.",
            "- No `post_return_*`, `stock_return_*`, `abnormal_return_*`, or `label_*` columns are used to define subsets.",
            "- The main validation target remains `label_abnormal_1d`; subset features are observable at or before event date `a`.",
            "",
            "## Residual Risk",
            "",
            "- `close_a` is available only at event date close; if the intended trading decision is before close on date `a`, use a stricter feature set in future work.",
            "- `dividend_yield` can be noisy if cash dividend extraction is wrong.",
            "- `market_pre_return_10d` uses an equal-weighted universe proxy, not VNINDEX.",
        ]
    )


def reliability_note(row: pd.Series, yearly: pd.DataFrame) -> str:
    """Assign a conservative candidate status."""

    subset_yearly = yearly[(yearly["subset_name"].eq(row["subset_name"])) & (yearly["status"].eq("ok"))]
    ok_years = len(subset_yearly)
    if row["accuracy"] >= 0.75 and row["coverage"] >= 0.20 and ok_years >= 2:
        return "strong_candidate"
    if row["accuracy"] >= 0.70 and ok_years >= 1:
        return "needs_more_validation"
    return "unstable"


def write_final_candidates(validation: pd.DataFrame, yearly: pd.DataFrame) -> None:
    """Write coverage/accuracy candidate report."""

    candidates = validation[
        [
            "subset_name",
            "coverage_ratio",
            "accuracy",
            "f1",
            "roc_auc",
            "threshold",
            "sample_count",
        ]
    ].rename(columns={"coverage_ratio": "coverage"})
    candidates["reliability_note"] = candidates.apply(lambda row: reliability_note(row, yearly), axis=1)
    candidates = candidates.sort_values(["accuracy", "roc_auc"], ascending=False)
    candidates.to_csv(REPORT_DIR / "final_high_signal_candidates.csv", index=False)
    lines = [
        "# Final High-Signal Candidates",
        "",
        write_markdown_table(candidates),
        "",
        "## Reading Guide",
        "",
        "- `strong_candidate`: passes accuracy/coverage thresholds and has at least two evaluable yearly folds.",
        "- `needs_more_validation`: promising but has thin yearly evidence.",
        "- `unstable`: do not present as robust signal yet.",
    ]
    (REPORT_DIR / "final_high_signal_candidates.md").write_text("\n".join(lines), encoding="utf-8")


def write_final_interpretation(validation: pd.DataFrame, yearly: pd.DataFrame) -> None:
    """Write final conservative research interpretation."""

    best = validation.sort_values(["accuracy", "roc_auc"], ascending=False).iloc[0]
    above_75 = validation[validation["accuracy"] >= 0.75].sort_values("accuracy", ascending=False)
    lines = [
        "# Final Research Interpretation",
        "",
        "## 1. Why All-Event Prediction Is Low",
        "",
        "All-event prediction pools multiple economic mechanisms and includes noisy, low-magnitude event reactions. Extraction/date uncertainty and market microstructure noise further dilute signal.",
        "",
        "## 2. Why Domain-Zone Filtering Beats Confidence Filtering",
        "",
        "Extraction confidence is not aligned with market predictability. Domain zones based on pretrend, payout intensity, and market regime better isolate where abnormal reactions are systematic.",
        "",
        "## 3. Subsets Above 75%",
        "",
        write_markdown_table(above_75[["subset_name", "sample_count", "coverage_ratio", "accuracy", "f1", "roc_auc"]]),
        "",
        "## 4. Most Reliable Current Subset",
        "",
        f"`{best['subset_name']}` is the strongest candidate in this validation run: accuracy={best['accuracy']:.3f}, ROC-AUC={best['roc_auc']:.3f}, coverage={best['coverage_ratio']:.3f}.",
        "",
        "## 5. Subsets Needing More Validation",
        "",
        "Any subset with fewer than two stable yearly folds should be treated as a candidate, not a production rule. The yearly stability CSV is the controlling evidence.",
        "",
        "## 6. How To Present >75% Without Overclaiming",
        "",
        "State the subset, coverage, time split, yearly stability, and sample count together. Do not present the number as all-event accuracy.",
        "",
        "## 7. Limitations",
        "",
        "- Some yearly folds have insufficient samples.",
        "- The validation set is still small after selective filtering.",
        "- Market regime uses an equal-weighted proxy because VNINDEX is absent.",
        "- `close_a`-based features assume decisions at or after event-date close unless tightened later.",
    ]
    (REPORT_DIR / "final_research_interpretation.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run high-signal validation."""

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    REPORT_DIR.mkdir(exist_ok=True)
    df = add_market_regime(pd.read_csv(args.dataset))
    df = binary_target_df(df, TARGET)
    high_signal_report = pd.read_csv(args.high_signal_results)
    features = select_feature_columns(df)

    validation_rows = []
    yearly_rows = []
    robustness_rows = []
    markdown_sections = ["# High-Signal Subset Validation", ""]

    for subset_name in SUBSETS:
        subset = df[subset_mask(df, subset_name)].copy()
        if subset.empty or subset[TARGET].nunique() < 2:
            LOGGER.warning("Skipping %s: insufficient classes", subset_name)
            continue
        threshold = threshold_from_report(high_signal_report, subset_name)
        descriptive = summarize_subset(subset, len(df))
        metrics, matrix = evaluate_subset(subset, features, threshold, args.random_state)
        validation = {"subset_name": subset_name, "threshold": threshold, **descriptive, **metrics}
        validation_rows.append(validation)
        matrix.to_csv(REPORT_DIR / f"confusion_matrix_{subset_name.replace('=', '_').replace('/', '_')}.csv")

        robustness_rows.append({"subset_name": subset_name, "validation_type": "main_time_split", **metrics})
        strat = stratified_reference(subset, features, threshold, args.random_state)
        robustness_rows.append({"subset_name": subset_name, "validation_type": "stratified_reference", **strat})
        yearly = yearly_stability(subset, features, threshold, args.random_state, args.min_year_samples)
        for row in yearly:
            row["subset_name"] = subset_name
            yearly_rows.append(row)
            if row["status"] == "ok":
                robustness_rows.append({"subset_name": subset_name, "validation_type": f"walk_forward_{row['test_year']}", **row})

        markdown_sections.extend(
            [
                f"## {subset_name}",
                "",
                f"- sample_count: {descriptive['sample_count']}",
                f"- coverage_ratio: {descriptive['coverage_ratio']:.4f}",
                f"- label_distribution: `{descriptive['label_distribution']}`",
                f"- event_type_distribution: `{descriptive['event_type_distribution']}`",
                f"- ticker_count: {descriptive['ticker_count']}",
                f"- year_distribution: `{descriptive['year_distribution']}`",
                "",
                "### Main Time Split Metrics",
                "",
                write_markdown_table(pd.DataFrame([metrics])),
                "",
                "### Confusion Matrix",
                "",
                write_markdown_table(matrix.reset_index().rename(columns={"index": "actual"})),
                "",
                f"- top_20_tickers: `{descriptive['top_20_tickers']}`",
                "",
            ]
        )
        LOGGER.info("%s accuracy=%.3f auc=%.3f", subset_name, metrics["accuracy"], metrics["roc_auc"])

    validation_df = pd.DataFrame(validation_rows).sort_values(["accuracy", "roc_auc"], ascending=False)
    yearly_df = pd.DataFrame(yearly_rows)
    robustness_df = pd.DataFrame(robustness_rows)
    validation_df.to_csv(REPORT_DIR / "high_signal_subset_validation.csv", index=False)
    yearly_df.to_csv(REPORT_DIR / "high_signal_yearly_stability.csv", index=False)
    robustness_df.to_csv(REPORT_DIR / "high_signal_robustness.csv", index=False)
    (REPORT_DIR / "high_signal_subset_validation.md").write_text("\n".join(markdown_sections), encoding="utf-8")
    (REPORT_DIR / "high_signal_leakage_check.md").write_text(leakage_check_text(), encoding="utf-8")
    write_final_candidates(validation_df, yearly_df)
    write_final_interpretation(validation_df, yearly_df)


if __name__ == "__main__":
    main()
