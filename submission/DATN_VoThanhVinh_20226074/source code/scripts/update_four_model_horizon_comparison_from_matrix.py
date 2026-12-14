"""Regenerate the four-model horizon comparison report from the full matrix."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REPORT = Path("reports/four_model_horizon_comparison.md")
MATRIX = Path("reports/horizon_split_model_matrix.csv")
BEST = Path("reports/horizon_split_best_models.csv")
COMPLETENESS = Path("reports/horizon_split_completeness_matrix.csv")


def pct(value: object) -> str:
    """Format a metric as a percentage."""

    if pd.isna(value):
        return "-"
    return f"{float(value) * 100:.1f}%"


def fmt_threshold(value: object) -> str:
    """Format threshold values."""

    if pd.isna(value):
        return "-"
    return f"{float(value):.2f}"


def compact_table(df: pd.DataFrame, columns: list[str]) -> str:
    """Render a compact markdown table."""

    if df.empty:
        return "_No rows._"
    table = df.loc[:, columns].copy()
    metric_cols = ["accuracy", "precision", "recall", "F1", "ROC-AUC", "coverage"]
    for col in metric_cols:
        if col in table.columns:
            table[col] = table[col].map(pct)
    if "best_threshold" in table.columns:
        table["best_threshold"] = table["best_threshold"].map(fmt_threshold)
    table = table.fillna("-").astype(str)
    lines = [
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join("---" for _ in table.columns) + " |",
    ]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(row[col] for col in table.columns) + " |")
    return "\n".join(lines)


def best_rows(best: pd.DataFrame, split_kind: str) -> pd.DataFrame:
    """Return best-model rows for one split kind."""

    order_horizon = {"T+1": 1, "T+3": 3, "T+7": 7, "T+10": 10}
    order_subset = {
        "all_events_full": 0,
        "cash_dividend": 1,
        "rights_issue": 2,
        "mixed_event_bearish_pretrend": 3,
        "bearish_pretrend": 4,
    }
    rows = best[best["split_kind"].eq(split_kind)].copy()
    rows["_h"] = rows["horizon"].map(order_horizon)
    rows["_s"] = rows["subset"].map(order_subset)
    return rows.sort_values(["_h", "_s"]).drop(columns=["_h", "_s"])


def all_event_models(matrix: pd.DataFrame) -> pd.DataFrame:
    """Return all-event rows across all horizons and splits."""

    rows = matrix[matrix["subset"].eq("all_events_full")].copy()
    rows["_h"] = rows["horizon"].map({"T+1": 1, "T+3": 3, "T+7": 7, "T+10": 10})
    rows["_split"] = rows["split_kind"].map({"time": 0, "random": 1})
    rows["_m"] = rows["model"].map(
        {"Logistic Regression": 0, "Random Forest": 1, "LightGBM": 2, "XGBoost": 3}
    )
    return rows.sort_values(["_h", "_split", "_m"]).drop(columns=["_h", "_split", "_m"])


def top_random_rows(best: pd.DataFrame) -> pd.DataFrame:
    """Return strongest random-split subset rows with small-sample caveat."""

    rows = best[best["split_kind"].eq("random") & ~best["subset"].eq("all_events_full")].copy()
    return rows.sort_values(["accuracy", "ROC-AUC"], ascending=False).head(10)


def main() -> None:
    """Write the updated comparison report."""

    matrix = pd.read_csv(MATRIX)
    best = pd.read_csv(BEST)
    completeness = pd.read_csv(COMPLETENESS)

    total_cells = completeness.shape[0]
    complete_cells = int((completeness["trained_models"] == 4).sum())
    total_runs = len(matrix)
    trained_runs = int(matrix["status"].eq("trained").sum())

    all_event_time = matrix[
        matrix["subset"].eq("all_events_full") & matrix["split_kind"].eq("time")
    ].copy()
    all_event_random = matrix[
        matrix["subset"].eq("all_events_full") & matrix["split_kind"].eq("random")
    ].copy()

    source_files = [
        "- `reports/horizon_split_model_matrix.csv`",
        "- `reports/horizon_split_best_models.csv`",
        "- `reports/horizon_split_completeness_matrix.csv`",
        "- `data/processed/ml_dataset_abnormal_full.csv`",
        "- `data/processed/ml_dataset_T7_exright_binary.csv`",
        "- `data/processed/ml_dataset_T10_exright_binary.csv`",
    ]

    lines = [
        "# Four-Model Comparison Across T+1, T+3, T+7, and T+10 Horizons",
        "",
        "## 1. Purpose and Scope",
        "",
        "This report consolidates the completed comparison of Logistic Regression, Random Forest, LightGBM, and XGBoost across four post-event horizons: T+1, T+3, T+7, and T+10. Each horizon is anchored at the validated and trading-day-adjusted ex-right date. The report now uses the full experiment matrix covering all tracked event groups under both time-based and stratified-random splits.",
        "",
        "No news crawler, event extractor, LLM call, price collector, event-window rebuild, or feature rebuild was run for this update. The experiments only read the existing processed modeling datasets.",
        "",
        "## 2. Experimental Matrix Coverage",
        "",
        f"The completed matrix contains {total_runs} model rows, of which {trained_runs} were trained successfully. At the design-cell level, {complete_cells}/{total_cells} horizon-subset-split cells have all four models trained.",
        "",
        "The evaluated subsets are:",
        "",
        "- `all_events_full`",
        "- `cash_dividend`",
        "- `rights_issue`",
        "- `mixed_event_bearish_pretrend`",
        "- `bearish_pretrend`",
        "",
        "The two split strategies are:",
        "",
        "- `time`: train on events before 2025-01-01 and test on events from 2025-01-01 onward.",
        "- `random`: stratified random 80/20 split with random state 42.",
        "",
        "Time split is the primary evidence for out-of-time generalization. Random split is included as a reference for subset separability, but it mixes years between train and test and can overstate deployable performance.",
        "",
        "All experiments use a threshold scan on held-out predictions to maximize F1. This is consistent across the matrix but should be interpreted as an exploratory decision-boundary estimate rather than a locked production threshold.",
        "",
        "## 3. Basic Concepts",
        "",
        "T denotes the adjusted ex-right trading date. T+1, T+3, T+7, and T+10 denote the first, third, seventh, and tenth trading sessions after T, not calendar-day offsets.",
        "",
        "For a horizon `h`, stock return and abnormal return are defined as:",
        "",
        "`stock_return_h = close[T+h] / close[T] - 1`",
        "",
        "`abnormal_return_h = stock_return_h - market_return_h`",
        "",
        "A 1% neutral zone is applied. Samples with abnormal return between -1% and +1% are excluded from binary training for that horizon.",
        "",
        "Future close prices, post-event returns, abnormal returns, and label columns are excluded from input features. They are used only to construct targets and evaluation statistics.",
        "",
        "## 4. All-Event Results",
        "",
        "The all-event rows are the broadest and most conservative benchmark because they pool heterogeneous event types and regimes.",
        "",
        "### 4.1 All-event time split",
        "",
        compact_table(
            all_event_time,
            [
                "horizon",
                "model",
                "samples",
                "train_rows",
                "test_rows",
                "best_threshold",
                "accuracy",
                "precision",
                "recall",
                "F1",
                "ROC-AUC",
            ],
        ),
        "",
        "### 4.2 All-event random split",
        "",
        compact_table(
            all_event_random,
            [
                "horizon",
                "model",
                "samples",
                "train_rows",
                "test_rows",
                "best_threshold",
                "accuracy",
                "precision",
                "recall",
                "F1",
                "ROC-AUC",
            ],
        ),
        "",
        "### 4.3 All-event interpretation",
        "",
        "Under time split, all-event performance remains moderate. This is the most important pooled benchmark because it tests future-period generalization. The results support the earlier conclusion that corporate-action reactions are heterogeneous and that a universal all-event classifier is difficult.",
        "",
        "Under random split, all-event performance becomes much higher, especially for LightGBM and XGBoost. This gap is a warning sign rather than a direct performance claim: when years are mixed, repeated issuer patterns, similar event templates, and non-stationary market regimes can make the classification task easier. Therefore, random-split all-event rows should be treated as separability diagnostics, not deployment estimates.",
        "",
        "## 5. Best Model Per Horizon, Subset, and Split",
        "",
        "### 5.1 Time-split best rows",
        "",
        compact_table(
            best_rows(best, "time"),
            [
                "horizon",
                "subset",
                "model",
                "samples",
                "train_rows",
                "test_rows",
                "best_threshold",
                "accuracy",
                "precision",
                "recall",
                "F1",
                "ROC-AUC",
            ],
        ),
        "",
        "### 5.2 Random-split best rows",
        "",
        compact_table(
            best_rows(best, "random"),
            [
                "horizon",
                "subset",
                "model",
                "samples",
                "train_rows",
                "test_rows",
                "best_threshold",
                "accuracy",
                "precision",
                "recall",
                "F1",
                "ROC-AUC",
            ],
        ),
        "",
        "## 6. Strongest Random-Split Subset Signals",
        "",
        "The following rows are the strongest subset signals under stratified random split. They are useful for identifying candidate high-signal regimes, but they must not be reported as out-of-time accuracy.",
        "",
        compact_table(
            top_random_rows(best),
            [
                "horizon",
                "subset",
                "model",
                "samples",
                "test_rows",
                "best_threshold",
                "accuracy",
                "F1",
                "ROC-AUC",
            ],
        ),
        "",
        "## 7. Short-Term Interpretation: T+1 and T+3",
        "",
        "The short-term horizons show the clearest difference between split strategies. Under time split, the pooled T+1 and T+3 tasks remain moderate, with best all-event accuracy around the low-to-mid 60% range. This suggests that aggregate corporate-action direction prediction is noisy when evaluated on future periods.",
        "",
        "Under random split, several subsets show very high accuracy, including rights-issue, cash-dividend, mixed-event bearish-pretrend, and bearish-pretrend regimes. These results indicate that the feature space contains separable structure, but because the split mixes time periods, the results are best interpreted as high-signal-zone discovery rather than final generalization evidence.",
        "",
        "For T+3 bearish-pretrend, the full matrix confirms that XGBoost reaches strong random-split performance, while time-split results are materially lower. This reinforces the distinction between subset separability and temporal robustness.",
        "",
        "## 8. Medium-Term Interpretation: T+7 and T+10",
        "",
        "For T+7 and T+10, all-event time-split performance remains weak to moderate. In time split, some event-specific groups such as rights issues and mixed-event bearish-pretrend perform better than pooled events, but the strongest values still require careful reading of sample size and test-period composition.",
        "",
        "Random-split T+7 and T+10 subset results are again much stronger. Rights-issue and mixed-event bearish-pretrend subsets frequently produce high accuracy and ROC-AUC. This suggests that event-specific financial structure is meaningful, but further out-of-time validation is needed before treating those results as stable medium-term forecasting performance.",
        "",
        "## 9. Model-Level Interpretation",
        "",
        "Logistic Regression remains competitive in several time-split rows, especially where the event-return relationship is approximately linear after feature engineering. Random Forest often improves in random-split subset tasks, suggesting nonlinear but potentially time-sensitive structure. LightGBM frequently produces the strongest random-split accuracy, especially in pooled or subset separability tests. XGBoost remains an important central model because it performs well in several selected regimes and provides a robust nonlinear reference, but it does not dominate every horizon, subset, or split.",
        "",
        "The updated evidence therefore supports a model-comparison conclusion rather than a single-model dominance claim. The thesis should emphasize that the predictive signal depends on the event type, horizon, market context, and validation design.",
        "",
        "## 10. Recommended Thesis Interpretation",
        "",
        "1. Use time-split rows as the primary evidence for out-of-time generalization.",
        "2. Use random-split rows to identify high-signal zones and feature-space separability.",
        "3. Do not claim that high random-split accuracy transfers directly to future periods.",
        "4. Report sample count, test count, split type, and threshold selection method whenever presenting high subset accuracy.",
        "5. Frame the final system as selective event prediction rather than universal event prediction.",
        "",
        "The main conclusion remains: predictive signal is not uniformly distributed across all corporate actions. It is concentrated in specific event-market regimes, and the model should be evaluated and deployed selectively.",
        "",
        "## 11. Source Files",
        "",
        *source_files,
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
