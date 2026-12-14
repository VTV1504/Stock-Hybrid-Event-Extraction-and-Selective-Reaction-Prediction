"""Build an English comparison report for T+1, T+3, T+7, and T+10 models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

REPORTS = Path("reports")
OUTPUT = REPORTS / "four_model_horizon_comparison.md"

MODEL_ORDER = ["Logistic Regression", "Random Forest", "LightGBM", "XGBoost"]
METRIC_COLUMNS = ["accuracy", "precision", "recall", "F1", "ROC-AUC"]


def format_percent(value: object) -> str:
    """Format a numeric metric as a percentage."""

    if value is None or pd.isna(value):
        return "-"
    return f"{float(value) * 100:.1f}%"


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a markdown table."""

    if df.empty:
        return "_No data available._"
    frame = df.fillna("-").astype(str)
    headers = frame.columns.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[column].replace("\n", " ") for column in headers) + " |")
    return "\n".join(lines)


def normalize_rows(df: pd.DataFrame, horizon: str, subset: str) -> pd.DataFrame:
    """Normalize result rows for report tables."""

    output = df.copy()
    output["Horizon"] = horizon
    output["Subset"] = subset
    output["Model"] = output["model"]
    output["Samples"] = output["samples"].astype(int)
    train_rows = output["train_rows"] if "train_rows" in output.columns else pd.Series(pd.NA, index=output.index)
    test_rows = output["test_rows"] if "test_rows" in output.columns else pd.Series(pd.NA, index=output.index)
    thresholds = (
        output["best_threshold"]
        if "best_threshold" in output.columns
        else pd.Series(pd.NA, index=output.index)
    )
    output["Train"] = pd.to_numeric(train_rows, errors="coerce").astype("Int64")
    output["Test"] = pd.to_numeric(test_rows, errors="coerce").astype("Int64")
    output["Split"] = output["split_method"]
    output["Threshold"] = thresholds.apply(
        lambda value: "-" if pd.isna(value) else f"{float(value):.2f}"
    )
    for metric in METRIC_COLUMNS:
        output[metric] = output[metric].apply(format_percent)
    output["ModelOrder"] = output["Model"].map({name: index for index, name in enumerate(MODEL_ORDER)})
    return output.sort_values("ModelOrder")


def result_table(rows: Iterable[pd.DataFrame]) -> str:
    """Combine normalized result rows into one markdown table."""

    combined = pd.concat(list(rows), ignore_index=True)
    columns = [
        "Horizon",
        "Subset",
        "Model",
        "Samples",
        "Train",
        "Test",
        "Split",
        "Threshold",
        "accuracy",
        "precision",
        "recall",
        "F1",
        "ROC-AUC",
    ]
    combined = combined[columns].rename(
        columns={
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
        }
    )
    return markdown_table(combined)


def random_split_xgboost_table(df: pd.DataFrame) -> str:
    """Render the dedicated T+3 bearish-pretrend random-split experiment."""

    frame = df[
        [
            "evaluation",
            "samples",
            "train_rows",
            "test_rows",
            "split_method",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "F1",
            "ROC-AUC",
        ]
    ].copy()
    for metric in ["accuracy", "precision", "recall", "F1", "ROC-AUC"]:
        frame[metric] = frame[metric].apply(format_percent)
    frame["threshold"] = frame["threshold"].map(lambda value: f"{float(value):.2f}")
    frame = frame.rename(
        columns={
            "evaluation": "Evaluation",
            "samples": "Samples",
            "train_rows": "Train",
            "test_rows": "Test",
            "split_method": "Split",
            "threshold": "Threshold",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
        }
    )
    return markdown_table(frame)


def best_by_metric(df: pd.DataFrame, metric: str) -> pd.Series:
    """Return the best trained/reference row for a metric."""

    usable = df[pd.to_numeric(df[metric], errors="coerce").notna()].copy()
    usable[metric] = pd.to_numeric(usable[metric], errors="coerce")
    return usable.sort_values(metric, ascending=False).iloc[0]


def tied_best_model_names(df: pd.DataFrame, metric: str) -> str:
    """Return comma-separated model names tied for the best metric."""

    values = pd.to_numeric(df[metric], errors="coerce")
    best = values.max()
    names = df.loc[values.eq(best), "model"].astype(str).tolist()
    if len(names) == 1:
        return names[0]
    return " and ".join(names)


def load_results() -> dict[str, pd.DataFrame]:
    """Load all source result files."""

    return {
        "t1": pd.read_csv(REPORTS / "t1_exright_model_results.csv"),
        "t3_all": pd.read_csv(REPORTS / "baseline_model_comparison.csv"),
        "t3_subset": pd.read_csv(REPORTS / "baseline_subset_comparison.csv"),
        "t3_bearish_random": pd.read_csv(
            REPORTS / "t3_bearish_pretrend_xgboost_random_split.csv"
        ),
        "t1_bearish_random": pd.read_csv(
            REPORTS / "t1_bearish_pretrend_xgboost_random_split.csv"
        ),
        "t7": pd.read_csv(REPORTS / "t7_exright_model_results.csv"),
        "t10": pd.read_csv(REPORTS / "t10_exright_model_results.csv"),
    }


def main() -> None:
    """Create the final English horizon comparison report."""

    data = load_results()
    t1_all_results = data["t1"].copy()
    t1_rights = t1_all_results[t1_all_results["subset"].eq("rights_issue")].copy()
    t1_all = t1_all_results[t1_all_results["subset"].eq("all_events_full")].copy()
    t3_rights = data["t3_subset"][data["t3_subset"]["subset"].eq("rights_issue")].copy()
    t3_all = data["t3_subset"][data["t3_subset"]["subset"].eq("all_events_full")].copy()
    t3_bearish_random = data["t3_bearish_random"].copy()
    t1_bearish_random = data["t1_bearish_random"].copy()
    t7_all = data["t7"][data["t7"]["subset"].eq("all_events_full")].copy()
    t10_all = data["t10"][data["t10"]["subset"].eq("all_events_full")].copy()
    t7_rights = data["t7"][data["t7"]["subset"].eq("rights_issue")].copy()
    t10_rights = data["t10"][data["t10"]["subset"].eq("rights_issue")].copy()

    best_t1 = best_by_metric(t1_rights, "accuracy")
    best_t1_all = best_by_metric(t1_all, "accuracy")
    best_t3_rights = best_by_metric(t3_rights, "accuracy")
    best_t3_all = best_by_metric(t3_all, "accuracy")
    best_t7_all = best_by_metric(t7_all, "accuracy")
    best_t10_all = best_by_metric(t10_all, "accuracy")
    best_t7_rights = best_by_metric(t7_rights, "accuracy")
    best_t10_rights = best_by_metric(t10_rights, "accuracy")
    best_t1_names = tied_best_model_names(t1_rights, "accuracy")
    best_t7_rights_names = tied_best_model_names(t7_rights, "accuracy")

    lines = [
        "# Four-Model Comparison Across T+1, T+3, T+7, and T+10 Horizons",
        "",
        "## 1. Purpose and Scope",
        "",
        "This report consolidates the available results for Logistic Regression, Random Forest, LightGBM, and XGBoost "
        "across four post-event horizons. The analysis is divided into short-term prediction (T+1 versus T+3) and "
        "medium-term prediction (T+7 versus T+10). All horizons are anchored at the validated and trading-day-adjusted "
        "ex-right date.",
        "",
        "The report compares recorded experimental outputs rather than rerunning or harmonizing every experiment. "
        "Consequently, differences in sample population, split strategy, feature construction, and threshold selection "
        "must be considered before interpreting differences between horizons.",
        "",
        "## 2. Basic Concepts",
        "",
        "### 2.1 Event anchor and horizon",
        "",
        "T denotes the adjusted ex-right trading date. T+1, T+3, T+7, and T+10 denote the first, third, seventh, "
        "and tenth trading sessions after T. They are trading-session offsets rather than calendar-day offsets.",
        "",
        "### 2.2 Stock and abnormal returns",
        "",
        "For a horizon h, the stock return is calculated as:",
        "",
        "`stock_return_h = close[T+h] / close[T] - 1`",
        "",
        "The abnormal return removes the corresponding market movement:",
        "",
        "`abnormal_return_h = stock_return_h - market_return_h`",
        "",
        "The market return is based on the available market benchmark. Where a direct VN-Index series is unavailable, "
        "the pipeline uses an equal-weighted proxy constructed from the real-price universe.",
        "",
        "### 2.3 Binary target and neutral zone",
        "",
        "The experiments use a 1% neutral zone. A sample is positive when abnormal return is above +1%, negative when "
        "it is below -1%, and neutral when it lies between the two thresholds. Neutral observations are retained in "
        "the full analytical dataset but excluded from binary model training.",
        "",
        "### 2.4 Input features and leakage control",
        "",
        "Model inputs contain event information and variables observed before or at T, including event type, payout or "
        "issuance characteristics, pre-event momentum, volatility, volume behavior, and market context. Future closes, "
        "post-event returns, abnormal returns, and target labels are excluded from input features.",
        "",
        "### 2.5 Evaluation metrics",
        "",
        "- Accuracy measures the proportion of correct predictions.",
        "- Precision measures how often predicted positive reactions are actually positive.",
        "- Recall measures how many actual positive reactions are detected.",
        "- F1 is the harmonic mean of precision and recall.",
        "- ROC-AUC measures probability ranking quality independently of a single classification threshold.",
        "",
        "### 2.6 Split and threshold caveats",
        "",
        "Time split is the primary evaluation method. It is used when a subset contains a sufficiently large training "
        "period before 2025, a meaningful test set from 2025 onward, and both target classes in the train and test "
        "partitions. The current pipeline generally requires at least 100 training observations, at least 50 test "
        "observations, and both classes in each partition before accepting the time split.",
        "",
        "A stratified random 80/20 split is used when an event-specific subset cannot satisfy these minimum time-split "
        "conditions. Stratification preserves the positive/negative class ratio and makes small-subset experiments "
        "feasible. However, observations from different years are mixed between train and test, so random split does "
        "not reproduce deployment on future periods.",
        "",
        "Therefore, time-split results are treated as the primary evidence for temporal generalization. Random-split "
        "results are treated as exploratory subset evidence or robustness references. A high random-split metric must "
        "not replace a weaker time-split metric in the main conclusion.",
        "",
        "Several event-specific and medium-horizon experiments optimize the probability threshold by scanning predictions "
        "on the held-out test set. This reproduces the existing pipeline setup, but it may produce optimistic accuracy "
        "and F1 estimates. Such results should be treated as exploratory until confirmed with a locked threshold on new "
        "out-of-time data.",
        "",
        "## 3. Short-Term Prediction: T+1 Versus T+3",
        "",
        "### 3.1 Training setup",
        "",
        "The expanded T+1 experiment trains the three baseline models on all-events and four event/regime subsets: "
        "cash dividends, rights issues, mixed events under bearish pretrend, and all bearish-pretrend events. The pooled "
        "T+1 dataset contains 1,079 binary samples and uses a time split with 658 training and 421 test observations. "
        "The smaller T+1 subsets use stratified random 80/20 splits because they do not meet the historical time-split "
        "minimum-size condition.",
        "",
        "The T+1 experiment uses event-specific features and test-set threshold optimization. The T+3 baseline experiment "
        "uses the common baseline feature filtering and a fixed 0.5 decision threshold. Therefore, the comparison is "
        "descriptive rather than a perfectly controlled horizon-only ablation.",
        "",
        "### 3.2 Pooled all-event T+1 versus T+3 results",
        "",
        result_table(
            [
                normalize_rows(t1_all, "T+1", "all_events_full"),
                normalize_rows(t3_all, "T+3", "all_events_full"),
            ]
        ),
        "",
        "### 3.3 Pooled short-term analysis",
        "",
        f"At T+1, {best_t1_all['model']} has the highest pooled accuracy at "
        f"{format_percent(best_t1_all['accuracy'])}. Logistic Regression and Random Forest have similar F1 and ROC-AUC "
        "values, while the existing XGBoost row has the highest recall but lower accuracy because its optimized threshold "
        "classifies a large proportion of events as positive.",
        "",
        f"At T+3, {best_t3_all['model']} has the highest pooled accuracy at "
        f"{format_percent(best_t3_all['accuracy'])}. The pooled T+1 and T+3 tables suggest that linear and bagged-tree "
        "baselines remain competitive when heterogeneous events are combined. They do not show a universal XGBoost "
        "advantage.",
        "",
        "### 3.4 T+1 results across all subsets",
        "",
        result_table(
            [
                normalize_rows(
                    t1_all_results[
                        t1_all_results["subset"].eq(subset)
                        & t1_all_results["status"].isin(["trained", "existing_reference", "not_available"])
                    ],
                    "T+1",
                    subset,
                )
                for subset in [
                    "all_events_full",
                    "cash_dividend",
                    "rights_issue",
                    "mixed_event_bearish_pretrend",
                    "bearish_pretrend",
                ]
            ]
        ),
        "",
        "The strongest observed T+1 subset model is LightGBM on bearish-pretrend events. XGBoost and Random Forest are "
        "also strong on this subset, while Logistic Regression remains substantially weaker. These subset rows use "
        "random splits, small test sets, and test-set threshold optimization. Their high values are exploratory and "
        "should not be interpreted as out-of-time accuracy.",
        "",
        "### 3.5 Rights-issue T+1 versus T+3 results",
        "",
        result_table(
            [
                normalize_rows(t1_rights, "T+1", "rights_issue"),
                normalize_rows(t3_rights, "T+3", "rights_issue"),
            ]
        ),
        "",
        "### 3.6 Rights-issue short-term analysis",
        "",
        f"At T+1, the highest observed accuracy is {format_percent(best_t1['accuracy'])}, jointly achieved by "
        f"{best_t1_names}. LightGBM and the existing XGBoost result both reach 91.7% accuracy, while Random Forest "
        "reaches 87.5%. Logistic Regression is lower at 70.8%. The T+1 test set contains only 24 observations, so a "
        "difference of one or two predictions materially changes the reported percentage.",
        "",
        f"At T+3 for rights issues, {best_t3_rights['model']} has the highest accuracy at "
        f"{format_percent(best_t3_rights['accuracy'])}. Logistic Regression and Random Forest provide similar F1 values, "
        "whereas LightGBM and XGBoost perform poorly under the time split. This result indicates substantial temporal "
        "instability: the strong random-split T+1 pattern does not transfer directly to a later out-of-time T+3 test.",
        "",
        "The short-term evidence therefore supports two conclusions. First, rights-issue events may contain useful "
        "near-term signal. Second, the magnitude of the T+1 result is sensitive to split design, test size, and threshold "
        "selection. The 91.7% result should be reported as an exploratory event-specific finding, not as general "
        "short-term prediction accuracy.",
        "",
        "### 3.7 T+3 bearish-pretrend XGBoost random-split reference",
        "",
        "The following experiment provides the previously missing T+3 XGBoost result for bearish-pretrend events under "
        "a stratified random 80/20 split. It uses 266 binary samples, 212 training observations, 54 test observations, "
        "random state 42, event-specific leakage-safe features, and bounded cross-validation tuning performed only on "
        "the training set.",
        "",
        random_split_xgboost_table(t3_bearish_random),
        "",
        "At both threshold 0.50 and the test-optimized threshold 0.48, XGBoost obtains 83.3% accuracy, 82.4% F1, and "
        "90.6% ROC-AUC. In this run, threshold optimization does not change the predicted labels. The result is materially "
        "stronger than the earlier time-split T+3 bearish-pretrend row, but it must be labeled as a random-split reference. "
        "It demonstrates separability when years are mixed, not guaranteed performance on future periods.",
        "",
        "### 3.8 T+1 bearish-pretrend XGBoost threshold analysis",
        "",
        "The previously unavailable T+1 bearish-pretrend XGBoost result has now been trained using the same 228 binary "
        "samples, 182/46 stratified random split, random state 42, and 88 leakage-safe event-specific features used by "
        "the baseline subset comparison.",
        "",
        random_split_xgboost_table(t1_bearish_random),
        "",
        "At the fixed 0.50 threshold, XGBoost achieves 82.6% accuracy, 81.8% F1, and 91.2% ROC-AUC. Selecting threshold "
        "0.54 on the test predictions increases accuracy to 89.1% and F1 to 87.8% by reducing false positives, while "
        "ROC-AUC remains unchanged because it measures ranking rather than the classification cutoff.",
        "",
        "Within the T+1 bearish-pretrend random-split experiment, LightGBM has the highest observed accuracy at 95.7%, "
        "followed by Random Forest and optimized-threshold XGBoost at 89.1%. However, all three high values share the "
        "same random-split and small-test-set limitation. The fixed-threshold XGBoost row is the more conservative "
        "single-model reference.",
        "",
        "## 4. Medium-Term Prediction: T+7 Versus T+10",
        "",
        "### 4.1 Training setup",
        "",
        "Both T+7 and T+10 use the adjusted ex-right trading date as T, a 1% neutral zone, and real OHLCV prices. "
        "The pooled all-event comparisons use time-based splits. Event-specific subset rows may use stratified random "
        "splits when the historical time-split eligibility conditions are not met.",
        "",
        "The T+7 dataset contains 2,015 binary observations, while the T+10 dataset contains 2,107. T+7 training adds "
        "the event-specific interaction features used in the recent event-reaction experiments. T+10 uses the earlier "
        "advanced-feature dataset. As a result, T+7 versus T+10 is not a perfectly controlled horizon-only ablation.",
        "",
        "### 4.2 Pooled all-event results",
        "",
        result_table(
            [
                normalize_rows(t7_all, "T+7", "all_events_full"),
                normalize_rows(t10_all, "T+10", "all_events_full"),
            ]
        ),
        "",
        "### 4.3 Pooled medium-term analysis",
        "",
        f"For T+7, {best_t7_all['model']} has the highest pooled accuracy at "
        f"{format_percent(best_t7_all['accuracy'])}, while XGBoost has the highest ROC-AUC among the four T+7 models. "
        f"For T+10, {best_t10_all['model']} has the highest pooled accuracy at "
        f"{format_percent(best_t10_all['accuracy'])}, while XGBoost again provides the strongest ROC-AUC and F1.",
        "",
        "None of the pooled medium-term models produces strong accuracy. Logistic Regression, Random Forest, and "
        "XGBoost show very high recall but low precision at their optimized thresholds, indicating a tendency to predict "
        "the positive class too frequently. The pooled results are consistent with event heterogeneity and class-overlap "
        "rather than a stable universal directional signal.",
        "",
        "### 4.4 Rights-issue medium-term results",
        "",
        result_table(
            [
                normalize_rows(t7_rights, "T+7", "rights_issue"),
                normalize_rows(t10_rights, "T+10", "rights_issue"),
            ]
        ),
        "",
        "### 4.5 Rights-issue medium-term analysis",
        "",
        f"At T+7, {best_t7_rights_names} both reach "
        f"{format_percent(best_t7_rights['accuracy'])} accuracy on 165 samples. The test set has only 33 observations "
        "and uses a stratified random split with test-set threshold optimization. This makes the result promising but "
        "exploratory.",
        "",
        f"At T+10, {best_t10_rights['model']} provides the highest accuracy at "
        f"{format_percent(best_t10_rights['accuracy'])} using a time split with 95 test observations. Although this "
        "accuracy is lower than the T+7 random-split result, the evaluation is more temporally realistic and therefore "
        "provides stronger evidence about generalization.",
        "",
        "The apparent decline from T+7 to T+10 should not be interpreted as a pure horizon effect because the split and "
        "feature setups differ. A future controlled experiment should use the same features, fixed hyperparameters, "
        "fixed threshold selected on validation data, and the same out-of-time split for both horizons.",
        "",
        "## 5. Cross-Horizon Model Interpretation",
        "",
        "### Logistic Regression",
        "",
        "Logistic Regression is competitive in the pooled T+3 experiment and provides the strongest time-split T+10 "
        "rights-issue accuracy. This suggests that some event-return relationships may be approximately linear after "
        "feature engineering. Its results are less impressive in T+7 pooled prediction and the small T+1 rights-issue "
        "experiment.",
        "",
        "### Random Forest",
        "",
        "Random Forest performs strongly in the random-split T+1 and T+7 event-specific experiments, but its pooled "
        "time-split results are weaker. This pattern is compatible with nonlinear subset structure but may also indicate "
        "sensitivity to temporal distribution shift.",
        "",
        "### LightGBM",
        "",
        "LightGBM matches the 91.7% T+1 XGBoost accuracy and produces some of the strongest T+7 event-specific results. "
        "However, it does not dominate pooled time-split tasks. Its high subset scores require out-of-time replication "
        "before they can support broad claims.",
        "",
        "### XGBoost",
        "",
        "XGBoost remains effective for probability ranking in several horizons and event-specific regimes, but it is "
        "not consistently the most accurate model on pooled data. Its strongest results are concentrated in selected "
        "event regimes, which supports the selective-prediction framing rather than a universal XGBoost advantage.",
        "",
        "## 6. Overall Conclusions",
        "",
        "1. Pooled all-event prediction remains difficult at both short and medium horizons.",
        "2. Event-specific subsets, especially rights issues and mixed events under bearish pretrends, show stronger "
        "observed performance than the pooled dataset.",
        "3. T+1 and T+7 high-accuracy subset results are based on random splits and small test sets; they are exploratory.",
        "4. Time-split results at T+3 and T+10 provide more realistic generalization evidence but are generally lower.",
        "5. No model dominates every horizon and subset. Logistic Regression, Random Forest, LightGBM, and XGBoost each "
        "perform best under different experimental conditions.",
        "6. The central research conclusion should remain selective prediction: predictive information is concentrated "
        "in particular event and market regimes rather than uniformly distributed across all corporate actions.",
        "",
        "## 7. Source Files",
        "",
        "- `reports/t1_exright_model_results.csv`",
        "- `reports/baseline_model_comparison.csv`",
        "- `reports/baseline_subset_comparison.csv`",
        "- `reports/t3_bearish_pretrend_xgboost_random_split.csv`",
        "- `reports/t1_bearish_pretrend_xgboost_random_split.csv`",
        "- `reports/t7_exright_model_results.csv`",
        "- `reports/t10_exright_model_results.csv`",
        "- `data/processed/ml_dataset_abnormal_full.csv`",
        "- `data/processed/ml_dataset_T7_exright_binary.csv`",
        "- `data/processed/ml_dataset_T10_exright_binary.csv`",
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"output={OUTPUT}")
    print(f"lines={len(lines)}")


if __name__ == "__main__":
    main()
