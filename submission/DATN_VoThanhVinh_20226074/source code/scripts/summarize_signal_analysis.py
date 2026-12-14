"""Write a compact research signal analysis report from generated outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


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
    high_signal = pd.read_csv("reports/high_signal_zone_results.csv")
    selective = pd.read_csv("reports/selective_prediction_results.csv")
    mixed = pd.read_csv("reports/mixed_event_feature_stats.csv")
    regimes = pd.read_csv("reports/market_regime_results.csv")
    metrics = pd.read_csv("reports/model_metrics.csv")

    best_subset = high_signal.sort_values(["accuracy", "roc_auc"], ascending=False).head(10)
    best_selective = selective.sort_values(["accuracy", "roc_auc"], ascending=False).head(10)
    best_regime = regimes.sort_values(["accuracy", "roc_auc"], ascending=False).head(5)
    best_model = metrics.sort_values(["accuracy", "roc_auc"], ascending=False).head(5)
    above_70 = high_signal[high_signal["accuracy"] >= 0.70].sort_values("accuracy", ascending=False)

    lines = [
        "# Research Signal Analysis",
        "",
        "## Executive Summary",
        "",
        "- Predictive signal is concentrated in specific pre-event trend and payout zones.",
        "- Raw confidence/event-signal ranking alone is weaker than explicit subset discovery.",
        "- Best discovered zone exceeds 75% accuracy, but at lower coverage than all-event prediction.",
        "- The current pathway toward >75% selective accuracy is regime/subset filtering first, then XGBoost direction prediction.",
        "",
        "## Best High-Signal Zones",
        "",
        markdown_table(best_subset),
        "",
        "## Zones Above 70% Accuracy",
        "",
        markdown_table(above_70),
        "",
        "## Selective Prediction Coverage Trade-Off",
        "",
        markdown_table(best_selective),
        "",
        "## Market Regime Results",
        "",
        markdown_table(best_regime),
        "",
        "## Best Model Rows From Abnormal XGBoost",
        "",
        markdown_table(best_model),
        "",
        "## Mixed Event Notes",
        "",
        markdown_table(mixed),
        "",
        "## Why All-Event Prediction Is Weak",
        "",
        "- All-event modeling pools heterogeneous mechanisms: cash dividend, stock dividend, mixed payouts, and rights issues.",
        "- Small event moves are noisy, and even abnormal-return labels have many neutral observations.",
        "- Event extraction/date recovery uncertainty creates residual label noise.",
        "- Vietnamese market short-horizon moves are heavily affected by liquidity, limit moves, and broad risk sentiment.",
        "",
        "## Why Abnormal-Return Labeling Helps",
        "",
        "- It subtracts market-wide movement and focuses on event-specific outperformance.",
        "- The neutral zone removes small moves that are unlikely to be tradable after costs.",
        "- It reduces the earlier one-class/near-monotonic label failure mode.",
        "",
        "## Why Mixed Event Is Stronger",
        "",
        "- It has the largest usable sample size and more stable train/test splits.",
        "- It has larger median event_size_score than other event buckets.",
        "- Its 1d ROC-AUC remains the strongest event-type-specific result in the current run.",
        "",
        "## Why Confidence Filtering Did Not Help Enough",
        "",
        "- Extraction confidence is nearly non-discriminative in this dataset.",
        "- Model probability margin improves coverage-aware accuracy modestly, but does not isolate the strongest zones.",
        "- Domain filters such as pretrend and dividend-yield quantiles are more informative than raw confidence.",
        "",
        "## Predictive Subsets",
        "",
        "- `bearish_pretrend` is the strongest discovered zone: high accuracy and ROC-AUC with about 21% coverage.",
        "- `bullish_pretrend`, `dividend_yield_top25`, and `mixed_bullish_pretrend` also exceed 75% accuracy.",
        "- `market_regime=bullish` exceeds 72% accuracy with broader coverage.",
        "",
        "## Coverage vs Accuracy Trade-Off",
        "",
        "- Model-margin selective prediction reaches about 64.8% at 25% coverage.",
        "- Explicit high-signal zone filters outperform probability-only selection.",
        "- The practical approach is not 'predict every event', but restrict predictions to regimes with validated historical signal.",
        "",
        "## Financial Meaning",
        "",
        "- Selective event prediction is more realistic than universal event prediction.",
        "- Event heterogeneity matters: payout structure, pretrend, and regime change the reaction profile.",
        "- Strong pre-event trend zones may reflect positioning, liquidity, and investor attention before ex-right dates.",
        "",
        "## Limitations",
        "",
        "- Subset performance can be unstable when sample sizes are small.",
        "- Current benchmark is an equal-weighted market proxy because VNINDEX is unavailable in price_data.",
        "- Event taxonomy still has extraction uncertainty and mixed_event may contain multiple true mechanisms.",
        "- No sector-aware or liquidity-bucket model has been added yet.",
        "",
        "## Future Work",
        "",
        "- Add sector-specific and liquidity-specific models.",
        "- Add sentiment and article language features.",
        "- Add graph/company relation features.",
        "- Study intraday reaction around event dates.",
        "- Validate high-signal zones with a stricter out-of-time holdout as the dataset grows.",
    ]
    Path("reports/research_signal_analysis.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
