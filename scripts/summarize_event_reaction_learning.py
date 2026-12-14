"""Summarize the Event Reaction Learning layer."""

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
    reaction = pd.read_csv("reports/event_type_reaction_analysis.csv")
    model_results = pd.read_csv("reports/event_specific_model_results.csv")
    importance = pd.read_csv("reports/event_specific_feature_importance.csv") if Path("reports/event_specific_feature_importance.csv").exists() else pd.DataFrame()
    h3 = reaction[reaction["horizon"].eq("3d")].copy()
    stable = h3.sort_values(["win_rate", "sample_count"], ascending=False).head(5)
    noisy = h3.sort_values("volatility_after_event", ascending=False).head(5)
    trained = model_results[model_results["status"].eq("trained")].sort_values("accuracy", ascending=False)
    top_features = importance.sort_values("importance", ascending=False).head(15) if not importance.empty else pd.DataFrame()
    lines = [
        "# Event Reaction Learning Summary",
        "",
        "## Empirical Event-Type Reactions",
        "",
        markdown_table(h3[["event_type", "sample_count", "avg_abnormal_return", "win_rate", "volatility_after_event"]]),
        "",
        "## Most Stable Event Reactions",
        "",
        markdown_table(stable[["event_type", "sample_count", "win_rate", "avg_abnormal_return", "volatility_after_event"]]),
        "",
        "## Noisiest Event Reactions",
        "",
        markdown_table(noisy[["event_type", "sample_count", "win_rate", "avg_abnormal_return", "volatility_after_event"]]),
        "",
        "## Event-Specific Models",
        "",
        markdown_table(trained),
        "",
        "## Important Event-Price Features",
        "",
        markdown_table(top_features[["event_model", "feature", "importance", "importance_type", "intuition"]] if not top_features.empty else top_features),
        "",
        "## Research Interpretation",
        "",
        "Event types have different empirical reaction profiles. This supports modeling corporate actions with event-specific features rather than only a generic event_type category.",
        "",
        "Market context changes the interpretation of an event. For example, a dividend event after a bearish pretrend is not equivalent to the same event after a bullish pretrend.",
        "",
        "The most useful XGBoost features are expected to come from payout intensity, dilution pressure, pre-event trend, abnormal volume, and market context. Future prices and labels are excluded from features and are used only for reaction analysis and target construction.",
        "",
        "The ex-right date is treated as the event anchor. It aligns the event with the price window but is not a normal predictive feature in the economic sense; the predictive information comes from the event terms and pre-event context observed at or before the anchor.",
    ]
    Path("reports/event_reaction_learning_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
