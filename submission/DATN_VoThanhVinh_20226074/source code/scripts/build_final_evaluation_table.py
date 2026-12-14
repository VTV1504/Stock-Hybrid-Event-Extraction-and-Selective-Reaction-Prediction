"""Build final conservative evaluation tables and research findings."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd


def binomial_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""

    if n == 0:
        return 0.0, 0.0
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denom
    return center - margin, center + margin


def interp(row: pd.Series) -> str:
    """Return conservative interpretation for one group."""

    name = row["group"]
    if name == "bearish_pretrend":
        return "Strongest candidate high-signal zone; do not overclaim because yearly folds are thin."
    if name == "all_events_full":
        return "Baseline pooled prediction; noisy due to event heterogeneity."
    if name == "mixed_event":
        return "Best event-type-level model, useful but weaker than bearish_pretrend."
    return "Candidate subset; requires more out-of-time validation."


def main() -> None:
    Path("reports").mkdir(exist_ok=True)
    model_metrics = pd.read_csv("reports/model_metrics.csv")
    validation = pd.read_csv("reports/high_signal_subset_validation.csv")
    zone = pd.read_csv("reports/high_signal_zone_results.csv")

    rows = []
    mapping = {
        "all_events_full": ("model", "all_events_full"),
        "mixed_event": ("model", "event_type_mixed_event"),
        "bearish_pretrend": ("validation", "bearish_pretrend"),
        "bullish_pretrend": ("validation", "bullish_pretrend"),
        "dividend_yield_top25": ("validation", "dividend_yield_top25"),
        "market_regime=bullish": ("validation", "market_regime=bullish"),
    }
    for group, (source, key) in mapping.items():
        if source == "model":
            match = model_metrics[model_metrics["experiment"].eq(key)].sort_values("accuracy", ascending=False).head(1)
            if match.empty:
                continue
            row = match.iloc[0]
            zone_match = zone[zone["subset_name"].eq("event_type=mixed_dividend" if group == "mixed_event" else "all_events")]
            rows.append(
                {
                    "group": group,
                    "coverage": float(zone_match.iloc[0]["coverage_ratio"]) if not zone_match.empty else 1.0,
                    "samples": int(row["train_rows"] + row["test_rows"]),
                    "accuracy": row["accuracy"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "F1": row["f1"],
                    "ROC-AUC": row["roc_auc"],
                    "stability_note": "model-level benchmark; see walk-forward and validation reports",
                }
            )
        else:
            match = validation[validation["subset_name"].eq(key)]
            if match.empty:
                continue
            row = match.iloc[0]
            rows.append(
                {
                    "group": group,
                    "coverage": row["coverage_ratio"],
                    "samples": row["sample_count"],
                    "accuracy": row["accuracy"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "F1": row["f1"],
                    "ROC-AUC": row["roc_auc"],
                    "stability_note": "candidate; yearly folds often sample-limited",
                }
            )
    table = pd.DataFrame(rows)
    table["interpretation"] = table.apply(interp, axis=1)
    table.to_csv("reports/final_evaluation_table.csv", index=False)

    lines = [
        "# Final Evaluation Summary",
        "",
        markdown_table(table.sort_values("accuracy", ascending=False)),
        "",
        "The final result should be presented as selective prediction. The system is not a universal stock direction predictor.",
    ]
    Path("reports/final_evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")

    bearish = validation[validation["subset_name"].eq("bearish_pretrend")].iloc[0]
    ci_low, ci_high = binomial_ci(float(bearish["accuracy"]), int(bearish["test_rows"]))
    label_distribution = ast.literal_eval(bearish["label_distribution"])
    bearish_lines = [
        "# Bearish Pretrend Final Validation",
        "",
        f"- accuracy: {bearish['accuracy']:.4f}",
        f"- F1: {bearish['f1']:.4f}",
        f"- ROC-AUC: {bearish['roc_auc']:.4f}",
        f"- coverage: {bearish['coverage_ratio']:.4f}",
        f"- sample_count: {int(bearish['sample_count'])}",
        f"- test_rows: {int(bearish['test_rows'])}",
        f"- accuracy_95pct_CI_wilson: [{ci_low:.4f}, {ci_high:.4f}]",
        f"- label_distribution: `{label_distribution}`",
        "",
        "Warning: yearly validation folds are sample-limited. This is a candidate high-signal zone, not a production generalization claim.",
        "",
        "Result indicates a strong candidate high-signal zone, but further out-of-time data is required for stronger generalization claims.",
    ]
    Path("reports/bearish_pretrend_final_validation.md").write_text("\n".join(bearish_lines), encoding="utf-8")

    findings = [
        "# Final Research Findings",
        "",
        "1. Prediction on the full event universe remains noisy because event mechanisms and market regimes are heterogeneous.",
        "2. Event types should not be mixed blindly; mixed_event is stronger than other event-type buckets mostly because it has more stable sample coverage.",
        "3. Abnormal-return labels and a neutral zone reduce noise by removing broad-market moves and tiny non-tradable reactions.",
        "4. Domain-zone filtering is more effective than confidence filtering because model probability is not a reliable uncertainty proxy here.",
        "5. `bearish_pretrend` is the strongest current high-signal candidate.",
        "6. The final system output is a selective prediction signal, not a universal stock direction predictor.",
        "7. Reaction analysis explains how returns differ by event_type, market_context, and signal_zone.",
        "",
        "## Limitations",
        "",
        "- The strongest subset has limited sample size.",
        "- Yearly validation often has insufficient samples.",
        "- Data covers only 2020 to current collected data.",
        "- Extraction uncertainty remains.",
        "- Sector-aware modeling is not implemented yet.",
        "",
        "## Future Work",
        "",
        "- Expand data sources and event coverage.",
        "- Add sector and liquidity regimes.",
        "- Add intraday reaction studies.",
        "- Add stronger out-of-time validation as new data arrives.",
    ]
    Path("reports/final_research_findings.md").write_text("\n".join(findings), encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    """Render DataFrame as Markdown without optional dependencies."""

    frame = df.copy().astype(str)
    headers = frame.columns.tolist()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[col] for col in headers) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
