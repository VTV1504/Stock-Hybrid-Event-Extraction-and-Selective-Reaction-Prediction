"""Analyze why mixed dividend events carry stronger signal."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze mixed_event signal zones.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_full.csv"))
    return parser.parse_args()


def summarize(group: pd.DataFrame, name: str) -> dict[str, float | int | str]:
    features = [
        "abnormal_return_1d",
        "abnormal_return_3d",
        "rolling_volatility_10d",
        "rolling_volatility_20d",
        "dividend_yield",
        "volume_spike_ratio",
        "abnormal_volume_zscore",
        "event_size_score",
        "event_signal_score",
    ]
    row: dict[str, float | int | str] = {"group": name, "sample_count": len(group)}
    for label in ["label_abnormal_1d", "label_abnormal_3d", "label_abnormal_10d"]:
        counts = group[label].value_counts(dropna=False).to_dict()
        row[f"{label}_positive"] = counts.get(1, 0) + counts.get("1", 0)
        row[f"{label}_negative"] = counts.get(0, 0) + counts.get("0", 0)
        row[f"{label}_neutral"] = counts.get("neutral", 0)
    for feature in features:
        values = pd.to_numeric(group.get(feature), errors="coerce")
        row[f"{feature}_mean"] = values.mean()
        row[f"{feature}_median"] = values.median()
        row[f"{feature}_std"] = values.std()
        row[f"{feature}_p75"] = values.quantile(0.75)
    return row


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.dataset)
    mixed = df[df["event_type"].eq("mixed_dividend")].copy()
    others = df[~df["event_type"].eq("mixed_dividend")].copy()
    stats = pd.DataFrame([summarize(mixed, "mixed_event"), summarize(others, "other_event_types")])
    Path("reports").mkdir(exist_ok=True)
    stats.to_csv("reports/mixed_event_feature_stats.csv", index=False)

    lines = [
        "# Mixed Event Signal Analysis",
        "",
        f"- mixed_event sample_count: {len(mixed)}",
        f"- other event sample_count: {len(others)}",
        "",
        "## Key Comparisons",
        "",
    ]
    comparisons = [
        ("event_size_score", "event size"),
        ("rolling_volatility_10d", "10d pre-event volatility"),
        ("abnormal_volume_zscore", "abnormal volume"),
        ("volume_spike_ratio", "volume spike"),
        ("abnormal_return_1d", "1d abnormal reaction"),
        ("abnormal_return_3d", "3d abnormal reaction"),
    ]
    for col, label in comparisons:
        mixed_median = pd.to_numeric(mixed[col], errors="coerce").median()
        other_median = pd.to_numeric(others[col], errors="coerce").median()
        direction = "higher" if mixed_median > other_median else "lower"
        lines.append(f"- mixed_event has {direction} median {label}: {mixed_median:.6f} vs {other_median:.6f}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- mixed_event currently has the largest usable sample size, so its signal is more stable than smaller event buckets.",
            "- Compare `mixed_event_feature_stats.csv` before treating the result as causal; the model may also benefit from cleaner labels and repeated ticker patterns.",
        ]
    )
    Path("reports/mixed_event_analysis.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
