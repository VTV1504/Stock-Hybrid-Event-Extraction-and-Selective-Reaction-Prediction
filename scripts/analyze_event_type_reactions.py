"""Analyze empirical event-type reactions across horizons."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HORIZONS = (1, 3, 5, 10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze reactions by corporate-action event type.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_full.csv"))
    return parser.parse_args()


def normalize_event_type(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["event_type_normalized"] = output["event_type"].replace({"mixed_event": "mixed_dividend"})
    return output


def car(group: pd.DataFrame, window: int) -> float:
    before = pd.to_numeric(group.get(f"close_a_minus_{window}"), errors="coerce")
    after = pd.to_numeric(group.get(f"close_a_plus_{window}"), errors="coerce")
    return (after / before.replace(0, pd.NA) - 1.0).mean()


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event_type, group in df.groupby("event_type_normalized", dropna=False):
        for horizon in HORIZONS:
            stock_return = pd.to_numeric(group.get(f"stock_return_{horizon}d"), errors="coerce")
            abnormal_return = pd.to_numeric(group.get(f"abnormal_return_{horizon}d"), errors="coerce")
            labels = group.get(f"label_abnormal_{horizon}d", pd.Series(index=group.index, dtype=object))
            rows.append(
                {
                    "event_type": event_type,
                    "horizon": f"{horizon}d",
                    "sample_count": int(abnormal_return.notna().sum()),
                    "avg_stock_return": stock_return.mean(),
                    "median_stock_return": stock_return.median(),
                    "avg_abnormal_return": abnormal_return.mean(),
                    "median_abnormal_return": abnormal_return.median(),
                    "win_rate": (abnormal_return > 0).mean(),
                    "loss_rate": (abnormal_return < 0).mean(),
                    "neutral_rate": labels.eq("neutral").mean(),
                    "volatility_after_event": abnormal_return.std(),
                    "avg_volume_change": (pd.to_numeric(group.get("volume_ratio_3d"), errors="coerce") - 1.0).mean(),
                    "CAR[-3,+3]": car(group, 3),
                    "CAR[-5,+5]": car(group, 5),
                }
            )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows_"
    frame = df.copy().astype(str)
    headers = frame.columns.tolist()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[col] for col in headers) + " |")
    return "\n".join(lines)


def write_report(result: pd.DataFrame) -> None:
    h3 = result[result["horizon"].eq("3d")].copy()
    best_avg = h3.sort_values("avg_abnormal_return", ascending=False).head(5)
    best_win = h3.sort_values("win_rate", ascending=False).head(5)
    noisy = h3.sort_values("volatility_after_event", ascending=False).head(5)
    lines = [
        "# Event Type Reaction Analysis",
        "",
        "## Highest 3d Average Abnormal Return",
        "",
        markdown_table(best_avg),
        "",
        "## Highest 3d Win Rate",
        "",
        markdown_table(best_win),
        "",
        "## Noisiest 3d Event Types",
        "",
        markdown_table(noisy),
        "",
        "## Interpretation",
        "",
        "- Event types show different reaction profiles and should not be pooled without controls.",
        "- Future returns are used here only for descriptive reaction analysis and labels, not as model inputs.",
        "- Small event-type groups should be interpreted cautiously.",
    ]
    Path("reports/event_type_reaction_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    Path("reports").mkdir(exist_ok=True)
    df = normalize_event_type(pd.read_csv(args.dataset))
    result = analyze(df)
    result.to_csv("reports/event_type_reaction_analysis.csv", index=False)
    write_report(result)


if __name__ == "__main__":
    main()
