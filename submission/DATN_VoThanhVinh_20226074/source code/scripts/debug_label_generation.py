"""Diagnose 3-day label generation from existing event windows and ML datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug label generation without rebuilding upstream data.")
    parser.add_argument("--event-windows", type=Path, default=Path("data/processed/event_windows.csv"))
    parser.add_argument("--ml-dataset", type=Path, default=Path("data/processed/ml_dataset.csv"))
    parser.add_argument("--ml-dataset-full", type=Path, default=Path("data/processed/ml_dataset_full.csv"))
    parser.add_argument("--ml-dataset-binary", type=Path, default=Path("data/processed/ml_dataset_binary.csv"))
    parser.add_argument("--prices", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/label_debug_report.md"))
    parser.add_argument("--samples", type=Path, default=Path("reports/label_debug_samples.csv"))
    return parser.parse_args()


def describe_series(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": int(numeric.count()),
        "min": float(numeric.min()),
        "median": float(numeric.median()),
        "max": float(numeric.max()),
    }


def value_counts_text(df: pd.DataFrame, column: str) -> list[str]:
    if column not in df.columns:
        return [f"- `{column}`: missing"]
    counts = df[column].value_counts(dropna=False)
    return [f"- `{column}` `{value}`: {count}" for value, count in counts.items()]


def main() -> None:
    args = parse_args()
    event_windows = pd.read_csv(args.event_windows)
    ml_dataset = pd.read_csv(args.ml_dataset)
    ml_dataset_full = pd.read_csv(args.ml_dataset_full) if args.ml_dataset_full.exists() else pd.DataFrame()
    ml_dataset_binary = pd.read_csv(args.ml_dataset_binary) if args.ml_dataset_binary.exists() else pd.DataFrame()
    prices = pd.read_csv(args.prices)

    close_a = pd.to_numeric(event_windows.get("close_a"), errors="coerce")
    close_plus_3 = pd.to_numeric(event_windows.get("close_a_plus_3"), errors="coerce")
    recomputed_return_3d = close_plus_3 / close_a - 1.0

    samples = event_windows.copy()
    samples["recomputed_stock_return_3d"] = recomputed_return_3d
    sample_columns = [
        column
        for column in [
            "event_id",
            "ticker",
            "event_type",
            "adjusted_event_date",
            "close_a",
            "close_a_plus_1",
            "close_a_plus_3",
            "close_a_plus_5",
            "post_return_1d",
            "post_return_3d",
            "post_return_5d",
            "label_3d",
            "recomputed_stock_return_3d",
            "source_url",
        ]
        if column in samples.columns
    ]
    sample_frame = pd.concat(
        [
            samples.nsmallest(20, "recomputed_stock_return_3d"),
            samples.nlargest(20, "recomputed_stock_return_3d"),
        ],
        ignore_index=True,
    )
    args.samples.parent.mkdir(parents=True, exist_ok=True)
    sample_frame[sample_columns].to_csv(args.samples, index=False, encoding="utf-8")

    lines = [
        "# Label Debug Report",
        "",
        "## Row Counts",
        "",
        f"- event_windows rows: {len(event_windows)}",
        f"- ml_dataset rows: {len(ml_dataset)}",
        f"- ml_dataset_full rows: {len(ml_dataset_full)}",
        f"- ml_dataset_binary rows: {len(ml_dataset_binary)}",
        f"- price_data rows: {len(prices)}",
        "",
        "## Label Distribution",
        "",
    ]
    for column in ["label_1d", "label_3d", "label_5d"]:
        lines.extend(value_counts_text(event_windows if column in event_windows.columns else ml_dataset, column))
    for column in ["label_1d_binary", "label_3d_binary", "label_5d_binary"]:
        source = ml_dataset_full if column in ml_dataset_full.columns else ml_dataset_binary
        lines.extend(value_counts_text(source, column))

    lines.extend(["", "## Return Distribution", ""])
    for column in ["post_return_1d", "post_return_3d", "post_return_5d"]:
        if column in event_windows.columns:
            lines.append(f"- `{column}`: {describe_series(event_windows[column])}")
        elif column in ml_dataset.columns:
            lines.append(f"- `{column}`: {describe_series(ml_dataset[column])}")
        else:
            lines.append(f"- `{column}`: missing")
    lines.append(f"- `recomputed_stock_return_3d`: {describe_series(recomputed_return_3d)}")

    lines.extend(["", "## Close Price Checks", ""])
    for column in ["close_a", "close_a_plus_1", "close_a_plus_3", "close_a_plus_5", "post_return_3d"]:
        source = event_windows if column in event_windows.columns else ml_dataset
        if column in source.columns:
            lines.append(f"- `{column}`: {describe_series(source[column])}")
        else:
            lines.append(f"- `{column}`: missing")
    lines.extend(
        [
            f"- rows close_a_plus_3 > close_a: {int((close_plus_3 > close_a).sum())}",
            f"- rows close_a_plus_3 < close_a: {int((close_plus_3 < close_a).sum())}",
            f"- rows close_a_plus_3 == close_a: {int((close_plus_3 == close_a).sum())}",
            "",
            "## Diagnosis",
            "",
        ]
    )
    if int((close_plus_3 < close_a).sum()) == 0:
        lines.append(
            "- No rows have `close_a_plus_3 < close_a`; a correct binary label with threshold 0.0 "
            "will therefore contain no negative class. This points to price data/window inputs, not only label code."
        )
    if "label_3d" in event_windows.columns and event_windows["label_3d"].nunique(dropna=True) == 1:
        lines.append("- Existing `label_3d` has one class.")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.report}")
    print(f"Wrote {args.samples}")


if __name__ == "__main__":
    main()
