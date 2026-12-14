"""Rebuild event windows and ML datasets with configurable recovered-date inclusion."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.debug_event_window_builder import build_event_windows_with_debug, load_events, load_prices, write_csv
from src.ml_dataset_builder import build_ml_datasets, write_ml_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild windows/features from recovered event dates.")
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/processed/extracted_events_validated_recovered.csv"),
    )
    parser.add_argument("--prices", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument(
        "--include-recovered",
        choices=["high_only", "high_and_medium", "none"],
        default="high_only",
    )
    parser.add_argument("--label-threshold", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def ensure_can_write(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Output exists. Re-run with --overwrite:\n" + "\n".join(map(str, existing)))


def filter_recovered_events(events: pd.DataFrame, include_recovered: str) -> pd.DataFrame:
    """Filter recovered events according to confidence policy."""

    output = events.copy()
    recovered = output.get("ex_right_date_recovered", False)
    if not isinstance(recovered, pd.Series):
        recovered = pd.Series(False, index=output.index)
    recovered_bool = recovered.astype(str).str.lower().isin({"true", "1", "yes"})
    confidence = output.get("date_recovery_confidence", pd.Series("", index=output.index)).astype(str)

    if include_recovered == "none":
        keep = ~recovered_bool
    elif include_recovered == "high_only":
        keep = ~recovered_bool | confidence.eq("high")
    else:
        keep = ~recovered_bool | confidence.isin({"high", "medium"})
    return output[keep].copy()


def build_for_policy(events: pd.DataFrame, prices: pd.DataFrame, policy: str, label_threshold: float) -> dict[str, Any]:
    filtered = filter_recovered_events(events, policy)
    windows, failures, summary = build_event_windows_with_debug(filtered, prices)
    full, binary, metadata = build_ml_datasets(windows, prices, label_threshold)
    return {
        "policy": policy,
        "events": filtered,
        "windows": windows,
        "failures": failures,
        "summary": summary,
        "full": full,
        "binary": binary,
        "metadata": metadata,
    }


def label_distribution(frame: pd.DataFrame) -> dict[Any, int]:
    if frame.empty or "label_3d_binary" not in frame.columns:
        return {}
    return frame["label_3d_binary"].value_counts(dropna=False).to_dict()


def write_comparison(results: dict[str, dict[str, Any]], path: Path) -> None:
    lines = ["# Dataset Recovery Comparison", ""]
    baseline = results["none"]
    high = results["high_only"]
    high_medium = results["high_and_medium"]
    lines.extend(
        [
            f"- rows before recovery: {len(baseline['binary'])}",
            f"- rows after high_only: {len(high['binary'])}",
            f"- rows after high_and_medium: {len(high_medium['binary'])}",
            f"- label distribution before: {label_distribution(baseline['binary'])}",
            f"- label distribution after high_only: {label_distribution(high['binary'])}",
            f"- label distribution after high_and_medium: {label_distribution(high_medium['binary'])}",
            "",
            "## Warning Checks",
            "",
        ]
    )
    for name, result in results.items():
        counts = label_distribution(result["binary"])
        total = sum(counts.values())
        if total and (counts.get(0, 0) == 0 or counts.get(1, 0) == 0):
            lines.append(f"- `{name}` has a one-class target distribution: {counts}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    outputs = [
        Path("data/processed/event_windows.csv"),
        Path("data/processed/ml_dataset_full.csv"),
        Path("data/processed/ml_dataset_binary.csv"),
        Path("data/processed/ml_feature_metadata.json"),
        Path("reports/dataset_recovery_comparison.md"),
    ]
    ensure_can_write(outputs, args.overwrite)

    events = load_events(args.events)
    prices = load_prices(args.prices)
    results = {
        policy: build_for_policy(events, prices, policy, args.label_threshold)
        for policy in ["none", "high_only", "high_and_medium"]
    }
    selected = results[args.include_recovered]

    write_csv(selected["windows"], "data/processed/event_windows.csv")
    write_ml_outputs(selected["full"], selected["binary"], selected["metadata"])
    write_csv(selected["failures"], "reports/event_window_failure_reasons.csv")
    write_comparison(results, Path("reports/dataset_recovery_comparison.md"))

    logging.info("include_recovered: %s", args.include_recovered)
    logging.info("event windows built: %s", len(selected["windows"]))
    logging.info("ml_dataset_full rows: %s", len(selected["full"]))
    logging.info("ml_dataset_binary rows: %s", len(selected["binary"]))
    logging.info("label distribution: %s", label_distribution(selected["binary"]))


if __name__ == "__main__":
    main()
