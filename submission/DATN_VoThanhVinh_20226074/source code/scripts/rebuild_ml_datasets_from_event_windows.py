"""Rebuild ML datasets and labels from existing event_windows.csv only."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml_dataset_builder import build_ml_datasets, write_ml_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild leakage-safe ML datasets from event windows.")
    parser.add_argument("--event-windows", type=Path, default=Path("data/processed/event_windows.csv"))
    parser.add_argument("--prices", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--label-threshold", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def ensure_can_write(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Output exists. Re-run with --overwrite:\n" + "\n".join(map(str, existing)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    outputs = [
        Path("data/processed/ml_dataset_full.csv"),
        Path("data/processed/ml_dataset_binary.csv"),
        Path("data/processed/ml_feature_metadata.json"),
    ]
    ensure_can_write(outputs, args.overwrite)

    event_windows = pd.read_csv(args.event_windows)
    prices = pd.read_csv(args.prices) if args.prices.exists() else None
    full, binary, metadata = build_ml_datasets(event_windows, prices, args.label_threshold)
    write_ml_outputs(full, binary, metadata)

    returns = pd.to_numeric(full.get("stock_return_3d"), errors="coerce")
    label_counts = binary["label_3d_binary"].value_counts(dropna=False).to_dict() if not binary.empty else {}
    neutral_rows = int(full["label_3d_binary"].eq("neutral").sum()) if "label_3d_binary" in full.columns else 0
    logging.info("total rows: %s", len(full))
    logging.info("binary rows: %s", len(binary))
    logging.info("neutral rows: %s", neutral_rows)
    logging.info("label distribution: %s", label_counts)
    logging.info("positive ratio: %.4f", label_counts.get(1, 0) / len(binary) if len(binary) else 0)
    logging.info("negative ratio: %.4f", label_counts.get(0, 0) / len(binary) if len(binary) else 0)
    logging.info(
        "stock_return_3d min/median/max: %s / %s / %s",
        returns.min(),
        returns.median(),
        returns.max(),
    )


if __name__ == "__main__":
    main()
