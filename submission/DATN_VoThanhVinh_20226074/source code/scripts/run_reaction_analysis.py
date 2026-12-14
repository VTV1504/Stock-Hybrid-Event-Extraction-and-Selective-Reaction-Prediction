"""Run reaction analysis reports from existing abnormal dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.reaction_analysis import add_context_columns, reaction_summary, write_reaction_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build reaction analysis reports.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_full.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Path("reports").mkdir(exist_ok=True)
    df = add_context_columns(pd.read_csv(args.dataset))
    by_event_type = reaction_summary(df, ["event_type"])
    by_market_context = reaction_summary(df, ["market_context"])
    by_signal_zone = reaction_summary(df, ["signal_zone"])
    by_event_type.to_csv("reports/reaction_analysis_by_event_type.csv", index=False)
    by_market_context.to_csv("reports/reaction_analysis_by_market_context.csv", index=False)
    by_signal_zone.to_csv("reports/reaction_analysis_by_signal_zone.csv", index=False)
    write_reaction_summary(by_event_type, by_market_context, "reports/reaction_analysis_summary.md")


if __name__ == "__main__":
    main()
