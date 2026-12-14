from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.debug_event_window_builder import rebuild_event_windows_and_features, write_outputs


DEFAULT_OUTPUTS = [
    Path("reports/event_window_debug_report.md"),
    Path("reports/event_window_failure_reasons.csv"),
    Path("reports/event_window_failed_examples.csv"),
    Path("data/processed/event_windows.csv"),
    Path("data/processed/ml_dataset.csv"),
    Path("data/processed/ml_feature_metadata.json"),
]


def parse_args() -> argparse.Namespace:
    """Parse rebuild script arguments."""

    parser = argparse.ArgumentParser(
        description="Rebuild only event windows and ML features from existing event and price CSV files."
    )
    parser.add_argument("--events", default="data/processed/extracted_events_validated.csv")
    parser.add_argument("--prices", default="data/raw/price_data.csv")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Run event-window diagnostics and rebuild outputs."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    try:
        validate_inputs(args.events, args.prices)
        validate_overwrite(DEFAULT_OUTPUTS, args.overwrite)
        result = rebuild_event_windows_and_features(args.events, args.prices)
        write_outputs(
            result,
            report_path="reports/event_window_debug_report.md",
            failure_path="reports/event_window_failure_reasons.csv",
            failed_examples_path="reports/event_window_failed_examples.csv",
            event_windows_path="data/processed/event_windows.csv",
            ml_dataset_path="data/processed/ml_dataset.csv",
            metadata_path="data/processed/ml_feature_metadata.json",
        )
    except Exception as exc:
        logging.error("%s", exc)
        return 1

    log_summary(result.debug_summary, result.failure_reasons)
    return 0


def validate_inputs(events_path: str | Path, prices_path: str | Path) -> None:
    """Ensure required input files exist."""

    for path in [Path(events_path), Path(prices_path)]:
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")


def validate_overwrite(paths: list[Path], overwrite: bool) -> None:
    """Prevent silent overwrites."""

    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"Output files already exist. Re-run with --overwrite:\n{formatted}")


def log_summary(summary: dict, failures) -> None:
    """Log requested rebuild summary."""

    logging.info("total events loaded: %s", summary.get("total_events", 0))
    logging.info("usable valid/warning events: %s", summary.get("usable_status_events", 0))
    logging.info("price rows loaded: %s", summary.get("price_rows_loaded", 0))
    logging.info("unique tickers in events: %s", summary.get("unique_tickers_in_events", 0))
    logging.info("unique tickers in price: %s", summary.get("unique_tickers_in_price", 0))
    logging.info("event windows built: %s", summary.get("final_window_rows_expected", 0))
    logging.info("ml_dataset rows built: %s", summary.get("ml_dataset_rows", 0))
    logging.info("top 10 failure reasons:")
    if failures.empty:
        logging.info("  none")
    else:
        for reason, count in failures["failure_reason"].value_counts().head(10).items():
            logging.info("  %s: %s", reason, count)
    logging.info("outputs:")
    for path in DEFAULT_OUTPUTS:
        logging.info("  %s", path)


if __name__ == "__main__":
    raise SystemExit(main())
