from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


USABLE_STATUSES = {"valid", "warning"}
WINDOW_OFFSETS = [-10, -5, -3, -1, 1, 3, 5, 10]
VOLUME_OFFSETS = [-5, -1, 0, 3]
LEAKAGE_EXCLUDED_COLUMNS = [
    "close_a_plus_1",
    "close_a_plus_3",
    "close_a_plus_5",
    "close_a_plus_10",
    "post_return_1d",
    "post_return_3d",
    "post_return_5d",
    "post_return_10d",
    "label_3d",
]
REQUIRED_SUMMARY_KEYS = [
    "total_events",
    "valid_events",
    "warning_events",
    "invalid_events",
    "usable_status_events",
    "events_with_ticker",
    "events_with_ex_right_date",
    "events_with_ticker_and_ex_right_date",
    "unique_tickers_in_events",
    "unique_tickers_in_price",
    "events_ticker_found_in_price",
    "events_ticker_not_found_in_price",
    "ex_right_date_parse_success",
    "ex_right_date_parse_fail",
    "ex_right_date_in_price_range",
    "ex_right_date_outside_price_range",
    "ex_right_date_is_trading_day",
    "ex_right_date_not_trading_day",
    "adjusted_event_date_found",
    "adjusted_event_date_not_found",
    "close_a_available",
    "close_a_plus_1_available",
    "close_a_plus_3_available",
    "close_a_plus_5_available",
    "close_a_minus_1_available",
    "close_a_minus_3_available",
    "close_a_minus_5_available",
    "label_3d_available",
    "final_window_rows_expected",
    "price_rows_loaded",
    "ml_dataset_rows",
]


@dataclass
class RebuildResult:
    """Outputs from event-window rebuilding."""

    debug_summary: dict[str, Any]
    failure_reasons: pd.DataFrame
    event_windows: pd.DataFrame
    ml_dataset: pd.DataFrame
    feature_metadata: dict[str, Any]


def rebuild_event_windows_and_features(events_path: str | Path, prices_path: str | Path) -> RebuildResult:
    """Load validated events and price data, diagnose joins, build windows and ML dataset."""

    events = load_events(events_path)
    prices = load_prices(prices_path)
    event_windows, failure_reasons, debug_summary = build_event_windows_with_debug(events, prices)
    ml_dataset, feature_metadata = build_ml_dataset(event_windows)
    debug_summary["ml_dataset_rows"] = len(ml_dataset)
    return RebuildResult(
        debug_summary=debug_summary,
        failure_reasons=failure_reasons,
        event_windows=event_windows,
        ml_dataset=ml_dataset,
        feature_metadata=feature_metadata,
    )


def load_events(path: str | Path) -> pd.DataFrame:
    """Load validated events and normalize ticker/date helper columns."""

    events = pd.read_csv(path)
    events = events.copy()
    events["event_id"] = range(len(events))
    events["ticker_norm"] = events.get("ticker", pd.Series(dtype=str)).apply(normalize_ticker)
    events["parsed_ex_right_date"] = pd.to_datetime(events.get("ex_right_date"), errors="coerce").dt.normalize()
    if "validation_status" not in events.columns:
        events["validation_status"] = "unknown"
    return events


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load price data and normalize ticker/date columns."""

    prices = pd.read_csv(path)
    prices = prices.copy()
    prices["ticker_norm"] = prices.get("ticker", pd.Series(dtype=str)).apply(normalize_ticker)
    prices["date"] = pd.to_datetime(prices.get("date"), errors="coerce").dt.normalize()
    prices = prices.dropna(subset=["ticker_norm", "date"])
    prices = prices.sort_values(["ticker_norm", "date"]).reset_index(drop=True)
    return prices


def normalize_ticker(value: Any) -> str | None:
    """Normalize ticker symbols for event-price joins."""

    if value is None or pd.isna(value):
        return None
    ticker = str(value).strip().upper()
    if not ticker or ticker in {"NAN", "NONE", "NULL"}:
        return None
    ticker = re.sub(r"\.(HOSE|HNX|UPCOM)$", "", ticker, flags=re.IGNORECASE)
    ticker = re.sub(r"\s+", "", ticker)
    return ticker or None


def build_event_windows_with_debug(
    events: pd.DataFrame,
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build event windows and collect failure reasons for every unusable event."""

    price_by_ticker = {
        ticker: group.sort_values("date").reset_index(drop=True)
        for ticker, group in prices.groupby("ticker_norm", dropna=True)
    }
    price_ranges = prices.groupby("ticker_norm")["date"].agg(["min", "max"]).to_dict("index")

    failure_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()

    for _, event in events.iterrows():
        status = str(event.get("validation_status", ""))
        if status in USABLE_STATUSES:
            counters["usable_status_events"] += 1
        else:
            add_failure(failure_rows, event, "validation_status_not_usable")
            continue

        ticker = event.get("ticker_norm")
        parsed_date = event.get("parsed_ex_right_date")
        if ticker:
            counters["events_with_ticker"] += 1
        if not pd.isna(parsed_date):
            counters["events_with_ex_right_date"] += 1
        if ticker and not pd.isna(parsed_date):
            counters["events_with_ticker_and_ex_right_date"] += 1
        if not ticker:
            add_failure(failure_rows, event, "missing_ticker")
            continue
        if ticker not in price_by_ticker:
            add_failure(failure_rows, event, "ticker_not_found_in_price")
            continue
        counters["events_ticker_found_in_price"] += 1

        if pd.isna(parsed_date):
            counters["ex_right_date_parse_fail"] += 1
            add_failure(failure_rows, event, "ex_right_date_parse_fail")
            continue
        counters["ex_right_date_parse_success"] += 1

        price_range = price_ranges[ticker]
        if price_range["min"] <= parsed_date <= price_range["max"]:
            counters["ex_right_date_in_price_range"] += 1
        else:
            counters["ex_right_date_outside_price_range"] += 1

        ticker_prices = price_by_ticker[ticker]
        adjustment = find_adjusted_event_date(ticker_prices, parsed_date)
        if adjustment is None:
            counters["adjusted_event_date_not_found"] += 1
            add_failure(failure_rows, event, "adjusted_event_date_not_found")
            continue
        counters["adjusted_event_date_found"] += 1
        anchor_index, adjusted_date, direction = adjustment
        if direction == "exact":
            counters["ex_right_date_is_trading_day"] += 1
        else:
            counters["ex_right_date_not_trading_day"] += 1

        row = build_window_row(event, ticker_prices, anchor_index, adjusted_date, direction)
        if pd.isna(row.get("close_a")):
            add_failure(failure_rows, event, "close_a_missing", adjusted_date, direction)
            continue
        counters["close_a_available"] += 1

        for label, column in [
            ("close_a_plus_1_available", "close_a_plus_1"),
            ("close_a_plus_3_available", "close_a_plus_3"),
            ("close_a_plus_5_available", "close_a_plus_5"),
            ("close_a_minus_1_available", "close_a_minus_1"),
            ("close_a_minus_3_available", "close_a_minus_3"),
            ("close_a_minus_5_available", "close_a_minus_5"),
        ]:
            if not pd.isna(row.get(column)):
                counters[label] += 1

        if pd.isna(row.get("close_a_plus_3")):
            add_failure(failure_rows, event, "close_a_plus_3_missing", adjusted_date, direction)
            continue
        if pd.isna(row.get("label_3d")):
            add_failure(failure_rows, event, "label_3d_missing", adjusted_date, direction)
            continue

        counters["label_3d_available"] += 1
        counters["final_window_rows_expected"] += 1
        window_rows.append(row)

    counters["total_events"] = len(events)
    counters["valid_events"] = int((events["validation_status"] == "valid").sum())
    counters["warning_events"] = int((events["validation_status"] == "warning").sum())
    counters["invalid_events"] = int((events["validation_status"] == "invalid").sum())
    counters["unique_tickers_in_events"] = int(events["ticker_norm"].dropna().nunique())
    counters["unique_tickers_in_price"] = int(prices["ticker_norm"].dropna().nunique())
    counters["events_ticker_not_found_in_price"] = count_failure(failure_rows, "ticker_not_found_in_price")
    counters["price_rows_loaded"] = len(prices)

    for key in REQUIRED_SUMMARY_KEYS:
        counters.setdefault(key, 0)

    failure_frame = pd.DataFrame(failure_rows)
    window_frame = pd.DataFrame(window_rows)
    return window_frame, failure_frame, dict(counters)


def find_adjusted_event_date(
    ticker_prices: pd.DataFrame,
    event_date: pd.Timestamp,
) -> tuple[int, pd.Timestamp, str] | None:
    """Find exact, next, or previous trading date for an event."""

    exact = ticker_prices.index[ticker_prices["date"] == event_date]
    if len(exact) > 0:
        idx = int(exact[0])
        return idx, ticker_prices.loc[idx, "date"], "exact"

    after = ticker_prices.index[ticker_prices["date"] > event_date]
    if len(after) > 0:
        idx = int(after[0])
        return idx, ticker_prices.loc[idx, "date"], "next_trading_day"

    before = ticker_prices.index[ticker_prices["date"] < event_date]
    if len(before) > 0:
        idx = int(before[-1])
        return idx, ticker_prices.loc[idx, "date"], "previous_trading_day"
    return None


def build_window_row(
    event: pd.Series,
    ticker_prices: pd.DataFrame,
    anchor_index: int,
    adjusted_date: pd.Timestamp,
    direction: str,
) -> dict[str, Any]:
    """Build a soft event window row with NaN for missing offsets."""

    row = event.drop(labels=["ticker_norm", "parsed_ex_right_date"], errors="ignore").to_dict()
    row["ticker"] = event.get("ticker_norm")
    row["parsed_ex_right_date"] = date_to_string(event.get("parsed_ex_right_date"))
    row["adjusted_event_date"] = date_to_string(adjusted_date)
    row["adjustment_direction"] = direction

    close_a = get_offset_value(ticker_prices, anchor_index, 0, "close")
    row["close_a"] = close_a
    for offset in WINDOW_OFFSETS:
        sign = "plus" if offset > 0 else "minus"
        row[f"close_a_{sign}_{abs(offset)}"] = get_offset_value(ticker_prices, anchor_index, offset, "close")

    for offset in VOLUME_OFFSETS:
        if offset == 0:
            row["volume_a"] = get_offset_value(ticker_prices, anchor_index, offset, "volume")
        else:
            sign = "plus" if offset > 0 else "minus"
            row[f"volume_a_{sign}_{abs(offset)}"] = get_offset_value(ticker_prices, anchor_index, offset, "volume")

    for offset in [1, 3, 5, 10]:
        close_future = row.get(f"close_a_plus_{offset}")
        row[f"post_return_{offset}d"] = compute_return(close_a, close_future)
    row["label_3d"] = label_from_return(row.get("post_return_3d"))
    return row


def get_offset_value(prices: pd.DataFrame, anchor_index: int, offset: int, column: str) -> Any:
    """Get a price value at a relative trading-day offset."""

    target_index = anchor_index + offset
    if target_index < 0 or target_index >= len(prices):
        return pd.NA
    return prices.loc[target_index, column]


def compute_return(close_a: Any, close_future: Any) -> float | None:
    """Compute future return from close_a to close_future."""

    if pd.isna(close_a) or pd.isna(close_future) or float(close_a) == 0:
        return None
    return float(close_future) / float(close_a) - 1.0


def label_from_return(value: Any) -> int | None:
    """Create binary 3-day label."""

    if value is None or pd.isna(value):
        return None
    return 1 if float(value) > 0 else 0


def add_failure(
    rows: list[dict[str, Any]],
    event: pd.Series,
    reason: str,
    adjusted_date: pd.Timestamp | None = None,
    direction: str | None = None,
) -> None:
    """Append one failure reason row."""

    rows.append(
        {
            "event_id": event.get("event_id"),
            "ticker": event.get("ticker_norm") or event.get("ticker"),
            "event_type": event.get("event_type"),
            "validation_status": event.get("validation_status"),
            "ex_right_date": event.get("ex_right_date"),
            "parsed_ex_right_date": date_to_string(event.get("parsed_ex_right_date")),
            "adjusted_event_date": date_to_string(adjusted_date),
            "adjustment_direction": direction,
            "failure_reason": reason,
            "source_url": event.get("source_url"),
        }
    )


def count_failure(rows: list[dict[str, Any]], reason: str) -> int:
    """Count one failure reason."""

    return sum(1 for row in rows if row["failure_reason"] == reason)


def build_ml_dataset(event_windows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build ML dataset with simple imputation and leakage exclusions."""

    if event_windows.empty:
        metadata = {
            "feature_columns": [],
            "target_column": "label_3d",
            "leakage_excluded_columns": LEAKAGE_EXCLUDED_COLUMNS,
        }
        return pd.DataFrame(), metadata

    dataset = event_windows.copy()
    required = ["label_3d", "close_a", "ticker", "event_type"]
    dataset = dataset.dropna(subset=[column for column in required if column in dataset.columns])

    excluded = set(LEAKAGE_EXCLUDED_COLUMNS)
    feature_columns = [
        column
        for column in dataset.columns
        if column not in excluded
        and not column.startswith("close_a_plus_")
        and not column.startswith("post_return_")
    ]

    for column in feature_columns:
        if pd.api.types.is_numeric_dtype(dataset[column]):
            median = dataset[column].median() if dataset[column].notna().any() else 0
            fill_value = 0 if pd.isna(median) else median
            dataset[column] = dataset[column].fillna(fill_value)
        else:
            dataset[column] = dataset[column].fillna("unknown")

    output_columns = feature_columns + ["label_3d"]
    metadata = {
        "feature_columns": feature_columns,
        "target_column": "label_3d",
        "leakage_excluded_columns": sorted(excluded),
    }
    return dataset[output_columns], metadata


def write_outputs(
    result: RebuildResult,
    report_path: str | Path,
    failure_path: str | Path,
    failed_examples_path: str | Path,
    event_windows_path: str | Path,
    ml_dataset_path: str | Path,
    metadata_path: str | Path,
) -> None:
    """Write report, diagnostics, event windows, ML dataset, and metadata."""

    write_markdown_report(result.debug_summary, result.failure_reasons, report_path)
    write_csv(result.failure_reasons, failure_path)
    examples = build_failed_examples(result.failure_reasons)
    write_csv(examples, failed_examples_path)
    write_csv(result.event_windows, event_windows_path)
    write_csv(result.ml_dataset, ml_dataset_path)
    Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metadata_path).write_text(json.dumps(result.feature_metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown_report(summary: dict[str, Any], failures: pd.DataFrame, path: str | Path) -> None:
    """Write markdown diagnostic report."""

    lines = ["# Event Window Debug Report", "", "## Summary", ""]
    for key in sorted(summary):
        lines.append(f"- `{key}`: {summary[key]}")

    lines.extend(["", "## Top Failure Reasons", ""])
    if failures.empty:
        lines.append("- None")
    else:
        counts = failures["failure_reason"].value_counts().head(20)
        for reason, count in counts.items():
            lines.append(f"- `{reason}`: {count}")

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_failed_examples(failures: pd.DataFrame, per_reason: int = 5) -> pd.DataFrame:
    """Select a few failed examples per failure reason."""

    if failures.empty:
        return failures
    return failures.groupby("failure_reason", group_keys=False).head(per_reason).reset_index(drop=True)


def write_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a CSV file."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)


def date_to_string(value: Any) -> str | None:
    """Convert pandas timestamps to ISO date strings."""

    if value is None or pd.isna(value):
        return None
    return pd.to_datetime(value).date().isoformat()
