from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.debug_event_window_builder import rebuild_event_windows_and_features, write_outputs
from src.event_validator import validate_events
from src.extraction.rule_extractor import extract_events_rule_based_article, extract_all_tickers, repair_mojibake
from src.storage.io_utils import read_jsonl, write_jsonl


EVENTS_JSONL = Path("data/processed/extracted_events_validated.jsonl")
EVENTS_CSV = Path("data/processed/extracted_events_validated.csv")
DATE_REPORT = Path("reports/ex_right_date_debug_report.md")
DATE_FAILED_EXAMPLES = Path("reports/ex_right_date_failed_examples.csv")


def parse_args() -> argparse.Namespace:
    """Parse rebuild arguments."""

    parser = argparse.ArgumentParser(
        description="Rebuild rule-based events, date diagnostics, event windows, and ML features from cached files."
    )
    parser.add_argument("--articles", default="data/raw/cafef_articles.jsonl")
    parser.add_argument("--prices", default="data/raw/price_data.csv")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Run date-aware rebuild without crawling, LLM, or price collection."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    try:
        validate_inputs(args.articles, args.prices)
        validate_overwrite(args.overwrite)
        articles = read_jsonl(args.articles)
        ticker_universe = load_ticker_universe(args.prices)
        events = rebuild_events_from_articles(articles, ticker_universe)
        write_jsonl(events, EVENTS_JSONL)
        pd.DataFrame(events).to_csv(EVENTS_CSV, index=False)
        write_ex_right_date_debug(events, articles, DATE_REPORT, DATE_FAILED_EXAMPLES)

        result = rebuild_event_windows_and_features(EVENTS_CSV, args.prices)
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

    log_summary(events, result.debug_summary)
    return 0


def validate_inputs(articles_path: str | Path, prices_path: str | Path) -> None:
    """Ensure required cached inputs exist."""

    for path in [Path(articles_path), Path(prices_path)]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")


def validate_overwrite(overwrite: bool) -> None:
    """Prevent silent overwrite."""

    outputs = [
        EVENTS_JSONL,
        EVENTS_CSV,
        DATE_REPORT,
        DATE_FAILED_EXAMPLES,
        Path("reports/event_window_debug_report.md"),
        Path("reports/event_window_failure_reasons.csv"),
        Path("reports/event_window_failed_examples.csv"),
        Path("data/processed/event_windows.csv"),
        Path("data/processed/ml_dataset.csv"),
        Path("data/processed/ml_feature_metadata.json"),
    ]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"Output files already exist. Re-run with --overwrite:\n{formatted}")


def load_ticker_universe(price_path: str | Path) -> set[str]:
    """Load ticker universe from price data."""

    prices = pd.read_csv(price_path, usecols=["ticker"])
    return {str(ticker).strip().upper() for ticker in prices["ticker"].dropna().unique()}


def rebuild_events_from_articles(articles: list[dict[str, Any]], ticker_universe: set[str]) -> list[dict[str, Any]]:
    """Rebuild events using improved block/date rule extractor only."""

    rebuilt: list[dict[str, Any]] = []
    for index, article in enumerate(articles, start=1):
        title = str(article.get("title", "") or "")
        source_url = str(article.get("url", "") or "")
        source_published_date = article.get("published_date") or article.get("published_at")
        article_text = str(article.get("raw_text") or build_article_text(article))
        events = extract_events_rule_based_article(
            source_url=source_url,
            article_text=article_text,
            title=title,
            ticker_universe=ticker_universe,
            source_published_date=str(source_published_date or ""),
        )
        validated = validate_events(events, source_text=article_text)
        for event in validated:
            if not event.get("ticker") or event.get("event_type") == "unknown":
                continue
            event["extraction_method"] = "rule_based"
            event["source_url"] = source_url
            event["source_title"] = title
            event["source_published_date"] = source_published_date
            rebuilt.append(event)
        if index % 25 == 0:
            logging.info("Processed %s/%s cached articles", index, len(articles))
    return rebuilt


def build_article_text(article: dict[str, Any]) -> str:
    """Build article text from cached fields."""

    return "\n".join(str(article.get(field, "") or "") for field in ["title", "summary", "body"])


def write_ex_right_date_debug(
    events: list[dict[str, Any]],
    articles: list[dict[str, Any]],
    report_path: Path,
    examples_path: Path,
) -> None:
    """Write debug report for missing/unparseable ex_right_date."""

    article_by_url = {article.get("url"): article for article in articles}
    rows: list[dict[str, Any]] = []
    counters = {
        "total_events": len(events),
        "ex_right_date_null": 0,
        "ex_right_date_empty_string": 0,
        "ex_right_date_nonstandard_text": 0,
        "ex_right_date_maybe_record_or_payment": 0,
        "event_description_has_date_but_ex_right_date_null": 0,
        "source_title_has_date_but_ex_right_date_null": 0,
    }

    for event_id, event in enumerate(events):
        value = event.get("ex_right_date")
        parsed = pd.to_datetime(value, errors="coerce", format="%Y-%m-%d")
        if value and not pd.isna(parsed):
            continue

        if value is None or pd.isna(value):
            counters["ex_right_date_null"] += 1
        elif str(value).strip() == "":
            counters["ex_right_date_empty_string"] += 1
        else:
            counters["ex_right_date_nonstandard_text"] += 1
        if event.get("record_date") or event.get("payment_date"):
            counters["ex_right_date_maybe_record_or_payment"] += 1

        description = str(event.get("event_description") or "")
        title = str(event.get("source_title") or "")
        if contains_date(description):
            counters["event_description_has_date_but_ex_right_date_null"] += 1
        if contains_date(title):
            counters["source_title_has_date_but_ex_right_date_null"] += 1

        article = article_by_url.get(event.get("source_url"), {})
        raw_text = repair_mojibake(str(article.get("raw_text") or build_article_text(article)))
        rows.append(
            {
                "event_id": event_id,
                "ticker": event.get("ticker"),
                "event_type": event.get("event_type"),
                "event_description": description,
                "ex_right_date": value,
                "record_date": event.get("record_date"),
                "payment_date": event.get("payment_date"),
                "source_title": title,
                "source_url": event.get("source_url"),
                "raw_text_snippet": find_snippet(raw_text, str(event.get("ticker") or ""), description),
            }
        )

    examples = pd.DataFrame(rows)
    examples_path.parent.mkdir(parents=True, exist_ok=True)
    examples.to_csv(examples_path, index=False)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Ex-right Date Debug Report", "", "## Summary", ""]
    for key, value in counters.items():
        lines.append(f"- `{key}`: {value}")
    lines.append(f"- `failed_examples_rows`: {len(examples)}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def contains_date(text: str) -> bool:
    """Return True if text contains a Vietnamese date-like token."""

    return bool(
        pd.notna(text)
        and (
            pd.Series([text]).str.contains(r"\d{1,2}[\/\-.]\d{1,2}", regex=True).iloc[0]
            or pd.Series([text]).str.contains(r"\d{1,2}\s+tháng\s+\d{1,2}", regex=True, case=False).iloc[0]
        )
    )


def find_snippet(article_text: str, ticker: str, description: str, size: int = 500) -> str:
    """Find a short raw-text snippet around ticker or event description."""

    haystack = article_text
    needles = [ticker, description[:80]]
    for needle in needles:
        if not needle:
            continue
        idx = haystack.find(needle)
        if idx >= 0:
            start = max(0, idx - size // 2)
            end = min(len(haystack), idx + size // 2)
            return haystack[start:end]
    return haystack[:size]


def log_summary(events: list[dict[str, Any]], window_summary: dict[str, Any]) -> None:
    """Log requested rebuild summary."""

    total = len(events)
    with_ticker = sum(1 for event in events if event.get("ticker"))
    with_ex = sum(1 for event in events if event.get("ex_right_date"))
    with_record = sum(1 for event in events if event.get("record_date"))
    inferred = sum(1 for event in events if event.get("ex_right_date_inferred") is True)
    parse_fail = total - with_ex

    logging.info("total events: %s", total)
    logging.info("events_with_ticker: %s", with_ticker)
    logging.info("events_with_ex_right_date: %s", with_ex)
    logging.info("events_with_record_date: %s", with_record)
    logging.info("ex_right_date_inferred_count: %s", inferred)
    logging.info("ex_right_date_parse_fail: %s", parse_fail)
    logging.info("event windows built: %s", window_summary.get("final_window_rows_expected", 0))
    logging.info("ml_dataset rows built: %s", window_summary.get("ml_dataset_rows", 0))


if __name__ == "__main__":
    raise SystemExit(main())
