from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.event_validator import validate_events
from src.extraction.rule_extractor import extract_events_rule_based_article
from src.llm_extractor import extract_events_with_llm
from src.storage.io_utils import read_jsonl, write_jsonl


OUTPUT_JSONL = Path("data/processed/extracted_events_validated.jsonl")
OUTPUT_CSV = Path("data/processed/extracted_events_validated.csv")


def parse_args() -> argparse.Namespace:
    """Parse rebuild options."""

    parser = argparse.ArgumentParser(description="Rebuild validated events from cached CafeF articles.")
    parser.add_argument("--articles", default="data/raw/cafef_articles.jsonl")
    parser.add_argument("--price-data", default="data/raw/price_data.csv")
    parser.add_argument("--llm-policy", choices=["never", "fallback"], default="never")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Rebuild event extraction from cached article JSONL only."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    try:
        validate_overwrite([OUTPUT_JSONL, OUTPUT_CSV], args.overwrite)
        articles = read_jsonl(args.articles)
        ticker_universe = load_ticker_universe(args.price_data)
        rebuilt = rebuild_events(articles, ticker_universe=ticker_universe, llm_policy=args.llm_policy)
        write_jsonl(rebuilt, OUTPUT_JSONL)
        pd.DataFrame(rebuilt).to_csv(OUTPUT_CSV, index=False)
    except Exception as exc:
        logging.error("%s", exc)
        return 1

    log_summary(rebuilt)
    return 0


def validate_overwrite(paths: list[Path], overwrite: bool) -> None:
    """Prevent silent overwrite."""

    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"Output files already exist. Re-run with --overwrite:\n{formatted}")


def load_ticker_universe(price_path: str | Path) -> set[str]:
    """Load ticker universe from price_data.csv for ticker validation."""

    path = Path(price_path)
    if not path.exists():
        return set()
    prices = pd.read_csv(path, usecols=["ticker"])
    return {str(ticker).strip().upper() for ticker in prices["ticker"].dropna().unique()}


def rebuild_events(
    articles: list[dict[str, Any]],
    ticker_universe: set[str],
    llm_policy: str,
) -> list[dict[str, Any]]:
    """Run block-based rule extraction and optional LLM fallback on cached articles."""

    all_events: list[dict[str, Any]] = []
    for index, article in enumerate(articles, start=1):
        title = str(article.get("title", "") or "")
        source_url = str(article.get("url", "") or "")
        article_text = str(article.get("raw_text") or build_article_text(article))
        source_published_date = article.get("published_date")

        rule_events = extract_events_rule_based_article(
            source_url=source_url,
            article_text=article_text,
            title=title,
            ticker_universe=ticker_universe,
            source_published_date=str(source_published_date or ""),
        )
        validated = validate_events(rule_events, source_text=article_text)
        validated = [
            add_metadata(event, article, source_published_date, "rule_based")
            for event in validated
            if event.get("ticker") and event.get("event_type") != "unknown"
        ]

        if not validated and llm_policy == "fallback":
            logging.warning("Rule-based found no ticker event, trying LLM fallback for %s", source_url)
            llm_events = extract_events_with_llm(article_text=article_text, title=title, source_url=source_url)
            validated = [
                add_metadata(event, article, source_published_date, "llm_fallback")
                for event in llm_events
                if event.get("ticker") and event.get("event_type") != "unknown"
            ]

        all_events.extend(validated)
        if index % 25 == 0:
            logging.info("Processed %s/%s cached articles", index, len(articles))

    return all_events


def build_article_text(article: dict[str, Any]) -> str:
    """Build article text from cached article fields."""

    return "\n".join(
        str(article.get(field, "") or "")
        for field in ["title", "summary", "body"]
    )


def add_metadata(
    event: dict[str, Any],
    article: dict[str, Any],
    source_published_date: Any,
    extraction_method: str,
) -> dict[str, Any]:
    """Attach source metadata."""

    enriched = dict(event)
    enriched["extraction_method"] = extraction_method
    enriched["source_url"] = article.get("url")
    enriched["source_title"] = article.get("title")
    enriched["source_published_date"] = source_published_date
    return enriched


def log_summary(events: list[dict[str, Any]]) -> None:
    """Log rebuild summary."""

    total = len(events)
    with_ticker = sum(1 for event in events if event.get("ticker"))
    without_ticker = total - with_ticker
    missing_ratio = without_ticker / total if total else 0.0
    statuses = pd.Series([event.get("validation_status", "unknown") for event in events]).value_counts()

    logging.info("total events: %s", total)
    logging.info("events_with_ticker: %s", with_ticker)
    logging.info("events_without_ticker: %s", without_ticker)
    logging.info("missing ticker ratio: %.2f%%", missing_ratio * 100)
    logging.info(
        "valid/warning/invalid: %s/%s/%s",
        int(statuses.get("valid", 0)),
        int(statuses.get("warning", 0)),
        int(statuses.get("invalid", 0)),
    )
    logging.info("outputs: %s, %s", OUTPUT_JSONL, OUTPUT_CSV)


if __name__ == "__main__":
    raise SystemExit(main())
