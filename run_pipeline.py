from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.cafef_listing_crawler import CafeFListingCrawler, article_links_to_dicts
from src.data_ingestion.cafef_article import crawl_urls_safe
from src.event_validator import validate_events
from src.llm_extractor import (
    build_extraction_prompt,
    cache_path,
    extract_events_with_llm,
    extract_relevant_snippets,
    fallback_rule_based_extract,
)
from src.llm_provider_factory import get_llm_provider
from src.preprocessing.text_cleaner import clean_vietnamese_text
from src.price_collector import (
    collect_price_data,
    normalize_tickers,
    save_price_data,
    validate_date_range,
)
from src.storage.io_utils import write_jsonl
from src.debug_event_window_builder import build_event_windows_with_debug, load_events, load_prices, write_csv
from src.ml_dataset_builder import build_ml_datasets, write_ml_outputs


SAMPLE_CAFEF_URL = (
    "https://cafef.vn/lich-chot-quyen-co-tuc-9-3-13-3-mot-cong-ty-chung-khoan-"
    "lan-chot-co-tuc-tien-mat-cao-nhat-25-188260307225725314.chn"
)
SMOKE_TICKERS = ["FPT", "VNM"]
SNIPPET_CHAR_LIMIT_DEFAULT = 3000
PROGRESS_EVERY = 25

OUTPUT_PATHS = [
    Path("data/raw/cafef_article_links.csv"),
    Path("data/raw/cafef_articles.jsonl"),
    Path("data/raw/price_data.csv"),
    Path("data/raw/price_data.jsonl"),
    Path("data/processed/extracted_events_rule_first.jsonl"),
    Path("data/processed/extracted_events_llm_raw.jsonl"),
    Path("data/processed/extracted_events_validated.jsonl"),
    Path("data/processed/extracted_events_validated.csv"),
    Path("data/processed/tickers_from_events.txt"),
    Path("data/processed/tickers_from_events.csv"),
    Path("data/processed/event_windows.csv"),
    Path("data/processed/ml_dataset.csv"),
]

SERIOUS_VALIDATION_ERROR_HINTS = [
    "invalid event_type",
    "must use yyyy-mm-dd",
    "ex_right_date should be before or equal to record_date",
    "should have",
]


@dataclass
class ExtractionStats:
    """Summary counters for hybrid extraction."""

    articles_processed: int = 0
    rule_based_articles: int = 0
    llm_articles: int = 0
    llm_calls: int = 0
    llm_cache_hits: int = 0
    rule_based_valid_events: int = 0
    llm_valid_events: int = 0
    total_seconds: float = 0.0


@dataclass
class PipelineStats:
    """Top-level pipeline counters."""

    listing_pages_scanned: int = 0
    article_urls_found: int = 0
    articles_crawled: int = 0
    article_errors: int = 0
    events_total: int = 0
    events_valid: int = 0
    events_warning: int = 0
    events_invalid: int = 0
    unique_tickers: int = 0
    price_rows: int = 0
    event_window_rows: int = 0
    ml_dataset_rows: int = 0


def parse_args() -> argparse.Namespace:
    """Parse command line options for the full or smoke pipeline."""

    parser = argparse.ArgumentParser(description="Run CafeF event and price data pipeline.")
    parser.add_argument("--mode", default="full", choices=["smoke", "full"], help="Pipeline mode.")
    parser.add_argument("--start-date", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end-date", help="End date in YYYY-MM-DD format.")
    parser.add_argument("--source", default="cafef", choices=["cafef"], help="News source.")
    parser.add_argument("--max-pages", type=int, default=100, help="Maximum listing pages per CafeF section.")
    parser.add_argument("--max-articles", type=int, default=None, help="Optional cap on article URLs.")
    parser.add_argument(
        "--tickers",
        default="",
        help="Optional comma/space separated tickers. Only used as smoke override.",
    )
    parser.add_argument(
        "--fallback-sample-url",
        action="store_true",
        help="Legacy smoke fallback. Full mode never uses the sample URL.",
    )
    parser.add_argument(
        "--extractor",
        default=None,
        choices=["rule_based", "llm"],
        help="Legacy extractor selector. rule_based maps to --llm-policy never; llm maps to always.",
    )
    parser.add_argument(
        "--extractor-type",
        dest="extractor",
        choices=["rule_based", "llm"],
        help="Alias for --extractor.",
    )
    parser.add_argument(
        "--llm-policy",
        default=None,
        choices=["never", "always", "fallback"],
        help="LLM usage policy. Default fallback runs rule-based first and calls LLM only for hard articles.",
    )
    parser.add_argument("--max-llm-calls", type=int, default=None, help="Maximum LLM calls per run.")
    parser.add_argument("--llm-max-chars", type=int, default=SNIPPET_CHAR_LIMIT_DEFAULT)
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting output files.")
    parser.add_argument("--resume-from", choices=["prices"], default=None, help="Resume from real price collection only.")
    parser.add_argument("--price-source", choices=["vnstock", "fireant"], default="vnstock", help="Price source for resume mode.")
    parser.add_argument("--max-workers", type=int, default=4, help="Parallel workers for price collection.")
    return parser.parse_args()


def main() -> None:
    """Run the selected pipeline mode end to end."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.perf_counter()
    args = parse_args()

    try:
        start_date, end_date = prompt_missing_date_range(args.start_date, args.end_date)
        if args.resume_from == "prices":
            run_resume_from_prices(args, start_date, end_date)
            return
        validate_output_safety(OUTPUT_PATHS, overwrite=args.overwrite)
    except ValueError as exc:
        logging.error("%s", exc)
        return

    llm_policy = resolve_llm_policy(args.extractor, args.llm_policy)
    logging.info("Pipeline mode: %s", args.mode)
    logging.info("LLM policy: %s", llm_policy)
    if llm_policy == "always":
        logging.warning("LLM always mode can be very slow. Use it only for small runs.")

    stats = PipelineStats()
    article_urls = collect_article_urls(
        mode=args.mode,
        start_date=start_date,
        end_date=end_date,
        max_pages=args.max_pages,
        max_articles=args.max_articles,
        stats=stats,
    )
    if not article_urls:
        logging.warning("No article URLs found. Stopping before extraction.")
        write_empty_outputs()
        log_pipeline_summary(stats, time.perf_counter() - started)
        return

    articles, article_errors = crawl_urls_safe(article_urls)
    articles = [add_article_raw_text(article) for article in articles]
    write_jsonl(articles, "data/raw/cafef_articles.jsonl")
    stats.articles_crawled = len(articles)
    stats.article_errors = len(article_errors)
    logging.info("Articles crawled successfully: %s", len(articles))
    logging.info("Article crawl errors: %s", len(article_errors))

    rule_first, llm_raw, validated, extraction_stats = extract_events(
        articles=articles,
        llm_policy=llm_policy,
        max_llm_calls=args.max_llm_calls,
        llm_max_chars=args.llm_max_chars,
    )
    save_extraction_outputs(rule_first, llm_raw, validated)
    update_event_stats(stats, validated)
    log_extraction_summary(extraction_stats)

    build_ticker_outputs(validated, mode=args.mode, smoke_ticker_input=args.tickers)
    tickers = read_tickers_from_file("data/processed/tickers_from_events.csv")
    stats.unique_tickers = len(tickers)
    logging.info("Unique tickers: %s", stats.unique_tickers)
    if not tickers:
        logging.warning("No tickers found. Price, window, and ML dataset steps skipped.")
        log_pipeline_summary(stats, time.perf_counter() - started)
        return

    price_data = collect_prices_for_tickers(tickers, start_date, end_date, allow_mock=args.mode == "smoke")
    save_price_data(price_data)
    stats.price_rows = len(price_data)
    logging.info("Price rows saved: %s", stats.price_rows)

    event_windows = build_event_windows(validated, price_data)
    save_dataframe(event_windows, "data/processed/event_windows.csv")
    stats.event_window_rows = len(event_windows)
    logging.info("Event windows rows: %s", stats.event_window_rows)

    ml_dataset = build_ml_dataset(event_windows, validated)
    save_dataframe(ml_dataset, "data/processed/ml_dataset.csv")
    stats.ml_dataset_rows = len(ml_dataset)
    logging.info("ML dataset rows: %s", stats.ml_dataset_rows)
    log_pipeline_summary(stats, time.perf_counter() - started)


def run_resume_from_prices(args: argparse.Namespace, start_date: str, end_date: str) -> None:
    """Collect real prices and rebuild only downstream windows/features."""

    logging.info("Resume mode: prices")
    logging.info("Price source: %s", args.price_source)
    if args.price_source not in {"vnstock", "fireant"}:
        raise ValueError(f"Unsupported price source: {args.price_source}")

    script_name = "scripts/collect_vnstock_prices.py" if args.price_source == "vnstock" else "scripts/collect_fireant_prices.py"
    cmd = [
        sys.executable,
        script_name,
        "--start-date",
        start_date,
        "--end-date",
        end_date,
        "--max-workers",
        str(args.max_workers),
    ]
    if args.overwrite:
        cmd.append("--overwrite")
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, "scripts/validate_real_price_data.py", "--prices", "data/raw/price_data_real.csv"], check=True)

    real_prices = Path("data/raw/price_data_real.csv")
    if not real_prices.exists():
        raise FileNotFoundError("Real price output not found: data/raw/price_data_real.csv")
    price_frame = pd.read_csv(real_prices)
    if price_frame.empty:
        raise ValueError("Real price output is empty; downstream rebuild skipped.")
    if "is_mock_price" in price_frame.columns and price_frame["is_mock_price"].astype(str).str.lower().isin({"true", "1"}).any():
        raise ValueError("Real price file contains is_mock_price=true rows; refusing downstream rebuild.")
    price_frame.to_csv("data/raw/price_data.csv", index=False, encoding="utf-8")

    events_path = Path("data/processed/extracted_events_validated_recovered.csv")
    if not events_path.exists():
        events_path = Path("data/processed/extracted_events_validated.csv")
    events = load_events(events_path)
    prices = load_prices(real_prices)
    windows, failures, summary = build_event_windows_with_debug(events, prices)
    full, binary, metadata = build_ml_datasets(windows, prices, label_threshold=0.0)
    write_csv(windows, "data/processed/event_windows.csv")
    write_csv(failures, "reports/event_window_failure_reasons.csv")
    write_ml_outputs(full, binary, metadata)
    subprocess.run([sys.executable, "scripts/debug_label_generation.py"], check=True)
    logging.info("Real price rows: %s", len(price_frame))
    logging.info("Event windows rows: %s", len(windows))
    logging.info("ML dataset full rows: %s", len(full))
    logging.info("ML dataset binary rows: %s", len(binary))
    if "label_3d_binary" in binary.columns:
        logging.info("Label distribution: %s", binary["label_3d_binary"].value_counts(dropna=False).to_dict())
    logging.info("Window summary: %s", summary)


def prompt_missing_date_range(start_date: str | None, end_date: str | None) -> tuple[str, str]:
    """Read missing date arguments from stdin and validate the date range."""

    start = start_date or input("Nhap start_date (YYYY-MM-DD): ").strip()
    end = end_date or input("Nhap end_date (YYYY-MM-DD): ").strip()
    validate_date_range(start, end)
    return start, end


def validate_output_safety(paths: Iterable[Path], overwrite: bool) -> None:
    """Prevent silent overwrites unless explicitly requested."""

    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(str(path) for path in existing)
        raise ValueError(
            "Output files already exist. Re-run with --overwrite or move/delete these files:\n"
            f"{formatted}"
        )


def collect_article_urls(
    mode: str,
    start_date: str,
    end_date: str,
    max_pages: int,
    max_articles: int | None,
    stats: PipelineStats,
) -> list[str]:
    """Collect article URLs for smoke or full mode."""

    if mode == "smoke":
        urls = [SAMPLE_CAFEF_URL]
        save_article_links(
            [
                {
                    "title": "Smoke CafeF sample article",
                    "url": SAMPLE_CAFEF_URL,
                    "published_date": None,
                    "source_listing_url": "smoke",
                }
            ]
        )
        stats.article_urls_found = len(urls)
        logging.info("Smoke mode article URLs: %s", len(urls))
        return urls

    crawler = CafeFListingCrawler()
    links, crawl_stats = crawler.crawl(start_date, end_date, max_pages=max_pages)
    if max_articles is not None:
        links = links[:max_articles]
    link_dicts = article_links_to_dicts(links)
    save_article_links(link_dicts)

    stats.listing_pages_scanned = crawl_stats.pages_scanned
    stats.article_urls_found = len(links)
    logging.info("Listing pages scanned: %s", crawl_stats.pages_scanned)
    logging.info("Article URLs found: %s", len(links))
    logging.info("Candidate articles found by keyword: %s", crawl_stats.candidate_count)
    logging.info("Articles after date filter: %s", crawl_stats.date_filtered_count)
    logging.info("Duplicate article URLs skipped: %s", crawl_stats.duplicate_count)
    logging.info("Listing page errors: %s", crawl_stats.error_count)
    return [link.url for link in links]


def save_article_links(links: list[dict[str, str | None]]) -> None:
    """Persist discovered CafeF article links to CSV."""

    save_dataframe(
        pd.DataFrame(links, columns=["title", "url", "published_date", "source_listing_url"]),
        "data/raw/cafef_article_links.csv",
    )


def add_article_raw_text(article: dict[str, Any]) -> dict[str, Any]:
    """Add raw_text and published_date aliases expected by downstream steps."""

    updated = dict(article)
    raw_text = "\n".join(
        str(updated.get(field, "") or "")
        for field in ["title", "summary", "body"]
    )
    updated["raw_text"] = clean_vietnamese_text(raw_text)
    updated["published_date"] = normalize_article_date(updated.get("published_at"))
    return updated


def normalize_article_date(value: Any) -> str | None:
    """Best-effort conversion of article published_at to YYYY-MM-DD."""

    if not value:
        return None
    text = str(value)
    for fmt in ("%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:16], fmt).date().isoformat()
        except ValueError:
            continue
    for fmt in ("%d-%m-%Y",):
        try:
            return datetime.strptime(text[:10], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def resolve_llm_policy(extractor: str | None, llm_policy: str | None) -> str:
    """Resolve legacy extractor flags into the current LLM policy."""

    if llm_policy:
        return llm_policy
    if extractor == "rule_based":
        return "never"
    if extractor == "llm":
        return "always"
    return "fallback"


def extract_events(
    articles: list[dict[str, Any]],
    llm_policy: str,
    max_llm_calls: int | None,
    llm_max_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], ExtractionStats]:
    """Extract events with rule-first / LLM-fallback policy."""

    rule_first: list[dict[str, Any]] = []
    llm_raw: list[dict[str, Any]] = []
    final_validated: list[dict[str, Any]] = []
    stats = ExtractionStats()
    provider = get_llm_provider() if llm_policy in {"always", "fallback"} else None

    for index, article in enumerate(articles, start=1):
        started = time.perf_counter()
        stats.articles_processed += 1
        text = str(article.get("raw_text") or build_article_text(article))
        title = str(article.get("title", ""))
        source_url = str(article.get("url", ""))
        source_published_date = article.get("published_date")

        rule_events = fallback_rule_based_extract(text, title=title, source_url=source_url)
        rule_validated = validate_events(rule_events, source_text=text)
        rule_validated = [
            add_event_metadata(event, "rule_based", article, source_published_date)
            for event in rule_validated
        ]
        rule_first.extend(rule_validated)
        stats.rule_based_articles += 1
        stats.rule_based_valid_events += count_status(rule_validated, "valid")

        use_llm = should_call_llm(rule_validated, llm_policy)
        if use_llm:
            llm_text = build_llm_article_text(title, text, max_chars=llm_max_chars)
            cache_context = build_llm_cache_context(
                article_url=source_url,
                article_text=llm_text,
                llm_policy=llm_policy,
            )
            cache_hit = provider is not None and cache_exists(llm_text, title, source_url, provider, cache_context)
            if cache_hit:
                stats.llm_cache_hits += 1
            elif max_llm_calls is not None and stats.llm_calls >= max_llm_calls:
                logging.warning("Max LLM calls reached (%s). Using rule-based output for %s", max_llm_calls, source_url)
                use_llm = False

        if use_llm:
            stats.llm_articles += 1
            if not cache_hit:
                stats.llm_calls += 1
            llm_events = extract_events_with_llm(
                article_text=llm_text,
                title=title,
                source_url=source_url,
                provider=provider,
                cache_context=cache_context,
            )
            method = "llm_always" if llm_policy == "always" else "llm_fallback"
            llm_events = [
                add_event_metadata(event, method, article, source_published_date)
                for event in llm_events
            ]
            llm_raw.extend([strip_validation_fields(event) for event in llm_events])
            final_validated.extend(llm_events)
            stats.llm_valid_events += count_status(llm_events, "valid")
        elif rule_validated:
            final_validated.extend(rule_validated)
        else:
            logging.warning("No events extracted for article: %s", source_url)

        stats.total_seconds += time.perf_counter() - started
        if index % PROGRESS_EVERY == 0:
            logging.info("Processed %s/%s articles", index, len(articles))

    return rule_first, llm_raw, final_validated, stats


def build_article_text(article: dict[str, Any]) -> str:
    """Build article text from standard fields."""

    return clean_vietnamese_text(
        str(article.get("title", "") or "")
        + "\n"
        + str(article.get("summary", "") or "")
        + "\n"
        + str(article.get("body", "") or "")
    )


def should_call_llm(events: list[dict[str, Any]], llm_policy: str) -> bool:
    """Decide if LLM should run for the article."""

    if llm_policy == "never":
        return False
    if llm_policy == "always":
        return True
    if not events:
        return True
    return any(event_needs_llm(event) for event in events)


def event_needs_llm(event: dict[str, Any]) -> bool:
    """Return True if a rule-based event is incomplete or invalid enough for LLM fallback."""

    errors = [str(error).lower() for error in event.get("validation_errors", [])]
    return any(
        [
            event.get("event_type") == "unknown",
            not event.get("ticker"),
            not event.get("ex_right_date"),
            event.get("validation_status") == "invalid",
            any(any(hint in error for hint in SERIOUS_VALIDATION_ERROR_HINTS) for error in errors),
        ]
    )


def build_llm_article_text(title: str, article_text: str, max_chars: int) -> str:
    """Build compact LLM text from title and relevant snippets."""

    snippets = extract_relevant_snippets(article_text)
    compact = clean_vietnamese_text(title + "\n" + "\n".join(snippets))
    if not compact.strip():
        compact = clean_vietnamese_text(title + "\n" + article_text)
    return compact[:max_chars]


def build_llm_cache_context(article_url: str, article_text: str, llm_policy: str) -> str:
    """Build cache context from article URL, snippet hash, and LLM policy."""

    import hashlib

    snippet_hash = hashlib.sha256(article_text.encode("utf-8")).hexdigest()
    return f"article_url={article_url}\nllm_policy={llm_policy}\nsnippet_hash={snippet_hash}"


def cache_exists(
    article_text: str,
    title: str,
    source_url: str,
    provider: Any,
    cache_context: str,
) -> bool:
    """Check if the LLM response cache exists for this article/model/policy."""

    prompt = build_extraction_prompt(article_text=article_text, title=title, source_url=source_url)
    return cache_path(prompt, provider=provider, cache_context=cache_context).exists()


def add_event_metadata(
    event: dict[str, Any],
    extraction_method: str,
    article: dict[str, Any],
    source_published_date: Any,
) -> dict[str, Any]:
    """Attach source and extraction metadata to an event."""

    enriched = dict(event)
    enriched["extraction_method"] = extraction_method
    enriched["source_url"] = article.get("url")
    enriched["source_title"] = article.get("title")
    enriched["source_published_date"] = source_published_date
    return enriched


def strip_validation_fields(event: dict[str, Any]) -> dict[str, Any]:
    """Remove validation fields for raw extraction outputs."""

    return {
        key: value
        for key, value in event.items()
        if key not in {"validation_status", "validation_errors"}
    }


def save_extraction_outputs(
    rule_first: list[dict[str, Any]],
    llm_raw: list[dict[str, Any]],
    validated: list[dict[str, Any]],
) -> None:
    """Persist extraction outputs."""

    write_jsonl(rule_first, "data/processed/extracted_events_rule_first.jsonl")
    write_jsonl(llm_raw, "data/processed/extracted_events_llm_raw.jsonl")
    write_jsonl(validated, "data/processed/extracted_events_validated.jsonl")
    save_dataframe(pd.DataFrame(validated), "data/processed/extracted_events_validated.csv")


def update_event_stats(stats: PipelineStats, events: list[dict[str, Any]]) -> None:
    """Update event validation counters."""

    stats.events_total = len(events)
    stats.events_valid = count_status(events, "valid")
    stats.events_warning = count_status(events, "warning")
    stats.events_invalid = count_status(events, "invalid")


def count_status(events: list[dict[str, Any]], status: str) -> int:
    """Count events by validation status."""

    return sum(1 for event in events if event.get("validation_status") == status)


def build_ticker_outputs(
    validated_events: list[dict[str, Any]],
    mode: str,
    smoke_ticker_input: str,
) -> list[str]:
    """Create ticker files from validated events; smoke mode may use sample tickers."""

    tickers = normalize_tickers(
        str(event.get("ticker") or "")
        for event in validated_events
        if event.get("ticker") and event.get("validation_status") != "invalid"
    )
    if mode == "smoke" and not tickers:
        tickers = parse_ticker_input(smoke_ticker_input) or SMOKE_TICKERS

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/processed/tickers_from_events.txt").write_text("\n".join(tickers), encoding="utf-8")
    save_dataframe(pd.DataFrame({"ticker": tickers}), "data/processed/tickers_from_events.csv")
    return tickers


def read_tickers_from_file(path: str | Path) -> list[str]:
    """Read ticker symbols from the processed ticker CSV."""

    ticker_path = Path(path)
    if not ticker_path.exists():
        return []
    frame = pd.read_csv(ticker_path)
    if "ticker" not in frame.columns:
        return []
    return normalize_tickers(str(value) for value in frame["ticker"].dropna().tolist())


def parse_ticker_input(raw_value: str) -> list[str]:
    """Parse ticker input separated by commas or whitespace."""

    return normalize_tickers(raw_value.replace(",", " ").split())


def collect_prices_for_tickers(
    tickers: list[str],
    start_date: str,
    end_date: str,
    allow_mock: bool = False,
) -> pd.DataFrame:
    """Collect prices ticker by ticker so one failure does not stop the run."""

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        try:
            frame = collect_price_data([ticker], start_date, end_date, allow_mock=allow_mock)
        except Exception as exc:
            logging.warning("Price collection failed for ticker %s: %s", ticker, exc)
            continue
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "volume", "price_source", "is_mock_price"])
    return pd.concat(frames, ignore_index=True)


def build_event_windows(events: list[dict[str, Any]], price_data: pd.DataFrame) -> pd.DataFrame:
    """Build event windows around ex_right_date and compute future labels."""

    if price_data.empty:
        return pd.DataFrame()

    prices = price_data.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    rows: list[dict[str, Any]] = []

    for event in events:
        if event.get("validation_status") == "invalid":
            continue
        ticker = event.get("ticker")
        ex_right_date = event.get("ex_right_date")
        if not ticker or not ex_right_date:
            continue
        event_date = pd.to_datetime(ex_right_date, errors="coerce")
        if pd.isna(event_date):
            continue

        ticker_prices = prices[prices["ticker"] == ticker].reset_index(drop=True)
        future_prices = ticker_prices[ticker_prices["date"] >= event_date]
        if future_prices.empty:
            continue
        anchor_index = int(future_prices.index[0])
        anchor = ticker_prices.loc[anchor_index]

        row = dict(event)
        row["event_date"] = ex_right_date
        row["adjusted_event_date"] = anchor["date"].date().isoformat()
        row["close_a"] = anchor["close"]
        row["volume_a"] = anchor["volume"]

        for offset in [1, 3, 5]:
            target_index = anchor_index + offset
            if target_index < len(ticker_prices):
                target = ticker_prices.loc[target_index]
                ret = (float(target["close"]) / float(anchor["close"])) - 1.0
                row[f"post_return_{offset}d"] = ret
                row[f"close_a_plus_{offset}d"] = target["close"]
            else:
                row[f"post_return_{offset}d"] = None
                row[f"close_a_plus_{offset}d"] = None

        row["label_3d"] = label_from_return(row.get("post_return_3d"))
        rows.append(row)

    return pd.DataFrame(rows)


def label_from_return(value: Any) -> int | None:
    """Create the primary 3-day label from post-event return."""

    if value is None or pd.isna(value):
        return None
    return 1 if float(value) > 0 else 0


def build_ml_dataset(event_windows: pd.DataFrame, events: list[dict[str, Any]]) -> pd.DataFrame:
    """Build ML-ready dataset without future return columns as input features."""

    if event_windows.empty:
        return pd.DataFrame()

    forbidden_prefixes = ("post_return_", "close_a_plus_")
    forbidden_exact = {"label_3d"}
    dataset = event_windows.copy()
    feature_columns = [
        column
        for column in dataset.columns
        if not column.startswith(forbidden_prefixes) and column not in forbidden_exact
    ]
    ordered = feature_columns + ["label_3d"]
    return dataset[ordered].dropna(subset=["label_3d"])


def save_dataframe(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a dataframe to CSV, ensuring the parent directory exists."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)


def write_empty_outputs() -> None:
    """Create empty core output files when no articles are found."""

    write_jsonl([], "data/raw/cafef_articles.jsonl")
    write_jsonl([], "data/processed/extracted_events_rule_first.jsonl")
    write_jsonl([], "data/processed/extracted_events_llm_raw.jsonl")
    write_jsonl([], "data/processed/extracted_events_validated.jsonl")
    save_dataframe(pd.DataFrame(), "data/processed/extracted_events_validated.csv")
    Path("data/processed/tickers_from_events.txt").write_text("", encoding="utf-8")
    save_dataframe(pd.DataFrame({"ticker": []}), "data/processed/tickers_from_events.csv")
    save_dataframe(pd.DataFrame(), "data/raw/price_data.csv")
    write_jsonl([], "data/raw/price_data.jsonl")
    save_dataframe(pd.DataFrame(), "data/processed/event_windows.csv")
    save_dataframe(pd.DataFrame(), "data/processed/ml_dataset.csv")


def log_extraction_summary(stats: ExtractionStats) -> None:
    """Log hybrid extraction performance counters."""

    avg_seconds = stats.total_seconds / stats.articles_processed if stats.articles_processed else 0.0
    logging.info("Articles processed by rule-based: %s", stats.rule_based_articles)
    logging.info("Articles requiring LLM fallback/always: %s", stats.llm_articles)
    logging.info("LLM calls actual: %s", stats.llm_calls)
    logging.info("LLM cache hits: %s", stats.llm_cache_hits)
    logging.info("Valid events from rule-based: %s", stats.rule_based_valid_events)
    logging.info("Valid events from LLM fallback/always: %s", stats.llm_valid_events)
    logging.info("Average extraction time per article: %.2fs", avg_seconds)


def log_pipeline_summary(stats: PipelineStats, elapsed_seconds: float) -> None:
    """Log final pipeline summary."""

    logging.info("Pipeline summary")
    logging.info("Listing pages scanned: %s", stats.listing_pages_scanned)
    logging.info("Article URLs found: %s", stats.article_urls_found)
    logging.info("Articles crawled successfully: %s", stats.articles_crawled)
    logging.info("Events extracted: %s", stats.events_total)
    logging.info("Events valid/warning/invalid: %s/%s/%s", stats.events_valid, stats.events_warning, stats.events_invalid)
    logging.info("Unique tickers: %s", stats.unique_tickers)
    logging.info("Price rows: %s", stats.price_rows)
    logging.info("Event windows rows: %s", stats.event_window_rows)
    logging.info("ML dataset rows: %s", stats.ml_dataset_rows)
    logging.info("Total runtime: %.2fs", elapsed_seconds)


if __name__ == "__main__":
    main()
