"""Recover missing ex-right dates with conservative, auditable rules only."""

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

from src.extraction.rule_extractor import (
    extract_all_tickers,
    extract_labeled_dates,
    infer_default_year,
    repair_mojibake,
    split_event_blocks,
)
from src.storage.io_utils import read_jsonl

LOGGER = logging.getLogger(__name__)
GDKHQ_MARKERS = ["ngày giao dịch không hưởng quyền", "GDKHQ", "ngày GDKHQ"]
DKCC_MARKERS = ["ngày đăng ký cuối cùng", "ĐKCC", "DKCC"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recover missing ex-right dates without crawling or LLM calls.")
    parser.add_argument("--articles", type=Path, default=Path("data/raw/cafef_articles.jsonl"))
    parser.add_argument("--events", type=Path, default=Path("data/processed/extracted_events_validated.csv"))
    parser.add_argument("--prices", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_ticker(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    ticker = str(value).strip().upper()
    if "." in ticker:
        ticker = ticker.split(".", 1)[0]
    return ticker if len(ticker) == 3 else None


def load_article_map(path: Path) -> dict[str, dict[str, Any]]:
    articles = read_jsonl(path)
    return {str(article.get("url") or article.get("source_url")): article for article in articles}


def load_price_dates(path: Path) -> dict[str, list[pd.Timestamp]]:
    prices = pd.read_csv(path, usecols=["ticker", "date"])
    prices["ticker_norm"] = prices["ticker"].apply(normalize_ticker)
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    prices = prices.dropna(subset=["ticker_norm", "date"])
    return {
        ticker: group["date"].sort_values().drop_duplicates().tolist()
        for ticker, group in prices.groupby("ticker_norm")
    }


def previous_trading_day(price_dates: list[pd.Timestamp], record_date: str) -> str | None:
    parsed = pd.to_datetime(record_date, errors="coerce")
    if pd.isna(parsed):
        return None
    prior = [date for date in price_dates if date < parsed.normalize()]
    if not prior:
        return None
    return prior[-1].date().isoformat()


def has_marker(text: str, markers: list[str]) -> bool:
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in markers)


def find_ticker_blocks(article_text: str, ticker: str, ticker_universe: set[str]) -> list[str]:
    blocks = split_event_blocks(article_text)
    found: list[str] = []
    for block in blocks:
        tickers = extract_all_tickers(block, ticker_universe=ticker_universe)
        if ticker in tickers:
            found.append(block)
    return found


def recover_event(
    event: pd.Series,
    article: dict[str, Any] | None,
    ticker_universe: set[str],
    price_dates: dict[str, list[pd.Timestamp]],
) -> dict[str, Any]:
    row = event.to_dict()
    row.setdefault("ex_right_date_recovered", False)
    row.setdefault("date_recovery_confidence", "low")
    row.setdefault("recovery_notes", "")

    ticker = normalize_ticker(row.get("ticker"))
    row["ticker"] = ticker
    if not ticker or ticker not in price_dates:
        row["ex_right_date_source"] = row.get("ex_right_date_source") or "not_recovered"
        row["recovery_notes"] = "ticker missing or not found in price_data"
        return row

    parsed_existing = pd.to_datetime(row.get("ex_right_date"), errors="coerce")
    if not pd.isna(parsed_existing):
        row["ex_right_date_recovered"] = False
        row["date_recovery_confidence"] = "existing"
        row["recovery_notes"] = "existing ex_right_date is parseable"
        return row

    if not article:
        row["ex_right_date_source"] = "not_recovered"
        row["recovery_notes"] = "source article not found"
        return row

    title = repair_mojibake(str(article.get("title") or ""))
    body = repair_mojibake(str(article.get("raw_text") or article.get("body") or ""))
    article_text = f"{title}\n{body}"
    default_year = infer_default_year(article.get("published_date") or article.get("published_at"), title, article_text)
    blocks = find_ticker_blocks(article_text, ticker, ticker_universe)

    explicit_candidates: list[tuple[str, str]] = []
    record_candidates: list[tuple[str, str]] = []
    for block in blocks:
        dates = extract_labeled_dates(block, default_year=default_year)
        if has_marker(block, GDKHQ_MARKERS) and dates.get("ex_right_date"):
            explicit_candidates.append((dates["ex_right_date"], block))
        if has_marker(block, DKCC_MARKERS) and dates.get("record_date"):
            record_candidates.append((dates["record_date"], block))

    unique_explicit = sorted({date for date, _ in explicit_candidates})
    if len(unique_explicit) == 1:
        row["ex_right_date"] = unique_explicit[0]
        row["ex_right_date_recovered"] = True
        row["ex_right_date_inferred"] = False
        row["ex_right_date_source"] = "explicit_gdkhq_in_block"
        row["date_recovery_confidence"] = "high"
        row["recovery_notes"] = "unique GDKHQ date in ticker block"
        return row

    unique_record = sorted({date for date, _ in record_candidates})
    if len(unique_record) == 1:
        recovered = previous_trading_day(price_dates[ticker], unique_record[0])
        if recovered:
            row["record_date"] = row.get("record_date") or unique_record[0]
            row["ex_right_date"] = recovered
            row["ex_right_date_recovered"] = True
            row["ex_right_date_inferred"] = True
            row["ex_right_date_source"] = "previous_trading_day_from_record_date"
            row["date_recovery_confidence"] = "medium"
            row["recovery_notes"] = "unique DKCC date in ticker block; previous trading day from price_data"
            return row

    article_tickers = extract_all_tickers(article_text, ticker_universe=ticker_universe)
    if article_tickers == [ticker]:
        dates = extract_labeled_dates(article_text, default_year=default_year)
        if has_marker(article_text, GDKHQ_MARKERS) and dates.get("ex_right_date"):
            row["ex_right_date"] = dates["ex_right_date"]
            row["ex_right_date_recovered"] = True
            row["ex_right_date_inferred"] = False
            row["ex_right_date_source"] = "unique_ticker_article"
            row["date_recovery_confidence"] = "high"
            row["recovery_notes"] = "single-ticker article with explicit GDKHQ"
            return row
        if has_marker(article_text, DKCC_MARKERS) and dates.get("record_date"):
            recovered = previous_trading_day(price_dates[ticker], dates["record_date"])
            if recovered:
                row["record_date"] = row.get("record_date") or dates["record_date"]
                row["ex_right_date"] = recovered
                row["ex_right_date_recovered"] = True
                row["ex_right_date_inferred"] = True
                row["ex_right_date_source"] = "previous_trading_day_from_record_date"
                row["date_recovery_confidence"] = "medium"
                row["recovery_notes"] = "single-ticker article with unique DKCC; previous trading day"
                return row

    row["ex_right_date_source"] = "not_recovered"
    row["date_recovery_confidence"] = "low"
    row["recovery_notes"] = "no conservative ticker-date mapping found"
    return row


def write_report(recovered: pd.DataFrame, report_path: Path, candidates_path: Path) -> None:
    counts = recovered["date_recovery_confidence"].value_counts(dropna=False).to_dict()
    sources = recovered["ex_right_date_source"].value_counts(dropna=False).to_dict()
    lines = [
        "# Ex-Right Date Recovery Report",
        "",
        f"- total events: {len(recovered)}",
        f"- recovered events: {int(recovered['ex_right_date_recovered'].fillna(False).sum())}",
        f"- confidence counts: {counts}",
        f"- source counts: {sources}",
        "",
        "## Policy",
        "",
        "- high confidence: explicit GDKHQ in ticker block or single-ticker article.",
        "- medium confidence: previous trading day inferred from explicit DKCC/record date.",
        "- low confidence: not used for training.",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    candidate_columns = [
        "event_id",
        "ticker",
        "event_type",
        "ex_right_date",
        "record_date",
        "ex_right_date_recovered",
        "ex_right_date_source",
        "date_recovery_confidence",
        "recovery_notes",
        "source_url",
    ]
    available = [column for column in candidate_columns if column in recovered.columns]
    candidates_path.parent.mkdir(parents=True, exist_ok=True)
    recovered[available].to_csv(candidates_path, index=False, encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    output = Path("data/processed/extracted_events_validated_recovered.csv")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} exists. Re-run with --overwrite.")

    articles = load_article_map(args.articles)
    price_dates = load_price_dates(args.prices)
    ticker_universe = set(price_dates)
    events = pd.read_csv(args.events)
    if "event_id" not in events.columns:
        events["event_id"] = range(len(events))

    recovered_rows = []
    for _, event in events.iterrows():
        source_url = str(event.get("source_url") or "")
        recovered_rows.append(recover_event(event, articles.get(source_url), ticker_universe, price_dates))

    recovered = pd.DataFrame(recovered_rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    recovered.to_csv(output, index=False, encoding="utf-8")
    write_report(
        recovered,
        Path("reports/ex_right_date_recovery_report.md"),
        Path("reports/ex_right_date_recovery_candidates.csv"),
    )
    LOGGER.info("recovered events written: %s", output)
    LOGGER.info("confidence counts: %s", recovered["date_recovery_confidence"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
