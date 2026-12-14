"""Retrospective, offline rule-only replay on the cached article cohort.

This diagnostic is not a three-arm extraction ablation. It uses the current
real-price ticker universe and does not overwrite accepted datasets.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "camera_ready/audit/rule_only_replay"
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from src.extraction.rule_extractor import extract_events_rule_based_article
from src.event_validator import validate_events
from src.debug_event_window_builder import build_event_windows_with_debug, load_events, load_prices


def main() -> None:
    """Measure extraction/validation/window yield with zero model calls."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    articles = pd.read_json(ROOT / "data/raw/cafef_articles.jsonl", lines=True).to_dict("records")
    prices = load_prices(ROOT / "data/raw/price_data_real.csv")
    universe = set(prices.ticker.astype(str).str.strip().str.upper())
    start = perf_counter()
    records, progress, failures = [], [], []
    for index, article in enumerate(articles):
        text = article.get("raw_text") or "\n".join(str(article.get(k) or "") for k in ["title", "summary", "body"])
        title, url = str(article.get("title") or ""), str(article.get("url") or "")
        published = str(article.get("published_date") or article.get("published_at") or "")
        before = perf_counter()
        try:
            extracted = extract_events_rule_based_article(url, text, title, universe, published)
            validated = validate_events(extracted, source_text=text)
            retained = [e for e in validated if e.get("ticker") and e.get("event_type") != "unknown"]
            for event in retained:
                event.update(source_url=url, source_title=title, source_published_date=published,
                             extraction_method="rule_based", event_id=len(records))
                records.append(event)
            progress.append({"article_index": index, "source_url": url, "event_count": len(retained),
                             "seconds": perf_counter() - before})
        except Exception as exc:
            failures.append({"article_index": index, "source_url": url, "error": str(exc)})
        if (index + 1) % 100 == 0:
            logging.info("Rule-only replay: %d/%d articles, %d events", index + 1, len(articles), len(records))
    extraction_seconds = perf_counter() - start
    events = pd.DataFrame(records)
    events.to_csv(OUT / "events.csv", index=False)
    pd.DataFrame(progress).to_csv(OUT / "article_runtime.csv", index=False)
    pd.DataFrame(failures, columns=["article_index", "source_url", "error"]).to_csv(OUT / "article_errors.csv", index=False)
    normalized = load_events(OUT / "events.csv")
    window_start = perf_counter()
    windows, _, _ = build_event_windows_with_debug(normalized, prices)
    windows.to_csv(OUT / "windows_diagnostic.csv", index=False)
    parseable = pd.to_datetime(events.ex_right_date, errors="coerce").notna()
    summary = {"analysis_status": "retrospective_rule_only_replay_not_matched_ablation",
               "articles": len(articles), "article_errors": len(failures), "price_ticker_universe": len(universe),
               "events": len(events), "validation_status": events.validation_status.value_counts().to_dict(),
               "parseable_ex_right_date": int(parseable.sum()), "parse_rate": float(parseable.mean()),
               "window_rows": len(windows), "extraction_seconds": extraction_seconds,
               "window_seconds": perf_counter() - window_start, "llm_calls": 0,
               "separate_conservative_recovery_applied": False}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
