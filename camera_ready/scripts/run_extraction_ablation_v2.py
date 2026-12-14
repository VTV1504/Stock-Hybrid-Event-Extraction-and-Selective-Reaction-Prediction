"""Run an isolated, bounded matched extraction pilot; never train a predictor."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from src.extraction.rule_extractor import extract_events_rule_based_article
from src.event_validator import validate_events
from src.llm_extractor import build_extraction_prompt, extract_json_text, normalize_event, prepare_article_text_for_prompt
from src.debug_event_window_builder import load_events, load_prices, build_event_windows_with_debug

OUT = ROOT / "camera_ready/v2/ablation"


def needs_llm(events: list[dict]) -> bool:
    """Mirror the existing gate without importing the pipeline/crawlers."""
    serious = ["invalid event_type", "must use yyyy-mm-dd", "ex_right_date should be before or equal to record_date", "should have"]
    return not events or any(e.get("event_type") == "unknown" or not e.get("ticker") or not e.get("ex_right_date")
        or e.get("validation_status") == "invalid" or any(h in str(e.get("validation_errors", [])).lower() for h in serious)
        for e in events)


def main() -> None:
    """Execute the frozen pilot with strict LLM-only failure accounting."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv(ROOT / ".env")
    plan = json.loads((ROOT / "camera_ready/v2/analysis_plan.json").read_text())["ablation"]
    OUT.mkdir(parents=True, exist_ok=True)
    endpoint = os.getenv("GEMMA_LOCAL_ENDPOINT", "http://127.0.0.1:11434/api/generate")
    if urlsplit(endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError("Pilot permits only the configured loopback server")
    model = os.getenv("GEMMA_LOCAL_MODEL", "gemma4:e2b")
    prices = load_prices(ROOT / "data/raw/price_data_real.csv")
    universe = set(prices.ticker_norm)
    articles = pd.read_json(ROOT / "camera_ready/v2/ablation_articles.jsonl", lines=True)
    records = {arm: [] for arm in plan["arms"]}
    ledger = []
    failures = 0
    with requests.Session() as session:
        session.trust_env = False
        try:
            response = session.get(endpoint.rsplit("/", 1)[0] + "/tags", timeout=5)
            response.raise_for_status()
            metadata = response.json()
        except requests.RequestException as error:
            metadata = {"error": str(error)}
        (OUT / "runtime_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for index, article in articles.iterrows():
            sample_id = article.sample_id
            snippet = prepare_article_text_for_prompt(str(article.raw_text), max_chars=plan["max_chars"])
            published = str(article.published_date)[:10]
            start = perf_counter()
            rule = extract_events_rule_based_article(article.url, snippet, article.title, universe, published)
            rule = validate_events([normalize_event(e) for e in rule], source_text=snippet)
            rule_seconds = perf_counter() - start
            gate = needs_llm(rule)
            prompt = build_extraction_prompt(snippet, article.title, article.url) + "\nSource publication date: " + published
            (OUT / f"{sample_id}.prompt.txt").write_text(prompt, encoding="utf-8")
            payload = {"model": model, "prompt": prompt, "stream": False, "options": {
                k: plan[k] for k in ["temperature", "top_p", "num_predict", "seed"]}}
            response_path = OUT / f"{sample_id}.response.json"
            llm, error, seconds, actual_calls, cached = [], "", 0.0, 0, False
            start = perf_counter()
            try:
                if response_path.exists():
                    raw = json.loads(response_path.read_text(encoding="utf-8"))
                    cached = True
                elif failures >= plan["stop_after_consecutive_failures"]:
                    raise RuntimeError("resource_stop_after_consecutive_failures; not attempted")
                else:
                    actual_calls = 1
                    response = session.post(endpoint, json=payload, timeout=plan["timeout_seconds"])
                    response.raise_for_status()
                    raw = response.json()
                    response_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
                if raw.get("done_reason") == "length":
                    raise ValueError("output_token_budget_exhausted; no partial event credit")
                parsed = json.loads(extract_json_text(raw["response"]))
                if not isinstance(parsed, dict) or not isinstance(parsed.get("events"), list):
                    raise ValueError("Expected an object with events array")
                if not all(isinstance(e, dict) for e in parsed["events"]):
                    raise ValueError("Non-object in events array")
                llm = validate_events([normalize_event(e) for e in parsed["events"]], source_text=snippet)
                failures = 0
            except (requests.RequestException, KeyError, TypeError, ValueError, RuntimeError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures += 1
            seconds = perf_counter() - start
            # This paired hybrid policy consumes the same deterministic LLM
            # response only when gated; it is not a second inference experiment.
            hybrid = (rule if error else llm) if gate else rule
            for arm, values in [("rule_only", rule), ("llm_only", llm), ("hybrid", hybrid)]:
                for event in values:
                    records[arm].append({**event, "source_url": article.url, "source_title": article.title,
                                        "source_published_date": published, "sample_id": sample_id,
                                        "event_id": len(records[arm]), "arm": arm})
            ledger.append({"sample_id": sample_id, "url": article.url, "snippet_chars": len(snippet),
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "hybrid_gate": gate,
                "rule_seconds": rule_seconds, "llm_seconds": seconds, "actual_llm_calls": actual_calls,
                "cached": cached, "llm_success": not bool(error), "error": error,
                "rule_events": len(rule), "llm_events": len(llm), "hybrid_events": len(hybrid)})
            pd.DataFrame(ledger).to_csv(OUT / "article_ledger.csv", index=False)
            logging.info("Pilot %d/%d: rule=%d llm=%d gate=%s error=%s", index+1, len(articles), len(rule), len(llm), gate, error[:160])
    summaries = []
    for arm, values in records.items():
        events = pd.DataFrame(values)
        path = OUT / f"{arm}_events.csv"
        events.to_csv(path, index=False)
        windows = pd.DataFrame()
        if len(events):
            normalized = load_events(path)
            windows, _, _ = build_event_windows_with_debug(normalized, prices)
        windows.to_csv(OUT / f"{arm}_windows.csv", index=False)
        statuses = events.validation_status.value_counts().to_dict() if len(events) else {}
        parseable = int(pd.to_datetime(events.ex_right_date, errors="coerce").notna().sum()) if len(events) else 0
        summaries.append({"arm": arm, "articles": len(articles), "events": len(events),
            "valid": statuses.get("valid", 0), "warning": statuses.get("warning", 0), "invalid": statuses.get("invalid", 0),
            "parseable_dates": parseable, "date_parse_rate": parseable / len(events) if len(events) else None,
            "usable_windows": len(windows), "route_equivalent_llm_requests": 0 if arm == "rule_only" else
                sum(r["hybrid_gate"] for r in ledger) if arm == "hybrid" else len(articles),
            "observed_rule_seconds": sum(r["rule_seconds"] for r in ledger) if arm != "llm_only" else 0,
            "paired_llm_seconds_not_cold_hybrid_runtime": sum(r["llm_seconds"] for r in ledger
                if arm == "llm_only" or (arm == "hybrid" and r["hybrid_gate"])),
            "llm_failures_in_route": sum(not r["llm_success"] for r in ledger if arm == "llm_only" or (arm == "hybrid" and r["hybrid_gate"]))})
    pd.DataFrame(summaries).to_csv(OUT / "arm_summary.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
