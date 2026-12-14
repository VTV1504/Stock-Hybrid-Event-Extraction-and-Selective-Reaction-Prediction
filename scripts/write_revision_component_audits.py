"""Write extraction, Gemma, price-convention, and target-robustness audits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    """Generate documentation-only component audits from existing code/data."""

    events = pd.read_csv(ROOT / "data/processed/extracted_events_validated.csv", low_memory=False)
    recovered = pd.read_csv(ROOT / "data/processed/extracted_events_validated_recovered.csv", low_memory=False)
    prices = pd.read_csv(ROOT / "data/raw/price_data_real.csv", low_memory=False)
    articles = read_jsonl(ROOT / "data/raw/cafef_articles.jsonl")
    write_extraction_audit(events, recovered)
    write_gemma_audit()
    write_price_audit(prices)
    write_abnormal_return_audit(prices)
    write_article_timestamp_notes(articles)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_extraction_audit(events: pd.DataFrame, recovered: pd.DataFrame) -> None:
    statuses = events["validation_status"].value_counts(dropna=False).to_dict()
    extraction_methods = events.get("extraction_method", pd.Series(dtype=object)).value_counts(dropna=False).to_dict()
    date_sources = recovered.get("ex_right_date_source", pd.Series(dtype=object)).value_counts(dropna=False).head(12).to_dict()
    lines = [
        "# Event Extraction Validation Revision",
        "",
        "## Rule Parser",
        "",
        "The parser splits CafeF list/table text into blocks, detects a validated three-character Vietnamese ticker, propagates the current ticker only within the article/block sequence, rejects unknown event types, and extracts labeled ex-right, record, and payment dates. Ticker candidates are checked against the available price universe when supplied. Missing ticker inference is limited to local evidence, a unique title ticker, or a unique article ticker.",
        "",
        "Ex-right dates prioritize explicit GDKHQ labels. When absent, the recovery pipeline can use a ticker-local record date and records the inference source/confidence; low-confidence dates are not silently promoted.",
        "",
        "## Validation Rules",
        "",
        "Validation checks ticker presence, event-type vocabulary, ISO dates, ex-right <= record date, dividend-rate/value consistency, and event-specific required fields. Events are retained with valid/warning/invalid audit status rather than silently discarded.",
        "",
        f"- Validated rows: {len(events)}",
        f"- Validation statuses: `{statuses}`",
        f"- Extraction methods: `{extraction_methods}`",
        f"- Recovered rows: {len(recovered)}",
        f"- Ex-right date source distribution (top values): `{date_sources}`",
        "",
        "## Gold-Set Status",
        "",
        "No manually annotated gold set was found in the repository. Therefore ticker/event/date extraction precision, recall, and F1 are NOT AVAILABLE and must not be claimed. Existing validation-status counts measure rule consistency, not extraction accuracy against human ground truth.",
    ]
    (REPORTS / "event_extraction_validation_revision.md").write_text("\n".join(lines), encoding="utf-8")


def write_gemma_audit() -> None:
    lines = [
        "# Gemma Fallback Revision Audit",
        "",
        "## Invocation Policy",
        "",
        "The architecture is rule-first. Gemma is invoked only by LLM/fallback policy when rule extraction is missing important fields or fails validation; cached responses can be reused. The revision evaluation does not rerun Gemma.",
        "",
        "## Input and Schema",
        "",
        "The prompt uses title plus event-related snippets, truncates long input, requests JSON only, and supports multiple events. Expected fields include ticker, event type, corporate-action dates, dividend/rights terms, and confidence.",
        "",
        "## Acceptance Chain",
        "",
        "`LLM response -> JSON recovery/parser -> schema normalization -> event/date/economic validation -> valid/warning/invalid`. Raw model text is never treated as ground truth. Provider, model, policy context, and prompt content contribute to the cache key.",
        "",
        "## Failure Handling",
        "",
        "Connection, timeout, HTTP, malformed JSON, and missing-response errors raise explicit provider exceptions. The extractor logs a warning and falls back to the rule parser, so LLM availability does not control evaluation reproducibility.",
        "",
        "## Remaining Validation Gap",
        "",
        "There is no human gold set separating rule-only and Gemma-assisted extraction quality. No provider-specific precision/recall/F1 is reported.",
    ]
    (REPORTS / "gemma_fallback_revision.md").write_text("\n".join(lines), encoding="utf-8")


def write_price_audit(prices: pd.DataFrame) -> None:
    sources = prices["price_source"].value_counts(dropna=False).to_dict()
    duplicate_rows = int(prices.duplicated(["ticker", "date"], keep=False).sum())
    lines = [
        "# Adjusted versus Raw Price Audit Revision",
        "",
        f"- Rows: {len(prices)}",
        f"- Tickers: {prices['ticker'].nunique()}",
        f"- Sources: `{sources}`",
        f"- Explicit mock rows: {int(prices['is_mock_price'].astype(bool).sum())}",
        f"- Duplicate ticker/date rows: {duplicate_rows}",
        "",
        "The stored schema contains one OHLCV series per ticker/date and source metadata, but no explicit `adjusted_close`, `raw_close`, split factor, or corporate-action adjustment factor. The repository therefore cannot verify a dual raw-versus-adjusted convention from the exported file alone.",
        "",
        "The main revision experiment uses the existing real-price series exactly as stored and records its SHA-256 hash. A raw-versus-adjusted robustness comparison is BLOCKED because a second independently identified price convention is unavailable. No synthetic reconstruction is attempted.",
    ]
    (REPORTS / "adjusted_raw_price_audit_revision.md").write_text("\n".join(lines), encoding="utf-8")


def write_abnormal_return_audit(prices: pd.DataFrame) -> None:
    has_index = prices["ticker"].astype(str).str.upper().isin({"VNINDEX", "VN-INDEX", "^VNINDEX"}).any()
    lines = [
        "# Abnormal Return Robustness Revision",
        "",
        "## Current Target",
        "",
        "The controlling target is `AR_h = stock_return_h - market_return_h`, followed by the configured symmetric neutral zone. Future stock and market returns are target-only fields and are excluded from model features.",
        "",
        f"- Verified VNINDEX series present: {has_index}",
        "- Benchmark used by the current dataset when VNINDEX is absent: equal-weighted daily return proxy from the real priced universe.",
        "",
        "## Market-Model Robustness",
        "",
        "A per-event alpha/beta market-model abnormal return requires a stable benchmark series and a specified pre-event estimation window with sufficient observations. The current artifact has no verified VNINDEX ticker and the published methodology does not fix an alpha/beta estimation window. Implementing one now would change the target methodology after final-test access.",
        "",
        "Status: BLOCKED for this revision. No alpha/beta result is fabricated. The clean market-adjusted target and neutral-zone sensitivity remain the reported robustness evidence.",
    ]
    (REPORTS / "abnormal_return_robustness_revision.md").write_text("\n".join(lines), encoding="utf-8")


def write_article_timestamp_notes(articles: list[dict]) -> None:
    keys = set().union(*(row.keys() for row in articles)) if articles else set()
    timestamp_like = sorted(key for key in keys if "time" in key.lower() or "date" in key.lower() or "publish" in key.lower())
    path = REPORTS / "prediction_timestamp_audit.md"
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Prediction Timestamp Audit\n"
    addition = [
        "",
        "## Cached Article Field Audit",
        "",
        f"- Cached article records inspected: {len(articles)}",
        f"- Date/time-like keys present: `{timestamp_like}`",
        "- No consistently reliable intraday publication-time field was identified; daily after-close prediction remains the controlling interpretation.",
    ]
    path.write_text(existing.rstrip() + "\n" + "\n".join(addition) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
