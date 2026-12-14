from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Iterable, Optional

from .schema import ExtractedEvent


FALSE_POSITIVE_TICKERS = {
    "HOSE",
    "HNX",
    "UPCOM",
    "VSD",
    "CTCP",
    "TNHH",
    "HDQT",
    "DHDC",
    "ĐHĐ",
    "HĐQ",
    "TPB",
}

TICKER_PATTERNS = [
    re.compile(r"^\s*([A-Z0-9]{3})\s*[:\-–]", re.MULTILINE),
    re.compile(r"\bMã\s+CK\s*[:\-]?\s*([A-Z0-9]{3})\b", re.IGNORECASE),
    re.compile(r"\bmã\s+chứng\s+khoán\s+([A-Z0-9]{3})\b", re.IGNORECASE),
    re.compile(r"\bmã\s+([A-Z0-9]{3})\b", re.IGNORECASE),
    re.compile(r"\((?:HOSE|HNX|UPCOM|UpCOM)\s*:\s*([A-Z0-9]{3})\)", re.IGNORECASE),
    re.compile(r"\bcổ\s+phiếu\s+([A-Z0-9]{3})\b", re.IGNORECASE),
]
EXCHANGE_RE = re.compile(r"\b(HOSE|HNX|UPCOM|UpCOM)\b", re.IGNORECASE)
PERCENT_RE = re.compile(r"(?:tỷ\s+lệ\s*)?(\d+(?:[,.]\d+)?)\s*%", re.IGNORECASE)
VND_PER_SHARE_RE = re.compile(
    r"([\d.]+(?:,\d+)?)\s*(?:đồng|dong|vnd)\s*/?\s*(?:cp|cổ\s+phiếu)?",
    re.IGNORECASE,
)
RECORD_DATE_RE = re.compile(r"ngày\s+đăng\s+ký\s+cuối\s+cùng[^\d]*(\d{1,2}/\d{1,2}/\d{4})", re.IGNORECASE)
EX_DATE_RE = re.compile(
    r"ngày\s+giao\s+dịch\s+không\s+hưởng\s+quyền[^\d]*(\d{1,2}/\d{1,2}/\d{4})",
    re.IGNORECASE,
)
PAYMENT_DATE_RE = re.compile(
    r"(?:ngày|thời\s+gian)\s+thanh\s+toán(?:\s+dự\s+kiến)?[^\d]*(\d{1,2}/\d{1,2}/\d{4})",
    re.IGNORECASE,
)
RIGHTS_RATIO_RE = re.compile(r"tỷ\s+lệ\s+(\d+\s*:\s*\d+)", re.IGNORECASE)
GENERIC_DATE_RE = re.compile(
    r"(?:ngày\s*)?(\d{1,2})[\/\-.](\d{1,2})(?:[\/\-.](\d{2,4}))?",
    re.IGNORECASE,
)
TEXTUAL_DATE_RE = re.compile(
    r"(?:ngày\s*)?(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+năm\s+(\d{4}))?",
    re.IGNORECASE,
)

EVENT_KEYWORDS = [
    "cổ tức",
    "chốt quyền",
    "ngày giao dịch không hưởng quyền",
    "ngày đăng ký cuối cùng",
    "quyền mua",
    "phát hành thêm",
    "chào bán",
    "thanh toán",
    "tỷ lệ",
]


def repair_mojibake(text: str) -> str:
    """Best-effort repair for UTF-8 text decoded as Windows-1252."""

    if not text:
        return ""
    try:
        repaired = text.encode("cp1252").decode("utf-8")
    except UnicodeError:
        return text
    return repaired if count_event_keywords(repaired) >= count_event_keywords(text) else text


def count_event_keywords(text: str) -> int:
    """Count event keywords in text."""

    lowered = text.lower()
    return sum(1 for keyword in EVENT_KEYWORDS if keyword in lowered)


def parse_vn_date(value: Optional[str], default_year: int | None = None) -> Optional[str]:
    """Parse common Vietnamese date formats into ISO date strings."""

    if not value:
        return None
    cleaned = value.strip()
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            pass
    match = GENERIC_DATE_RE.search(cleaned)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year_text = match.group(3)
        if year_text:
            year = int(year_text)
            if year < 100:
                year += 2000
        else:
            year = default_year
        if year:
            try:
                return datetime(year, month, day).date().isoformat()
            except ValueError:
                return None
    match = TEXTUAL_DATE_RE.search(cleaned)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3)) if match.group(3) else default_year
        if year:
            try:
                return datetime(year, month, day).date().isoformat()
            except ValueError:
                return None
    return None


def parse_number(value: str) -> Optional[float]:
    """Parse Vietnamese formatted numbers such as 2.500 or 12,5."""

    if not value:
        return None
    normalized = value.strip()
    if "." in normalized and "," in normalized:
        normalized = normalized.replace(".", "").replace(",", ".")
    elif "." in normalized:
        parts = normalized.split(".")
        if all(len(part) == 3 for part in parts[1:]):
            normalized = normalized.replace(".", "")
    elif "," in normalized:
        normalized = normalized.replace(",", ".")
    try:
        return float(normalized)
    except ValueError:
        return None


def extract_event_rule_based(source_url: str, text: str) -> ExtractedEvent:
    """Extract a single event candidate from one candidate block/sentence."""

    clean_text = repair_mojibake(text)
    ticker = detect_ticker(clean_text)
    return build_event(source_url=source_url, text=clean_text, ticker=ticker)


def extract_events_rule_based_article(
    source_url: str,
    article_text: str,
    title: str = "",
    ticker_universe: set[str] | None = None,
    source_published_date: str | None = None,
) -> list[dict]:
    """Extract corporate-action events from article blocks with ticker context propagation."""

    text = repair_mojibake(title + "\n" + article_text)
    blocks = split_event_blocks(text)
    current_ticker: str | None = None
    events: list[dict] = []
    default_year = infer_default_year(source_published_date, title, text)

    for index, block in enumerate(blocks):
        block_ticker = detect_ticker(block, ticker_universe=ticker_universe)
        if block_ticker:
            current_ticker = block_ticker
        if not has_event_signal(block):
            continue
        ticker = block_ticker or current_ticker
        if not ticker:
            continue
        context = build_block_context(blocks, index, ticker, ticker_universe=ticker_universe)
        event = build_event(source_url=source_url, text=context, ticker=ticker, default_year=default_year)
        if event.event_type == "unknown":
            continue
        event_dict = event.model_dump()
        event_dict = infer_missing_ex_right_date(
            event_dict,
            article_text=text,
            source_title=title,
            source_published_date=source_published_date,
            default_year=default_year,
        )
        event_dict = infer_missing_ticker(event_dict, text, title, ticker_universe=ticker_universe)
        if event_dict.get("ticker"):
            events.append(event_dict)

    return dedupe_events(events)


def split_event_blocks(text: str) -> list[str]:
    """Split an article into ticker/event-like blocks."""

    text = re.sub(r"(?=\n?\s*[A-Z0-9]{3}\s*[:\-–])", "\n", text)
    rough_parts = re.split(r"\n+|[•●]\s+|;\s+", text)
    blocks: list[str] = []
    buffer: list[str] = []

    for part in rough_parts:
        candidate = part.strip()
        if not candidate:
            continue
        starts_new_ticker = detect_ticker(candidate) is not None
        if starts_new_ticker and buffer:
            blocks.append(" ".join(buffer))
            buffer = [candidate]
        else:
            buffer.append(candidate)
        if len(" ".join(buffer)) > 900:
            blocks.append(" ".join(buffer))
            buffer = []

    if buffer:
        blocks.append(" ".join(buffer))
    return blocks


def build_block_context(
    blocks: list[str],
    index: int,
    ticker: str,
    ticker_universe: set[str] | None = None,
    lookahead: int = 2,
) -> str:
    """Join a block with following no-new-ticker blocks so dates are not separated."""

    parts = [blocks[index]]
    for next_index in range(index + 1, min(len(blocks), index + 1 + lookahead)):
        next_block = blocks[next_index]
        next_ticker = detect_ticker(next_block, ticker_universe=ticker_universe)
        if next_ticker and next_ticker != ticker:
            break
        parts.append(next_block)
    return " ".join(parts)


def infer_default_year(
    source_published_date: str | None,
    source_title: str = "",
    article_text: str = "",
) -> int | None:
    """Infer a default year for dates like 12/3."""

    for value in [source_published_date, source_title, article_text]:
        if not value:
            continue
        match = re.search(r"\b(20\d{2})\b", str(value))
        if match:
            return int(match.group(1))
    return None


def extract_labeled_dates(text: str, default_year: int | None = None) -> dict[str, Optional[str]]:
    """Extract ex-right, record, and payment dates from labeled Vietnamese text."""

    patterns = {
        "ex_right_date": [
            r"(?:ngày\s*)?(?:giao\s+dịch\s+không\s+hưởng\s+quyền|GDKHQ|chốt\s+quyền)[^\d]{0,40}("
            + date_capture_pattern()
            + ")",
            r"("
            + date_capture_pattern()
            + r")[^\.;]{0,80}(?:giao\s+dịch\s+không\s+hưởng\s+quyền|GDKHQ|chốt\s+quyền)",
        ],
        "record_date": [
            r"(?:ngày\s*)?(?:đăng\s+ký\s+cuối\s+cùng|ĐKCC|DKCC)[^\d]{0,40}("
            + date_capture_pattern()
            + ")",
            r"("
            + date_capture_pattern()
            + r")[^\.;]{0,80}(?:ngày\s+)?(?:đăng\s+ký\s+cuối\s+cùng|ĐKCC|DKCC)",
        ],
        "payment_date": [
            r"(?:ngày\s*)?(?:thanh\s+toán|thực\s+hiện)[^\d]{0,40}("
            + date_capture_pattern()
            + ")",
            r"("
            + date_capture_pattern()
            + r")[^\.;]{0,80}(?:ngày\s+)?(?:thanh\s+toán|thực\s+hiện)",
        ],
    }
    dates: dict[str, Optional[str]] = {
        "ex_right_date": None,
        "record_date": None,
        "payment_date": None,
    }
    for field, field_patterns in patterns.items():
        for pattern in field_patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                dates[field] = parse_vn_date(match.group(1), default_year=default_year)
                if dates[field]:
                    break
    return dates


def date_capture_pattern() -> str:
    """Return a permissive Vietnamese date capture pattern."""

    return (
        r"(?:ngày\s*)?\d{1,2}[\/\-.]\d{1,2}(?:[\/\-.]\d{2,4})?"
        r"|\d{1,2}\s+tháng\s+\d{1,2}(?:\s+năm\s+\d{4})?"
    )


def detect_ticker(text: str, ticker_universe: set[str] | None = None) -> Optional[str]:
    """Detect a likely Vietnamese 3-character ticker in a block."""

    for pattern in TICKER_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        ticker = normalize_ticker(match.group(1))
        if is_valid_ticker(ticker, ticker_universe):
            return ticker

    candidates = re.findall(r"\b[A-Z0-9]{3}\b", text)
    for candidate in candidates:
        ticker = normalize_ticker(candidate)
        if is_valid_ticker(ticker, ticker_universe):
            return ticker
    return None


def normalize_ticker(value: str | None) -> Optional[str]:
    """Normalize ticker symbol candidates."""

    if not value:
        return None
    ticker = value.strip().upper()
    ticker = re.sub(r"\.(HOSE|HNX|UPCOM)$", "", ticker)
    return ticker if re.fullmatch(r"[A-Z0-9]{3}", ticker) else None


def is_valid_ticker(ticker: str | None, ticker_universe: set[str] | None = None) -> bool:
    """Validate ticker against universe when available, otherwise use stop-list."""

    if not ticker:
        return False
    if ticker_universe:
        return ticker in ticker_universe
    return ticker not in FALSE_POSITIVE_TICKERS


def has_event_signal(text: str) -> bool:
    """Return True if text contains a corporate-action signal."""

    lowered = text.lower()
    return any(keyword in lowered for keyword in EVENT_KEYWORDS)


def detect_event_type(text: str) -> str:
    """Classify corporate action event type."""

    lowered = text.lower()
    has_cash = "tiền mặt" in lowered or "đồng" in lowered
    has_stock = "cổ phiếu" in lowered
    if "quyền mua" in lowered or "chào bán" in lowered or "phát hành thêm" in lowered:
        return "rights_issue"
    if "cổ tức" in lowered and has_cash and has_stock:
        return "mixed_dividend"
    if "cổ tức" in lowered and has_stock:
        return "stock_dividend"
    if "cổ tức" in lowered and has_cash:
        return "cash_dividend"
    return "unknown"


def build_event(source_url: str, text: str, ticker: str | None, default_year: int | None = None) -> ExtractedEvent:
    """Build an ExtractedEvent from one block."""

    event_type = detect_event_type(text)
    exchange = EXCHANGE_RE.search(text)
    percent = PERCENT_RE.search(text)
    rate = parse_number(percent.group(1)) / 100 if percent else None
    vnd = VND_PER_SHARE_RE.search(text)
    cash_per_share = parse_number(vnd.group(1)) if vnd else None
    dates = extract_labeled_dates(text, default_year=default_year)
    rights = RIGHTS_RATIO_RE.search(text)

    return ExtractedEvent(
        source_url=source_url,
        ticker=ticker,
        exchange=exchange.group(1).upper() if exchange else None,
        event_type=event_type,
        event_description=text[:300],
        ex_right_date=dates.get("ex_right_date"),
        record_date=dates.get("record_date"),
        payment_date=dates.get("payment_date"),
        cash_dividend_rate=rate if event_type in {"cash_dividend", "mixed_dividend"} else None,
        cash_dividend_per_share=cash_per_share if event_type in {"cash_dividend", "mixed_dividend"} else None,
        stock_dividend_rate=rate if event_type == "stock_dividend" else None,
        rights_ratio=rights.group(1).replace(" ", "") if rights else None,
        raw_evidence=text,
        confidence=0.7 if ticker else 0.2,
    )


def infer_missing_ticker(
    event: dict,
    article_text: str,
    source_title: str = "",
    ticker_universe: set[str] | None = None,
) -> dict:
    """Infer missing ticker from event block, title, or single-ticker article context."""

    if event.get("ticker"):
        return event
    evidence = str(event.get("event_description") or "")
    ticker = detect_ticker(evidence, ticker_universe=ticker_universe)
    if ticker:
        event["ticker"] = ticker
        return event

    title_tickers = extract_all_tickers(source_title, ticker_universe=ticker_universe)
    if len(title_tickers) == 1:
        event["ticker"] = title_tickers[0]
        return event

    article_tickers = extract_all_tickers(article_text, ticker_universe=ticker_universe)
    if len(article_tickers) == 1:
        event["ticker"] = article_tickers[0]
    return event


def infer_missing_ex_right_date(
    event: dict,
    article_text: str,
    source_title: str = "",
    source_published_date: str | None = None,
    default_year: int | None = None,
) -> dict:
    """Infer missing ex-right date from ticker block or record date."""

    if event.get("ex_right_date"):
        event["ex_right_date_inferred"] = False
        event["ex_right_date_source"] = "explicit"
        return event

    year = default_year or infer_default_year(source_published_date, source_title, article_text)
    ticker = event.get("ticker")
    if ticker:
        block = find_block_for_ticker(article_text, ticker)
        if block:
            dates = extract_labeled_dates(block, default_year=year)
            if dates.get("ex_right_date"):
                event["ex_right_date"] = dates["ex_right_date"]
                event["ex_right_date_inferred"] = False
                event["ex_right_date_source"] = "ticker_block"
                return event
            if not event.get("record_date") and dates.get("record_date"):
                event["record_date"] = dates["record_date"]

    if event.get("record_date"):
        record_dt = datetime.strptime(event["record_date"], "%Y-%m-%d").date()
        event["ex_right_date"] = (record_dt - timedelta(days=1)).isoformat()
        event["ex_right_date_inferred"] = True
        event["ex_right_date_source"] = "inferred_from_record_date"
    else:
        event["ex_right_date_inferred"] = False
        event["ex_right_date_source"] = None
    return event


def find_block_for_ticker(article_text: str, ticker: str) -> str | None:
    """Find the nearest article block containing ticker and event/date text."""

    blocks = split_event_blocks(article_text)
    for index, block in enumerate(blocks):
        if ticker in extract_all_tickers(block):
            return build_block_context(blocks, index, ticker)
    return None


def extract_all_tickers(text: str, ticker_universe: set[str] | None = None) -> list[str]:
    """Extract unique valid tickers from text."""

    found: list[str] = []
    for candidate in re.findall(r"\b[A-Z0-9]{3}\b", text):
        ticker = normalize_ticker(candidate)
        if is_valid_ticker(ticker, ticker_universe) and ticker not in found:
            found.append(ticker)
    for pattern in TICKER_PATTERNS:
        for match in pattern.finditer(text):
            ticker = normalize_ticker(match.group(1))
            if is_valid_ticker(ticker, ticker_universe) and ticker not in found:
                found.append(ticker)
    return found


def dedupe_events(events: Iterable[dict]) -> list[dict]:
    """Remove duplicate events from repeated article blocks."""

    seen: set[tuple] = set()
    deduped: list[dict] = []
    for event in events:
        key = (
            event.get("ticker"),
            event.get("event_type"),
            event.get("ex_right_date"),
            event.get("record_date"),
            event.get("payment_date"),
            event.get("event_description"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(event)
    return deduped
