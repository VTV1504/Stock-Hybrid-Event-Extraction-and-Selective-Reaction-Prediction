from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Protocol

from src.event_validator import validate_events
from src.extraction.rule_extractor import extract_events_rule_based_article
from src.preprocessing.text_cleaner import clean_vietnamese_text


LOGGER = logging.getLogger(__name__)

ALLOWED_EVENT_TYPES = {
    "cash_dividend",
    "stock_dividend",
    "mixed_dividend",
    "rights_issue",
    "public_offering",
    "unknown",
}

EVENT_SCHEMA_FIELDS = [
    "ticker",
    "exchange",
    "company_name",
    "event_type",
    "event_description",
    "announcement_date",
    "ex_right_date",
    "record_date",
    "payment_date",
    "cash_dividend_rate",
    "cash_dividend_per_share",
    "stock_dividend_rate",
    "rights_ratio",
    "issue_price",
    "confidence",
]

EVENT_KEYWORDS = [
    "cổ tức",
    "chốt quyền",
    "ngày giao dịch không hưởng quyền",
    "ngày đăng ký cuối cùng",
    "quyền mua",
    "phát hành",
    "tỷ lệ",
    "thanh toán",
    "đồng/cp",
    "cổ phiếu",
]

MAX_ARTICLE_CHARS = 2800
LLM_CACHE_DIR = Path("data/cache/llm_extractions")


class LLMProvider(Protocol):
    """Interface for replaceable LLM providers."""

    def extract_events(self, prompt: str) -> str:
        """Return raw JSON text for extracted events."""


class UnconfiguredLLMProvider:
    """Placeholder provider used until an actual LLM integration is configured."""

    def extract_events(self, prompt: str) -> str:
        """Raise a clear error so callers can safely fall back."""

        raise RuntimeError("No LLM provider configured")


def extract_events_with_llm(
    article_text: str,
    title: str = "",
    source_url: str = "",
    provider: LLMProvider | None = None,
    cache_context: str | None = None,
) -> list[dict[str, Any]]:
    """Extract structured events with an LLM, falling back to rule-based extraction."""

    selected_provider = provider or get_configured_provider()
    prompt = build_extraction_prompt(article_text=article_text, title=title, source_url=source_url)

    try:
        raw_response = load_cached_response(prompt, provider=selected_provider, cache_context=cache_context)
        if raw_response is None:
            raw_response = selected_provider.extract_events(prompt)
            save_cached_response(
                prompt,
                raw_response,
                provider=selected_provider,
                cache_context=cache_context,
            )

        parsed_events = parse_llm_response(raw_response)
        normalized_events = [normalize_event(event) for event in parsed_events]
        return validate_events(normalized_events, source_text=article_text)
    except Exception as exc:
        LOGGER.warning("LLM extraction failed, falling back to rule-based extractor: %s", exc)

    fallback_events = fallback_rule_based_extract(
        article_text=article_text,
        title=title,
        source_url=source_url,
    )
    return validate_events(fallback_events, source_text=article_text)


def get_configured_provider() -> LLMProvider:
    """Load the configured provider lazily to avoid import cycles."""

    from src.llm_provider_factory import get_llm_provider

    return get_llm_provider()


def build_extraction_prompt(article_text: str, title: str = "", source_url: str = "") -> str:
    """Build a short, strict Vietnamese prompt optimized for small local models."""

    compact_text = prepare_article_text_for_prompt(article_text)
    schema_example = {
        "events": [
            {
                "ticker": None,
                "exchange": None,
                "company_name": None,
                "event_type": "unknown",
                "event_description": None,
                "announcement_date": None,
                "ex_right_date": None,
                "record_date": None,
                "payment_date": None,
                "cash_dividend_rate": None,
                "cash_dividend_per_share": None,
                "stock_dividend_rate": None,
                "rights_ratio": None,
                "issue_price": None,
                "confidence": 0.0,
            }
        ]
    }

    return f"""
Bạn là bộ trích xuất dữ liệu sự kiện tài chính từ tin tức tiếng Việt.
Chỉ trả về JSON hợp lệ. Không markdown. Không giải thích. Không thêm text ngoài JSON.

Sự kiện cần nhận diện: cổ tức tiền mặt, cổ tức cổ phiếu, cổ tức hỗn hợp, quyền mua, chào bán/phát hành thêm cho cổ đông hiện hữu.
Nếu bài có nhiều mã cổ phiếu, trả nhiều phần tử trong mảng events.
Nếu không có sự kiện phù hợp, trả đúng: {{"events": []}}
Không dự đoán giá cổ phiếu. Không phân tích cảm xúc.
Chỉ lấy thông tin tường minh; không chắc thì điền null và giảm confidence.
Mỗi event phải có ticker nếu văn bản có mã cổ phiếu. Nếu không xác định được ticker cho event thì không trả event đó, hoặc chỉ trả với confidence rất thấp.

event_type chỉ được là: cash_dividend, stock_dividend, mixed_dividend, rights_issue, public_offering, unknown.
Ngày dùng YYYY-MM-DD hoặc null. 25% -> 0.25. 2.500 đồng/cp -> 2500.

Schema bắt buộc:
{json.dumps(schema_example, ensure_ascii=False, indent=2)}

Tiêu đề: {title}
URL nguồn: {source_url}

Văn bản:
{compact_text}
""".strip()


def prepare_article_text_for_prompt(article_text: str, max_chars: int = MAX_ARTICLE_CHARS) -> str:
    """Keep only event-like snippets and bound the prompt size."""

    text = clean_vietnamese_text(article_text)
    if len(text) <= max_chars:
        return text

    snippets = extract_relevant_snippets(text)
    compact = "\n".join(snippets) if snippets else text
    return compact[:max_chars]


def extract_relevant_snippets(article_text: str) -> list[str]:
    """Extract event-related sentences/paragraphs for LLM fallback."""

    text = clean_vietnamese_text(article_text)
    parts = re.split(r"\n+|(?<=[.!?。])\s+", text)
    snippets: list[str] = []
    seen: set[str] = set()

    for part in parts:
        candidate = part.strip()
        if len(candidate) < 20:
            continue
        lowered = candidate.lower()
        if any(keyword in lowered for keyword in EVENT_KEYWORDS) and candidate not in seen:
            snippets.append(candidate)
            seen.add(candidate)
    return snippets


def parse_llm_response(raw_response: str) -> list[dict[str, Any]]:
    """Parse raw LLM output, recovering JSON from code fences or extra text."""

    json_text = extract_json_text(raw_response)
    parsed = json.loads(json_text)

    if isinstance(parsed, dict) and isinstance(parsed.get("events"), list):
        raw_events = parsed["events"]
    elif isinstance(parsed, list):
        raw_events = parsed
    elif isinstance(parsed, dict):
        raw_events = [parsed]
    else:
        raise ValueError("LLM response must be a JSON object or array")

    return [item for item in raw_events if isinstance(item, dict)]


def extract_json_text(raw_response: str) -> str:
    """Extract the most likely JSON object/array from model output."""

    text = raw_response.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    for opening, closing in [("{", "}"), ("[", "]")]:
        extracted = extract_balanced_json(text, opening, closing)
        if extracted:
            return extracted

    raise ValueError("Could not extract valid JSON from LLM response")


def extract_balanced_json(text: str, opening: str, closing: str) -> str | None:
    """Return the first balanced JSON-looking object or array in text."""

    start = text.find(opening)
    if start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                candidate = text[start : index + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    return None
    return None


def fallback_rule_based_extract(article_text: str, title: str = "", source_url: str = "") -> list[dict[str, Any]]:
    """Use the existing rule-based extractor when LLM extraction is unavailable."""

    text = clean_vietnamese_text(article_text)
    events = extract_events_rule_based_article(source_url=source_url, article_text=text, title=title)
    return [normalize_event(event) for event in events]


def normalize_event(event: dict[str, Any]) -> dict[str, Any]:
    """Normalize arbitrary extractor output to the fixed event schema."""

    event_type = normalize_event_type(event.get("event_type"))
    normalized = {field: event.get(field) for field in EVENT_SCHEMA_FIELDS}
    normalized["event_type"] = event_type
    normalized["confidence"] = normalize_confidence(event.get("confidence"))
    return normalized


def normalize_event_type(value: Any) -> str:
    """Map unsupported event types to the fixed schema."""

    event_type = str(value or "unknown")
    if event_type in ALLOWED_EVENT_TYPES:
        return event_type
    if event_type in {"bonus_share", "other"}:
        return "unknown"
    return "unknown"


def normalize_confidence(value: Any) -> float:
    """Normalize confidence to a float in [0, 1]."""

    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = 0.0
    return max(0.0, min(1.0, confidence))


def cache_key(prompt: str, provider: LLMProvider | None = None, cache_context: str | None = None) -> str:
    """Build a stable cache key from article/policy/model context when available."""

    model = str(getattr(provider, "model", "unconfigured"))
    basis = cache_context if cache_context is not None else prompt
    return hashlib.sha256(f"{model}\n{basis}".encode("utf-8")).hexdigest()


def cache_path(
    prompt: str,
    provider: LLMProvider | None = None,
    cache_context: str | None = None,
) -> Path:
    """Return the cache path for a prompt."""

    return LLM_CACHE_DIR / f"{cache_key(prompt, provider=provider, cache_context=cache_context)}.txt"


def load_cached_response(
    prompt: str,
    provider: LLMProvider | None = None,
    cache_context: str | None = None,
) -> str | None:
    """Read a cached LLM response if present."""

    path = cache_path(prompt, provider=provider, cache_context=cache_context)
    if not path.exists():
        return None
    LOGGER.info("Using cached LLM extraction: %s", path)
    return path.read_text(encoding="utf-8")


def save_cached_response(
    prompt: str,
    raw_response: str,
    provider: LLMProvider | None = None,
    cache_context: str | None = None,
) -> None:
    """Persist a raw LLM response for repeatable local runs."""

    LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path(prompt, provider=provider, cache_context=cache_context).write_text(
        raw_response,
        encoding="utf-8",
    )
