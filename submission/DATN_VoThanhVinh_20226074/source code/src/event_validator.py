from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable, Optional


ALLOWED_EVENT_TYPES = {
    "cash_dividend",
    "stock_dividend",
    "mixed_dividend",
    "rights_issue",
    "public_offering",
    "unknown",
}

DATE_FIELDS = ["announcement_date", "ex_right_date", "record_date", "payment_date"]
RATE_TOLERANCE = 0.0001
MONEY_TOLERANCE = 1.0


def validate_event(event: dict[str, Any], source_text: str = "") -> dict[str, Any]:
    """Validate one extracted event and return it with validation metadata."""

    validated = dict(event)
    errors: list[str] = []
    critical_errors: list[str] = []

    event_type = validated.get("event_type")
    if event_type not in ALLOWED_EVENT_TYPES:
        critical_errors.append(f"Invalid event_type: {event_type}")
    if not validated.get("ticker"):
        errors.append("ticker is required for event-price matching")
    if not validated.get("ex_right_date"):
        errors.append("ex_right_date is required for event window building")

    for field in DATE_FIELDS:
        value = validated.get(field)
        if value and not is_iso_date(str(value)):
            critical_errors.append(f"{field} must use YYYY-MM-DD format: {value}")

    ex_right_date = parse_iso_date(validated.get("ex_right_date"))
    record_date = parse_iso_date(validated.get("record_date"))
    if ex_right_date and record_date and ex_right_date > record_date:
        critical_errors.append("ex_right_date should be before or equal to record_date")

    errors.extend(validate_event_logic(validated))
    errors.extend(validate_text_numeric_consistency(validated, source_text))
    errors.extend(critical_errors)

    if critical_errors:
        status = "invalid"
    elif errors:
        status = "warning"
    else:
        status = "valid"

    validated["validation_status"] = status
    validated["validation_errors"] = errors
    return validated


def validate_events(events: Iterable[dict[str, Any]], source_text: str = "") -> list[dict[str, Any]]:
    """Validate multiple extracted events."""

    return [validate_event(event, source_text=source_text) for event in events]


def validate_event_logic(event: dict[str, Any]) -> list[str]:
    """Validate required fields implied by the event type."""

    errors: list[str] = []
    event_type = event.get("event_type")

    if event_type == "cash_dividend" and not any(
        [event.get("cash_dividend_rate"), event.get("cash_dividend_per_share")]
    ):
        errors.append("cash_dividend should have cash_dividend_rate or cash_dividend_per_share")

    if event_type == "stock_dividend" and event.get("stock_dividend_rate") is None:
        errors.append("stock_dividend should have stock_dividend_rate")

    if event_type == "rights_issue" and not any([event.get("rights_ratio"), event.get("issue_price")]):
        errors.append("rights_issue should have rights_ratio or issue_price")

    return errors


def validate_text_numeric_consistency(event: dict[str, Any], source_text: str) -> list[str]:
    """Compare extracted rates and cash values against obvious values in source text."""

    if not source_text:
        return []

    errors: list[str] = []
    cash_rate = to_float(event.get("cash_dividend_rate"))
    if cash_rate is not None:
        expected_rates = extract_percent_rates(source_text)
        if expected_rates and not any(close(cash_rate, expected) for expected in expected_rates):
            errors.append(
                f"cash_dividend_rate={cash_rate} does not match percentage values in text: {expected_rates}"
            )

    stock_rate = to_float(event.get("stock_dividend_rate"))
    if stock_rate is not None:
        expected_rates = extract_percent_rates(source_text)
        if expected_rates and not any(close(stock_rate, expected) for expected in expected_rates):
            errors.append(
                f"stock_dividend_rate={stock_rate} does not match percentage values in text: {expected_rates}"
            )

    cash_per_share = to_float(event.get("cash_dividend_per_share"))
    if cash_per_share is not None:
        expected_values = extract_vnd_per_share_values(source_text)
        if expected_values and not any(
            abs(cash_per_share - expected) <= MONEY_TOLERANCE for expected in expected_values
        ):
            errors.append(
                "cash_dividend_per_share="
                f"{cash_per_share} does not match VND/share values in text: {expected_values}"
            )

    return errors


def extract_percent_rates(text: str) -> list[float]:
    """Extract percentage values from text as decimal rates, e.g. 25% -> 0.25."""

    rates: list[float] = []
    for match in re.finditer(r"(\d+(?:[,.]\d+)?)\s*%", text):
        value = parse_vietnamese_number(match.group(1))
        if value is not None:
            rates.append(value / 100)
    return unique_floats(rates)


def extract_vnd_per_share_values(text: str) -> list[float]:
    """Extract likely VND/share cash values from Vietnamese text."""

    values: list[float] = []
    patterns = [
        r"([\d.]+(?:,\d+)?)\s*(?:dong|vnd|đồng)\s*/\s*(?:cp|cổ phiếu)",
        r"(?:nhận|duoc nhan|được nhận)\s+([\d.]+(?:,\d+)?)\s*(?:dong|vnd|đồng)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            value = parse_vietnamese_number(match.group(1))
            if value is not None:
                values.append(value)
    return unique_floats(values)


def parse_vietnamese_number(value: str) -> Optional[float]:
    """Parse a Vietnamese formatted number such as 2.500 or 12,5."""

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


def is_iso_date(value: str) -> bool:
    """Return True when value is a valid YYYY-MM-DD date."""

    return parse_iso_date(value) is not None


def parse_iso_date(value: Any) -> Optional[datetime]:
    """Parse a YYYY-MM-DD date value."""

    if not value:
        return None
    try:
        return datetime.strptime(str(value), "%Y-%m-%d")
    except ValueError:
        return None


def to_float(value: Any) -> Optional[float]:
    """Convert numeric values to float, preserving nulls."""

    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def close(left: float, right: float) -> bool:
    """Compare extracted rates with a small tolerance."""

    return abs(left - right) <= RATE_TOLERANCE


def unique_floats(values: Iterable[float]) -> list[float]:
    """Return unique float values while preserving order."""

    unique: list[float] = []
    for value in values:
        if not any(abs(value - existing) <= RATE_TOLERANCE for existing in unique):
            unique.append(value)
    return unique
