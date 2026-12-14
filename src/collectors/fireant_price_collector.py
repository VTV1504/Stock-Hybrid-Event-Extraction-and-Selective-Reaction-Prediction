from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "https://api.fireant.vn/symbols/{symbol}/historical-quotes"
PRICE_SOURCE = "fireant"
OUTPUT_COLUMNS = [
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "price_source",
    "is_mock_price",
]


@dataclass
class FireAntPriceCollector:
    """Fetch daily OHLCV quotes from FireAnt JSON API."""

    endpoint_template: str = DEFAULT_ENDPOINT
    timeout: int = 30
    max_retries: int = 3
    backoff_seconds: float = 1.0
    page_limit: int = 1000
    session: requests.Session | None = None
    bearer_token: str | None = None

    def __post_init__(self) -> None:
        if self.session is None:
            self.session = requests.Session()
        token = self.bearer_token or os.getenv("FIREANT_BEARER_TOKEN") or os.getenv("FIREANT_TOKEN")
        self.session.headers.update(
            {
                "Accept": "application/json, text/plain, */*",
                "User-Agent": "event-stock-pipeline/1.0",
                "Referer": "https://fireant.vn/",
            }
        )
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def fetch_prices(self, ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
        """Fetch all available daily OHLCV rows for one ticker in a date range."""

        ticker = ticker.strip().upper()
        rows: list[dict[str, Any]] = []
        offset = 0
        while True:
            payload = self._request_page(ticker=ticker, end_date=end_date, offset=offset)
            if not payload:
                break
            page = normalize_fireant_rows(payload, ticker=ticker)
            if page.empty:
                break
            rows.extend(page.to_dict(orient="records"))

            oldest = pd.to_datetime(page["date"], errors="coerce").min()
            if not pd.isna(oldest) and oldest.date() < start_date:
                break
            if len(payload) < self.page_limit:
                break
            offset += self.page_limit

        if not rows:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        frame = pd.DataFrame(rows)
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.date
        frame = frame.dropna(subset=["date", "close"])
        frame = frame[(frame["date"] >= start_date) & (frame["date"] <= end_date)]
        frame = frame.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date"])
        frame["date"] = frame["date"].astype(str)
        frame["price_source"] = PRICE_SOURCE
        frame["is_mock_price"] = False
        return frame[OUTPUT_COLUMNS].reset_index(drop=True)

    def _request_page(self, ticker: str, end_date: date, offset: int) -> list[dict[str, Any]]:
        """Request one paginated FireAnt historical quote page with retries."""

        url = self.endpoint_template.format(symbol=ticker)
        params = {
            "endDate": datetime.combine(end_date, datetime.min.time()).isoformat(),
            "offset": offset,
            "limit": self.page_limit,
        }
        last_error: Exception | None = None
        assert self.session is not None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                if response.status_code in {401, 403}:
                    raise RuntimeError(
                        "FireAnt API denied authorization. Set FIREANT_BEARER_TOKEN/FIREANT_TOKEN "
                        "with a valid token before collecting real prices."
                    )
                if response.status_code == 404:
                    raise RuntimeError(
                        "FireAnt historical-quotes endpoint returned 404. The symbol may be unsupported, "
                        "the endpoint may have changed, or authorization may be required."
                    )
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, list):
                    raise RuntimeError(f"Unexpected FireAnt response for {ticker}: {str(payload)[:300]}")
                return payload
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError, ValueError, RuntimeError) as exc:
                last_error = exc
                sleep_seconds = self.backoff_seconds * (2 ** (attempt - 1))
                LOGGER.warning(
                    "FireAnt request failed ticker=%s offset=%s attempt=%s/%s error=%s",
                    ticker,
                    offset,
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(sleep_seconds)
        raise RuntimeError(f"FireAnt request failed for {ticker} after {self.max_retries} retries: {last_error}")


def normalize_fireant_rows(payload: list[dict[str, Any]], ticker: str) -> pd.DataFrame:
    """Normalize FireAnt quote JSON rows into standard OHLCV columns."""

    normalized: list[dict[str, Any]] = []
    for item in payload:
        row_date = pd.to_datetime(item.get("date"), errors="coerce")
        if pd.isna(row_date):
            continue
        normalized.append(
            {
                "ticker": str(item.get("symbol") or ticker).strip().upper(),
                "date": row_date.date().isoformat(),
                "open": to_float(item.get("priceOpen")),
                "high": to_float(item.get("priceHigh")),
                "low": to_float(item.get("priceLow")),
                "close": to_float(item.get("priceClose")),
                "volume": to_int(item.get("totalVolume")),
            }
        )
    frame = pd.DataFrame(normalized)
    if frame.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return frame


def to_float(value: Any) -> float | None:
    """Convert FireAnt numeric value to float."""

    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_int(value: Any) -> int | None:
    """Convert FireAnt volume value to int."""

    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
