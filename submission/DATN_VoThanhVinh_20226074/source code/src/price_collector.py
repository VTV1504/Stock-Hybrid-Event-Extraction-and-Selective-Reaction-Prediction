from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Protocol

import pandas as pd

from src.storage.io_utils import write_jsonl


PRICE_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume", "price_source", "is_mock_price"]
DATE_FORMAT = "%Y-%m-%d"


@dataclass(frozen=True)
class PriceRecord:
    """A normalized OHLCV price record for one ticker on one trading date."""

    ticker: str
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class PriceDataProvider(Protocol):
    """Interface for replaceable stock price data providers."""

    source_name: str
    is_mock: bool

    def fetch_prices(
        self,
        tickers: list[str],
        start_date: date,
        end_date: date,
    ) -> list[PriceRecord]:
        """Fetch normalized OHLCV records for tickers in the date range."""


class MockPriceDataProvider:
    """Deterministic demo provider used until a real market data source is added."""

    source_name = "mock"
    is_mock = True

    def fetch_prices(
        self,
        tickers: list[str],
        start_date: date,
        end_date: date,
    ) -> list[PriceRecord]:
        """Generate mock weekday OHLCV data with stable values per ticker."""

        records: list[PriceRecord] = []
        for ticker in tickers:
            base_price = 10_000 + (sum(ord(char) for char in ticker) % 90) * 500
            current = start_date
            day_index = 0
            while current <= end_date:
                if current.weekday() < 5:
                    drift = day_index * 35
                    open_price = float(base_price + drift)
                    close_price = float(open_price + ((day_index % 5) - 2) * 20)
                    high_price = max(open_price, close_price) + 120.0
                    low_price = max(0.0, min(open_price, close_price) - 120.0)
                    volume = 100_000 + day_index * 1_000 + len(ticker) * 10_000

                    records.append(
                        PriceRecord(
                            ticker=ticker,
                            date=current.isoformat(),
                            open=open_price,
                            high=high_price,
                            low=low_price,
                            close=close_price,
                            volume=volume,
                        )
                    )
                    day_index += 1
                current += timedelta(days=1)
        return records


def parse_date(value: str) -> date:
    """Parse a YYYY-MM-DD date string and raise a clear validation error."""

    try:
        return datetime.strptime(value.strip(), DATE_FORMAT).date()
    except ValueError as exc:
        raise ValueError(f"Ngay '{value}' khong dung dinh dang YYYY-MM-DD.") from exc


def validate_date_range(start_date: str, end_date: str) -> tuple[date, date]:
    """Validate date strings and ensure start_date is not after end_date."""

    start = parse_date(start_date)
    end = parse_date(end_date)
    if start > end:
        raise ValueError("start_date phai nho hon hoac bang end_date.")
    return start, end


def normalize_tickers(tickers: Iterable[str]) -> list[str]:
    """Normalize ticker symbols and remove duplicates while preserving order."""

    normalized: list[str] = []
    seen: set[str] = set()
    for ticker in tickers:
        clean = ticker.strip().upper()
        if clean and clean not in seen:
            normalized.append(clean)
            seen.add(clean)
    return normalized


def collect_price_data(
    tickers: Iterable[str],
    start_date: str,
    end_date: str,
    provider: PriceDataProvider | None = None,
    allow_mock: bool = True,
) -> pd.DataFrame:
    """Collect OHLCV price data and return a dataframe with normalized columns."""

    clean_tickers = normalize_tickers(tickers)
    start, end = validate_date_range(start_date, end_date)
    if not clean_tickers:
        return pd.DataFrame(columns=PRICE_COLUMNS)

    selected_provider = provider or MockPriceDataProvider()
    if getattr(selected_provider, "is_mock", False) and not allow_mock:
        raise RuntimeError(
            "Full pipeline price collection would use mock price data. "
            "Configure a real PriceDataProvider before training."
        )
    records = selected_provider.fetch_prices(clean_tickers, start, end)
    data = [record.__dict__ for record in records]
    frame = pd.DataFrame(data)
    if frame.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    frame["price_source"] = getattr(selected_provider, "source_name", selected_provider.__class__.__name__)
    frame["is_mock_price"] = bool(getattr(selected_provider, "is_mock", False))
    return frame[PRICE_COLUMNS]


def save_price_data(
    price_data: pd.DataFrame,
    csv_path: str | Path = "data/raw/price_data.csv",
    jsonl_path: str | Path = "data/raw/price_data.jsonl",
) -> None:
    """Persist price data to CSV and JSONL files."""

    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    price_data.to_csv(csv_file, index=False)
    write_jsonl(price_data.to_dict(orient="records"), jsonl_path)
