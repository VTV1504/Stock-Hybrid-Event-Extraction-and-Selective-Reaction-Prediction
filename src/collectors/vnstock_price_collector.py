from __future__ import annotations

import logging
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

PRICE_SOURCE = "vnstock"
CAFEF_FALLBACK_SOURCE = "cafef"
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
class VnstockPriceCollector:
    """Collect real daily OHLCV data using vnstock, with CafeF real-data fallback."""

    source: str = "VCI"
    interval: str = "1D"
    timeout: int = 30
    session: requests.Session | None = None
    use_cafef_fallback: bool = True

    def __post_init__(self) -> None:
        if self.session is None:
            self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/json, text/plain, */*",
                "User-Agent": "event-stock-pipeline/1.0",
                "Referer": "https://s.cafef.vn/",
            }
        )

    def fetch_prices(self, ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
        """Fetch full-range daily OHLCV rows for a ticker."""

        ticker = ticker.strip().upper()
        errors: list[str] = []
        try:
            frame = self._fetch_with_vnstock(ticker, start_date, end_date)
            frame = filter_date_range(frame, start_date, end_date)
            if not frame.empty:
                return frame
            errors.append("vnstock returned no rows")
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            errors.append(f"vnstock failed: {exc}")
            LOGGER.warning("vnstock failed for %s: %s", ticker, exc)

        if self.use_cafef_fallback:
            try:
                frame = self._fetch_with_cafef(ticker, start_date, end_date)
                frame = filter_date_range(frame, start_date, end_date)
                if not frame.empty:
                    return frame
                errors.append("CafeF fallback returned no rows")
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    raise
                errors.append(f"CafeF fallback failed: {exc}")
                LOGGER.warning("CafeF fallback failed for %s: %s", ticker, exc)

        raise RuntimeError("; ".join(errors))

    def _fetch_with_vnstock(self, ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
        """Fetch price data through the installed vnstock package."""

        from pathlib import Path

        cache_home = Path("data/cache/vnstock_home").resolve()
        mpl_cache = Path("data/cache/matplotlib").resolve()
        cache_home.mkdir(parents=True, exist_ok=True)
        mpl_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HOME"] = str(cache_home)
        os.environ["USERPROFILE"] = str(cache_home)
        os.environ["VNSTOCK_DATA_DIR"] = str(cache_home / ".vnstock")
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
        os.environ.setdefault("ACCEPT_TC", "tôi đồng ý")
        try:
            from vnstock import Vnstock  # type: ignore
        except ImportError as exc:
            raise ImportError("Package 'vnstock' is not installed. Run: pip install vnstock") from exc

        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            stock = Vnstock().stock(symbol=ticker, source=self.source)
            raw = stock.quote.history(
                start=start_date.isoformat(),
                end=end_date.isoformat(),
                interval=self.interval,
            )
        return normalize_price_frame(raw, ticker=ticker, price_source=PRICE_SOURCE)

    def _fetch_with_cafef(self, ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
        """Fetch real historical prices from CafeF's JSON endpoint as a fallback."""

        assert self.session is not None
        url = "https://cafef.vn/du-lieu/ajax/pagenew/datahistory/pricehistory.ashx"
        params = {
            "Symbol": ticker,
            "StartDate": start_date.strftime("%d/%m/%Y"),
            "EndDate": end_date.strftime("%d/%m/%Y"),
            "PageIndex": 1,
            "PageSize": 100000,
        }
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        rows = extract_cafef_rows(payload)
        frame = pd.DataFrame(rows)
        return normalize_price_frame(frame, ticker=ticker, price_source=CAFEF_FALLBACK_SOURCE)


def extract_cafef_rows(payload: Any) -> list[dict[str, Any]]:
    """Extract row list from CafeF's historical price JSON payload."""

    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in ["Data", "data", "Rows", "rows"]:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    nested = payload.get("Data")
    if isinstance(nested, dict):
        for key in ["Data", "Rows", "rows"]:
            value = nested.get(key)
            if isinstance(value, list):
                return value
    return []


def normalize_price_frame(raw: pd.DataFrame, ticker: str, price_source: str) -> pd.DataFrame:
    """Normalize provider-specific OHLCV columns into pipeline schema."""

    if raw is None or raw.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    frame = raw.copy()
    rename_map = build_rename_map(frame.columns)
    frame = frame.rename(columns=rename_map)
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Provider response missing columns {missing}; columns={list(raw.columns)}")

    output = pd.DataFrame(
        {
            "ticker": ticker,
            "date": pd.to_datetime(frame["date"], errors="coerce", dayfirst=True).dt.date,
            "open": pd.to_numeric(frame["open"], errors="coerce"),
            "high": pd.to_numeric(frame["high"], errors="coerce"),
            "low": pd.to_numeric(frame["low"], errors="coerce"),
            "close": pd.to_numeric(frame["close"], errors="coerce"),
            "volume": pd.to_numeric(frame["volume"], errors="coerce").fillna(0).astype("int64"),
            "price_source": price_source,
            "is_mock_price": False,
        }
    )
    output = output.dropna(subset=["date", "open", "high", "low", "close"])
    output["date"] = output["date"].astype(str)
    output = output.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date"])
    return output[OUTPUT_COLUMNS].reset_index(drop=True)


def filter_date_range(frame: pd.DataFrame, start_date: date, end_date: date) -> pd.DataFrame:
    """Keep only rows inside the requested inclusive date range."""

    if frame.empty:
        return frame
    output = frame.copy()
    parsed = pd.to_datetime(output["date"], errors="coerce").dt.date
    output = output[(parsed >= start_date) & (parsed <= end_date)]
    return output[OUTPUT_COLUMNS].reset_index(drop=True)


def build_rename_map(columns: pd.Index) -> dict[str, str]:
    """Map common vnstock/CafeF column names to standard schema names."""

    mapping: dict[str, str] = {}
    aliases = {
        "date": {"date", "time", "tradingdate", "trading_date", "ngay", "ngày"},
        "open": {"open", "priceopen", "openprice", "gia_mo_cua", "giamocua", "open_price"},
        "high": {"high", "pricehigh", "highestprice", "gia_cao_nhat", "giacaonhat", "high_price"},
        "low": {"low", "pricelow", "lowestprice", "gia_thap_nhat", "giathapnhat", "low_price"},
        "close": {
            "close",
            "priceclose",
            "closeprice",
            "closingprice",
            "adjusted_close",
            "adjclose",
            "gia_dong_cua",
            "giadongcua",
        },
        "volume": {"volume", "totalvolume", "khoiluong", "khoi_luong", "kl", "khoiluongkhoplenh"},
    }
    for column in columns:
        normalized = normalize_column_name(str(column))
        for target, names in aliases.items():
            if normalized in names:
                mapping[str(column)] = target
                break
    return mapping


def normalize_column_name(value: str) -> str:
    """Normalize a provider column name for alias matching."""

    return (
        value.strip()
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
        .replace(".", "")
    )
