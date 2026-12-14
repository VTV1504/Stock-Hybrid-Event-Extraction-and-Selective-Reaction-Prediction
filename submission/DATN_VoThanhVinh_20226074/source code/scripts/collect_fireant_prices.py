"""Collect real daily OHLCV prices from FireAnt with ticker-level parallelism."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collectors.fireant_price_collector import FireAntPriceCollector, OUTPUT_COLUMNS
from src.price_collector import validate_date_range

LOGGER = logging.getLogger(__name__)
FAILED_LOG = Path("logs/failed_price_tickers.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect FireAnt daily OHLCV price data.")
    parser.add_argument("--tickers", type=Path, default=Path("data/processed/tickers_from_events.csv"))
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/raw/price_data_real.csv"))
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_tickers(path: Path) -> list[str]:
    frame = pd.read_csv(path)
    if "ticker" not in frame.columns:
        raise ValueError(f"Ticker file missing ticker column: {path}")
    tickers = []
    seen = set()
    for value in frame["ticker"].dropna():
        ticker = str(value).strip().upper()
        if ticker and ticker not in seen:
            tickers.append(ticker)
            seen.add(ticker)
    return tickers


def read_done_tickers(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        existing = pd.read_csv(path, usecols=["ticker"])
    except Exception:
        return set()
    return set(existing["ticker"].dropna().astype(str).str.upper())


def append_frame(path: Path, frame: pd.DataFrame, lock: Lock) -> None:
    if frame.empty:
        return
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0
        frame.to_csv(path, mode="a", header=write_header, index=False, encoding="utf-8")


def append_failed(ticker: str, error: Exception, lock: Lock) -> None:
    with lock:
        FAILED_LOG.parent.mkdir(parents=True, exist_ok=True)
        with FAILED_LOG.open("a", encoding="utf-8") as file:
            file.write(f"{ticker}\t{error}\n")


def collect_one(ticker: str, start_date: str, end_date: str, timeout: int, max_retries: int) -> pd.DataFrame:
    start, end = validate_date_range(start_date, end_date)
    collector = FireAntPriceCollector(timeout=timeout, max_retries=max_retries)
    return collector.fetch_prices(ticker, start, end)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()
    args = parse_args()
    validate_date_range(args.start_date, args.end_date)

    tickers = read_tickers(args.tickers)
    if args.overwrite and args.output.exists():
        args.output.unlink()
    if args.overwrite and FAILED_LOG.exists():
        FAILED_LOG.unlink()

    done = read_done_tickers(args.output)
    pending = [ticker for ticker in tickers if ticker not in done]
    if not pending:
        LOGGER.info("All %s tickers already collected in %s", len(tickers), args.output)
        return

    lock = Lock()
    started = time.perf_counter()
    completed = 0
    rows_total = 0
    LOGGER.info("Collecting FireAnt prices pending=%s total=%s max_workers=%s", len(pending), len(tickers), args.max_workers)
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(collect_one, ticker, args.start_date, args.end_date, args.timeout, args.max_retries): ticker
            for ticker in pending
        }
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                frame = future.result()
                append_frame(args.output, frame[OUTPUT_COLUMNS], lock)
                rows = len(frame)
                rows_total += rows
            except Exception as exc:
                rows = 0
                LOGGER.warning("Price collection failed for %s: %s", ticker, exc)
                append_failed(ticker, exc, lock)
            completed += 1
            elapsed = time.perf_counter() - started
            rate = completed / elapsed if elapsed > 0 else 0
            eta = (len(pending) - completed) / rate if rate > 0 else 0
            LOGGER.info(
                "completed=%s/%s ticker=%s rows=%s rows_total=%s elapsed=%.1fs eta=%.1fs",
                completed,
                len(pending),
                ticker,
                rows,
                rows_total,
                elapsed,
                eta,
            )

    if args.output.exists():
        collected = pd.read_csv(args.output)
        collected = collected.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date"])
        collected["price_source"] = "fireant"
        collected["is_mock_price"] = False
        collected.to_csv(args.output, index=False, encoding="utf-8")
        LOGGER.info("Final real price rows: %s", len(collected))
    LOGGER.info("Finished at %s", datetime.now().isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
