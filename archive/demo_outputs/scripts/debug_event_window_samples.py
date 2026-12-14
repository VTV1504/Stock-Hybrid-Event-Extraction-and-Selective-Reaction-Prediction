"""Sample event windows and verify ticker-local trading-day offsets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug event window samples against raw price data.")
    parser.add_argument("--event-windows", type=Path, default=Path("data/processed/event_windows.csv"))
    parser.add_argument("--prices", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=Path("reports/event_window_sample_debug.md"))
    return parser.parse_args()


def normalize_ticker(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().str.replace(r"\.(HOSE|HNX|UPCOM)$", "", regex=True)


def main() -> None:
    args = parse_args()
    windows = pd.read_csv(args.event_windows)
    prices = pd.read_csv(args.prices)
    windows["ticker_norm"] = normalize_ticker(windows["ticker"])
    windows["adjusted_event_date_dt"] = pd.to_datetime(windows["adjusted_event_date"], errors="coerce").dt.normalize()
    prices["ticker_norm"] = normalize_ticker(prices["ticker"])
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    prices = prices.dropna(subset=["ticker_norm", "date"]).sort_values(["ticker_norm", "date"]).reset_index(drop=True)

    sample = windows.sample(n=min(args.samples, len(windows)), random_state=args.seed)
    lines = ["# Event Window Sample Debug", ""]
    global_index_warning = False
    calendar_offset_warning = False

    for _, event in sample.iterrows():
        ticker = event["ticker_norm"]
        date = event["adjusted_event_date_dt"]
        ticker_prices = prices[prices["ticker_norm"] == ticker].sort_values("date").reset_index(drop=True)
        exact = ticker_prices.index[ticker_prices["date"] == date]
        if len(exact) == 0:
            lines.extend([f"## {ticker} {date.date() if not pd.isna(date) else date}", "", "- adjusted_event_date not found in ticker price data.", ""])
            continue
        idx = int(exact[0])
        expected = {}
        for offset in [-3, -1, 1, 3, 5]:
            pos = idx + offset
            expected[offset] = ticker_prices.loc[pos, "close"] if 0 <= pos < len(ticker_prices) else pd.NA
        stock_return_3d = (
            float(event["close_a_plus_3"]) / float(event["close_a"]) - 1
            if not pd.isna(event.get("close_a_plus_3")) and not pd.isna(event.get("close_a"))
            else pd.NA
        )
        checks = {
            "a_minus_3_ok": pd.isna(expected[-3]) or float(expected[-3]) == float(event.get("close_a_minus_3")),
            "a_plus_1_ok": pd.isna(expected[1]) or float(expected[1]) == float(event.get("close_a_plus_1")),
            "a_plus_3_ok": pd.isna(expected[3]) or float(expected[3]) == float(event.get("close_a_plus_3")),
            "a_plus_5_ok": pd.isna(expected[5]) or float(expected[5]) == float(event.get("close_a_plus_5")),
        }
        if not all(checks.values()):
            global_index_warning = True
        if idx + 3 < len(ticker_prices):
            calendar_plus_3 = date + pd.Timedelta(days=3)
            if ticker_prices.loc[idx + 3, "date"] != calendar_plus_3:
                calendar_offset_warning = True

        around = ticker_prices.iloc[max(0, idx - 5) : min(len(ticker_prices), idx + 6)][
            ["date", "close", "volume"]
        ].copy()
        around["date"] = around["date"].dt.date.astype(str)
        lines.extend(
            [
                f"## {ticker} {date.date()}",
                "",
                f"- ex_right_date: {event.get('ex_right_date')}",
                f"- adjusted_event_date: {event.get('adjusted_event_date')}",
                f"- close_a: {event.get('close_a')}",
                f"- close_a_plus_1: {event.get('close_a_plus_1')} expected={expected[1]}",
                f"- close_a_plus_3: {event.get('close_a_plus_3')} expected={expected[3]}",
                f"- close_a_plus_5: {event.get('close_a_plus_5')} expected={expected[5]}",
                f"- stock_return_3d: {stock_return_3d}",
                f"- checks: {checks}",
                "",
                "```csv",
                around.to_csv(index=False).strip(),
                "```",
                "",
            ]
        )

    lines.insert(2, f"- sampled rows: {len(sample)}")
    lines.insert(3, f"- ticker-local offset mismatch detected: {global_index_warning}")
    lines.insert(4, f"- trading-day offset differs from calendar +3 in at least one sample: {calendar_offset_warning}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
