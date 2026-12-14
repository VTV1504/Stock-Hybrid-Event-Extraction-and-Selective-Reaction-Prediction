"""Reaction analysis utilities for event-study style reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HORIZONS = (1, 3, 5, 10)


def add_context_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add signal zone and market context columns."""

    output = df.copy()
    output["market_context"] = "sideways_or_unclear_pretrend"
    output.loc[pd.to_numeric(output.get("bearish_pretrend"), errors="coerce").eq(1), "market_context"] = "bearish_pretrend"
    output.loc[pd.to_numeric(output.get("bullish_pretrend"), errors="coerce").eq(1), "market_context"] = "bullish_pretrend"
    output["signal_zone"] = "low_signal"
    output.loc[output["market_context"].eq("bearish_pretrend"), "signal_zone"] = "high_signal"
    output.loc[output["event_type"].eq("mixed_dividend"), "signal_zone"] = "medium_signal"
    output.loc[
        output["event_type"].eq("mixed_dividend") & output["market_context"].eq("bullish_pretrend"),
        "signal_zone",
    ] = "medium_signal"
    return output


def reaction_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Compute reaction metrics for each group and horizon."""

    rows = []
    grouped = df.groupby(group_cols, dropna=False)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for horizon in HORIZONS:
            stock_return = pd.to_numeric(group.get(f"stock_return_{horizon}d"), errors="coerce")
            abnormal_return = pd.to_numeric(group.get(f"abnormal_return_{horizon}d"), errors="coerce")
            volume_change = pd.to_numeric(group.get("volume_ratio_3d"), errors="coerce") - 1.0
            row = {
                **base,
                "horizon": f"{horizon}d",
                "sample_count": int(abnormal_return.notna().sum()),
                "avg_return": stock_return.mean(),
                "median_return": stock_return.median(),
                "avg_abnormal_return": abnormal_return.mean(),
                "median_abnormal_return": abnormal_return.median(),
                "win_rate": (abnormal_return > 0).mean(),
                "loss_rate": (abnormal_return < 0).mean(),
                "volatility": abnormal_return.std(),
                "avg_volume_change": volume_change.mean(),
                "CAR[-3,+3]": car(group, 3),
                "CAR[-5,+5]": car(group, 5),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def car(group: pd.DataFrame, window: int) -> float:
    """Approximate cumulative return from close_a_minus_N to close_a_plus_N."""

    before = pd.to_numeric(group.get(f"close_a_minus_{window}"), errors="coerce")
    after = pd.to_numeric(group.get(f"close_a_plus_{window}"), errors="coerce")
    return (after / before.replace(0, pd.NA) - 1.0).mean()


def write_reaction_summary(
    by_event_type: pd.DataFrame,
    by_market_context: pd.DataFrame,
    path: str | Path,
) -> None:
    """Write compact reaction analysis summary."""

    def top_line(frame: pd.DataFrame, group_col: str, value: str) -> str:
        subset = frame[frame["horizon"].eq("3d")]
        if subset.empty:
            return "n/a"
        best = subset.sort_values(value, ascending=False).head(1).iloc[0]
        return f"{best[group_col]} ({value}={best[value]:.4f}, n={int(best['sample_count'])})"

    lines = [
        "# Reaction Analysis Summary",
        "",
        "## Event-Type Reaction",
        "",
        f"- strongest 3d avg abnormal return by event_type: {top_line(by_event_type, 'event_type', 'avg_abnormal_return')}",
        f"- highest 3d win_rate by event_type: {top_line(by_event_type, 'event_type', 'win_rate')}",
        "",
        "## Market Context Reaction",
        "",
        f"- strongest 3d avg abnormal return by context: {top_line(by_market_context, 'market_context', 'avg_abnormal_return')}",
        f"- highest 3d win_rate by context: {top_line(by_market_context, 'market_context', 'win_rate')}",
        "",
        "## Interpretation",
        "",
        "- cash_dividend and stock_dividend should be read cautiously when sample counts are small.",
        "- rights_issue reactions are mechanically different from dividend payouts and should not be mixed blindly.",
        "- mixed_event has the broadest sample and remains useful for stable aggregate analysis.",
        "- bearish_pretrend differs from bullish_pretrend because it captures a reversal/oversold regime rather than a continuation regime.",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")

