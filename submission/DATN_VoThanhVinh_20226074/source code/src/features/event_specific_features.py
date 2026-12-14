"""Event-specific financial features for corporate-action reaction learning."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd


def add_event_specific_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-safe features specialized by corporate-action type."""

    output = df.copy()
    event_type = output.get("event_type", pd.Series("", index=output.index)).astype(str)
    close_a = pd.to_numeric(output.get("close_a"), errors="coerce").replace(0, pd.NA)
    cash_rate = pd.to_numeric(output.get("cash_dividend_rate"), errors="coerce")
    cash_per_share = pd.to_numeric(output.get("cash_dividend_per_share"), errors="coerce")
    stock_rate = pd.to_numeric(output.get("stock_dividend_rate"), errors="coerce")
    issue_price = pd.to_numeric(output.get("issue_price"), errors="coerce")

    output["is_cash_dividend"] = event_type.eq("cash_dividend").astype(int)
    output["is_stock_dividend"] = event_type.eq("stock_dividend").astype(int)
    output["is_rights_issue"] = event_type.eq("rights_issue").astype(int)
    output["is_mixed_event"] = event_type.isin(["mixed_dividend", "mixed_event"]).astype(int)

    output["dividend_yield"] = output.get("dividend_yield")
    if "dividend_yield" not in output.columns:
        output["dividend_yield"] = cash_rate.fillna(cash_per_share / close_a)
    output["cash_dividend_strength_score"] = (
        output["dividend_yield"].fillna(0) + (cash_per_share / close_a).fillna(0)
    )

    output["stock_dilution_proxy"] = stock_rate
    output["stock_dividend_strength_score"] = stock_rate.fillna(0)

    output["rights_ratio_numeric"] = output.get("rights_ratio", pd.Series(pd.NA, index=output.index)).apply(
        parse_rights_ratio
    )
    output["rights_discount"] = (close_a - issue_price) / close_a
    output["dilution_pressure_score"] = output["rights_ratio_numeric"].fillna(0) + output["stock_dilution_proxy"].fillna(0)
    output["rights_attractiveness_score"] = output["rights_discount"].clip(lower=0).fillna(0) - output[
        "dilution_pressure_score"
    ].fillna(0)

    output["number_of_event_components"] = (
        cash_rate.notna().astype(int)
        + cash_per_share.notna().astype(int)
        + stock_rate.notna().astype(int)
        + output["rights_ratio_numeric"].notna().astype(int)
        + issue_price.notna().astype(int)
    )
    output["mixed_event_strength_score"] = output["number_of_event_components"] * output.get(
        "event_size_score", pd.Series(0, index=output.index)
    ).fillna(0)

    output["days_from_announcement_to_exright"] = days_between(
        output.get("announcement_date"), output.get("adjusted_event_date")
    )
    output["is_inferred_ex_right_date"] = pd.to_numeric(output.get("ex_right_date_inferred"), errors="coerce").fillna(0)
    output["ex_right_date_source_encoded"] = encode_category(output.get("ex_right_date_source"))

    output = add_interaction_features(output)
    return output


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe interactions between event type, context, and size."""

    output = df.copy()
    bearish = pd.to_numeric(output.get("bearish_pretrend"), errors="coerce").fillna(0)
    bullish = pd.to_numeric(output.get("bullish_pretrend"), errors="coerce").fillna(0)
    output["cash_dividend_x_bearish_pretrend"] = output["is_cash_dividend"] * bearish
    output["cash_dividend_x_bullish_pretrend"] = output["is_cash_dividend"] * bullish
    output["stock_dividend_x_bearish_pretrend"] = output["is_stock_dividend"] * bearish
    output["stock_dividend_x_bullish_pretrend"] = output["is_stock_dividend"] * bullish
    output["rights_issue_x_bearish_pretrend"] = output["is_rights_issue"] * bearish
    output["rights_issue_x_bullish_pretrend"] = output["is_rights_issue"] * bullish
    output["dividend_yield_x_pre_return_5d"] = pd.to_numeric(output.get("dividend_yield"), errors="coerce") * pd.to_numeric(
        output.get("pre_return_5d"), errors="coerce"
    )
    output["rights_discount_x_dilution_pressure"] = pd.to_numeric(
        output.get("rights_discount"), errors="coerce"
    ) * pd.to_numeric(output.get("dilution_pressure_score"), errors="coerce")
    output["event_type_x_market_regime"] = output.get("event_type", "").astype(str) + "_" + market_regime(output)
    output["event_type_x_abnormal_volume"] = output.get("event_type", "").astype(str) + "_" + volume_regime(output)
    return output


def parse_rights_ratio(value: Any) -> float | None:
    """Parse rights ratio strings such as '2:1' into issued/new shares per old share."""

    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    match = re.search(r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)", text)
    if match:
        left = float(match.group(1))
        right = float(match.group(2))
        return right / left if left else None
    number = re.search(r"\d+(?:\.\d+)?", text)
    return float(number.group(0)) if number else None


def days_between(start: pd.Series | None, end: pd.Series | None) -> pd.Series:
    """Compute day difference between two date columns preserving missing values."""

    if start is None or end is None:
        return pd.Series(pd.NA)
    start_date = pd.to_datetime(start, errors="coerce")
    end_date = pd.to_datetime(end, errors="coerce")
    return (end_date - start_date).dt.days


def encode_category(series: pd.Series | None) -> pd.Series:
    """Encode category values as stable integer codes."""

    if series is None:
        return pd.Series(dtype=float)
    return series.astype("category").cat.codes.replace(-1, pd.NA)


def market_regime(df: pd.DataFrame) -> pd.Series:
    """Build market regime from pre-event market proxy return."""

    pre = pd.to_numeric(df.get("market_pre_return_10d"), errors="coerce")
    regime = pd.Series("sideways", index=df.index)
    regime.loc[pre > 0.02] = "bullish"
    regime.loc[pre < -0.02] = "bearish"
    return regime


def volume_regime(df: pd.DataFrame) -> pd.Series:
    """Build abnormal-volume regime from pre-event volume z-score."""

    volume = pd.to_numeric(df.get("abnormal_volume_zscore"), errors="coerce")
    regime = pd.Series("normal_volume", index=df.index)
    regime.loc[volume >= volume.quantile(0.75)] = "high_volume"
    regime.loc[volume <= volume.quantile(0.25)] = "low_volume"
    return regime

