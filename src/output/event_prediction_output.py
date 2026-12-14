"""Build conservative selective-prediction outputs for stock events."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass
class EventPredictionOutput:
    """User-facing prediction output for one event."""

    ticker: str | None
    event_type: str | None
    event_date: str | None
    market_context: str
    signal_zone: str
    should_predict: bool | str
    prediction_horizon: str | None
    predicted_direction: str | None
    predicted_probability: float | None
    confidence_level: str
    coverage_group: str
    expected_accuracy_group: str | None
    expected_event_reaction: str | None
    historical_avg_reaction: float | None
    historical_win_rate: float | None
    event_type_reaction_profile: dict[str, float | int | str | None] | None
    key_driving_features: list[str]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dictionary."""

        return asdict(self)


def build_prediction_output(
    event: pd.Series,
    probability: float | None,
    validation_results: pd.DataFrame,
    reaction_profile: pd.Series | None = None,
    threshold: float = 0.26,
    horizon: str = "1d",
) -> EventPredictionOutput:
    """Create a conservative selective-prediction output for one event."""

    subset_name = classify_subset(event)
    signal_zone = signal_zone_for_subset(subset_name)
    expected_accuracy = expected_accuracy_for_subset(subset_name, validation_results)
    should_predict: bool | str
    if signal_zone == "high_signal":
        should_predict = True
    elif signal_zone == "medium_signal":
        should_predict = "cautious_predict"
    else:
        should_predict = False

    direction = None
    if should_predict and probability is not None:
        direction = "positive_abnormal_reaction" if probability >= threshold else "negative_abnormal_reaction"
    confidence = confidence_level(probability, signal_zone) if should_predict else "not_applicable"
    reason = reason_for_decision(subset_name, signal_zone, expected_accuracy)

    return EventPredictionOutput(
        ticker=string_or_none(event.get("ticker")),
        event_type=string_or_none(event.get("event_type")),
        event_date=string_or_none(event.get("adjusted_event_date")),
        market_context=market_context(event),
        signal_zone=signal_zone,
        should_predict=should_predict,
        prediction_horizon=horizon if should_predict else None,
        predicted_direction=direction,
        predicted_probability=round(float(probability), 6) if probability is not None and should_predict else None,
        confidence_level=confidence,
        coverage_group=coverage_group(expected_accuracy),
        expected_accuracy_group=expected_accuracy,
        expected_event_reaction=expected_event_reaction(reaction_profile),
        historical_avg_reaction=profile_float(reaction_profile, "avg_abnormal_return"),
        historical_win_rate=profile_float(reaction_profile, "win_rate"),
        event_type_reaction_profile=profile_dict(reaction_profile),
        key_driving_features=key_drivers(event),
        reason=reason,
    )


def classify_subset(event: pd.Series) -> str:
    """Assign the event to the strongest known signal subset."""

    if bool_numeric(event.get("bearish_pretrend")):
        return "bearish_pretrend"
    if event.get("event_type") == "mixed_dividend" and bool_numeric(event.get("bullish_pretrend")):
        return "mixed_bullish_pretrend"
    if event.get("event_type") == "mixed_dividend":
        return "mixed_event"
    return "other"


def signal_zone_for_subset(subset_name: str) -> str:
    """Map subset to high/medium/low signal zone."""

    if subset_name == "bearish_pretrend":
        return "high_signal"
    if subset_name in {"mixed_bullish_pretrend", "mixed_event"}:
        return "medium_signal"
    return "low_signal"


def expected_accuracy_for_subset(subset_name: str, validation_results: pd.DataFrame) -> str | None:
    """Read expected accuracy group from validation results."""

    lookup_name = "event_type=mixed_dividend" if subset_name == "mixed_event" else subset_name
    matched = validation_results[validation_results["subset_name"].eq(lookup_name)]
    if matched.empty and subset_name == "mixed_event":
        return "previous_best_accuracy_approx_0.67"
    if matched.empty:
        return None
    accuracy = float(matched.iloc[0]["accuracy"])
    return f"validated_accuracy_{accuracy:.3f}"


def confidence_level(probability: float | None, signal_zone: str) -> str:
    """Conservative confidence level from probability margin and signal zone."""

    if probability is None:
        return "unknown"
    margin = abs(float(probability) - 0.5)
    if signal_zone == "high_signal" and margin >= 0.25:
        return "high"
    if signal_zone in {"high_signal", "medium_signal"} and margin >= 0.15:
        return "medium"
    return "low"


def coverage_group(expected_accuracy: str | None) -> str:
    """Return coarse coverage group for reporting."""

    if expected_accuracy is None:
        return "not_validated"
    if "0.79" in expected_accuracy:
        return "selective_low_coverage"
    if "0.67" in expected_accuracy:
        return "selective_medium_coverage"
    return "research_candidate"


def reason_for_decision(subset_name: str, signal_zone: str, expected_accuracy: str | None) -> str:
    """Explain why prediction is or is not produced."""

    if signal_zone == "high_signal":
        return (
            f"Event belongs to {subset_name}, the strongest validated candidate zone. "
            "Use as selective signal only; yearly validation remains sample-limited."
        )
    if signal_zone == "medium_signal":
        return (
            f"Event belongs to {subset_name}, which has weaker or less stable validation than bearish_pretrend. "
            "Prediction should be treated as cautious research output."
        )
    return "No stable predictive signal found for this event regime."


def expected_event_reaction(profile: pd.Series | None) -> str | None:
    """Summarize historical reaction direction from profile."""

    avg = profile_float(profile, "avg_abnormal_return")
    if avg is None:
        return None
    if avg > 0:
        return "historically_positive_abnormal_reaction"
    if avg < 0:
        return "historically_negative_abnormal_reaction"
    return "historically_neutral_reaction"


def profile_float(profile: pd.Series | None, column: str) -> float | None:
    """Read a float from a reaction profile row."""

    if profile is None or column not in profile or pd.isna(profile[column]):
        return None
    return round(float(profile[column]), 6)


def profile_dict(profile: pd.Series | None) -> dict[str, float | int | str | None] | None:
    """Return compact event-type reaction profile."""

    if profile is None:
        return None
    fields = ["event_type", "horizon", "sample_count", "avg_abnormal_return", "median_abnormal_return", "win_rate", "volatility_after_event"]
    return {field: json_safe_value(None if field not in profile or pd.isna(profile[field]) else profile[field]) for field in fields}


def key_drivers(event: pd.Series) -> list[str]:
    """Return concise feature drivers for the event output."""

    drivers: list[str] = []
    event_type = str(event.get("event_type"))
    if event_type in {"cash_dividend", "mixed_dividend"}:
        drivers.append("dividend_yield")
    if event_type == "rights_issue":
        drivers.extend(["rights_discount", "dilution_pressure_score"])
    if bool_numeric(event.get("bearish_pretrend")):
        drivers.append("bearish_pretrend")
    if bool_numeric(event.get("bullish_pretrend")):
        drivers.append("bullish_pretrend")
    if pd.notna(event.get("abnormal_volume_zscore")):
        drivers.append("abnormal_volume")
    return drivers[:5]


def json_safe_value(value: Any) -> float | int | str | None:
    """Convert pandas/numpy scalar values into JSON-safe Python primitives."""

    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (int, str)):
        return value
    return str(value)


def market_context(event: pd.Series) -> str:
    """Return compact market/pretrend context for one event."""

    if bool_numeric(event.get("bearish_pretrend")):
        return "bearish_pretrend"
    if bool_numeric(event.get("bullish_pretrend")):
        return "bullish_pretrend"
    return "sideways_or_unclear_pretrend"


def bool_numeric(value: Any) -> bool:
    """Interpret 1/true-like values as boolean."""

    try:
        return int(float(value)) == 1
    except (TypeError, ValueError):
        return False


def string_or_none(value: Any) -> str | None:
    """Convert missing values to None and keep strings otherwise."""

    if value is None or pd.isna(value):
        return None
    return str(value)
