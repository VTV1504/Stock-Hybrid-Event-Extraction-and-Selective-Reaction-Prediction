"""Explicit leakage-safe feature policy for revision experiments."""

from __future__ import annotations

import pandas as pd

FUTURE_PREFIXES = (
    "close_a_plus_",
    "volume_a_plus_",
    "post_return_",
    "stock_return_",
    "abnormal_return_",
    "market_return_",
    "label_",
    "target_",
)

AUDIT_AND_TEXT_COLUMNS = {
    "source_url",
    "source_title",
    "event_description",
    "validation_errors",
    "raw_evidence",
    "recovery_notes",
    "event_id",
    "ex_right_date",
    "record_date",
    "payment_date",
    "parsed_ex_right_date",
    "adjusted_event_date",
    "source_published_date",
    "announcement_date",
    "company_name",
    "t7_anchor_definition",
    "t7_market_benchmark_source",
    "t7_label_threshold",
}

GLOBAL_DATA_DEPENDENT_COLUMNS = {
    "event_signal_score",
    "event_type_x_abnormal_volume",
    "ex_right_date_source_encoded",
}


def select_revision_features(df: pd.DataFrame, include_ticker: bool = False) -> list[str]:
    """Select only columns available no later than the event-session close.

    Global quantile/min-max features from the legacy export are excluded because
    they were computed before chronological splitting.
    """

    excluded = set(AUDIT_AND_TEXT_COLUMNS) | set(GLOBAL_DATA_DEPENDENT_COLUMNS)
    if not include_ticker:
        excluded.add("ticker")
    for column in df.columns:
        if column.startswith(FUTURE_PREFIXES) or "_plus_" in column:
            excluded.add(column)
    features = [column for column in df.columns if column not in excluded and df[column].notna().any()]
    assert_no_future_features(features)
    return features


def assert_no_future_features(features: list[str]) -> None:
    """Fail fast if a future- or target-derived column enters model inputs."""

    unsafe = [
        feature
        for feature in features
        if feature.startswith(FUTURE_PREFIXES) or "_plus_" in feature or feature in GLOBAL_DATA_DEPENDENT_COLUMNS
    ]
    if unsafe:
        raise ValueError(f"Unsafe revision features detected: {unsafe}")
