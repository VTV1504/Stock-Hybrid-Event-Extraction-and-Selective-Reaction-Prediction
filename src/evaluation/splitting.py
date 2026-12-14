"""Chronological train/calibration/final-test splitting with purge and embargo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import RevisionConfig


@dataclass(frozen=True)
class RevisionSplit:
    """Data partitions and auditable removal statistics."""

    train: pd.DataFrame
    calibration_fit: pd.DataFrame
    calibration_policy: pd.DataFrame
    final_test: pd.DataFrame
    excluded: pd.DataFrame
    audit: dict[str, Any]


def trading_calendar(price_data: pd.DataFrame) -> pd.DatetimeIndex:
    """Build a sorted market-session union from real price observations."""

    dates = pd.to_datetime(price_data["date"], errors="coerce").dropna().dt.normalize().unique()
    return pd.DatetimeIndex(dates).sort_values()


def add_outcome_end_date(
    df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    horizon: int,
    date_column: str = "adjusted_event_date",
) -> pd.DataFrame:
    """Attach the trading session used by the maximum label horizon."""

    output = df.copy()
    event_dates = pd.to_datetime(output[date_column], errors="coerce").dt.normalize()
    calendar_values = calendar.values.astype("datetime64[ns]")
    positions = np.searchsorted(calendar_values, event_dates.values.astype("datetime64[ns]"), side="left")
    outcome_positions = positions + int(horizon)
    valid = event_dates.notna().to_numpy() & (positions < len(calendar)) & (outcome_positions < len(calendar))
    outcome = np.full(len(output), np.datetime64("NaT"), dtype="datetime64[ns]")
    outcome[valid] = calendar_values[outcome_positions[valid]]
    output["outcome_end_date"] = pd.to_datetime(outcome)
    output["event_date_revision"] = event_dates
    return output


def _first_sessions(calendar: pd.DatetimeIndex, start: pd.Timestamp, count: int) -> set[pd.Timestamp]:
    if count <= 0:
        return set()
    sessions = calendar[calendar >= start][:count]
    return {pd.Timestamp(value).normalize() for value in sessions}


def chronological_revision_split(
    df: pd.DataFrame,
    price_data: pd.DataFrame,
    config: RevisionConfig,
) -> RevisionSplit:
    """Create untouched chronological partitions with maximum-horizon purging."""

    calendar = trading_calendar(price_data)
    framed = add_outcome_end_date(df, calendar, config.purge_window)
    dates = framed["event_date_revision"]
    raw_masks = {
        "train": dates.between(config.train_start, config.train_end),
        "calibration_fit": dates.between(config.calibration_start, config.calibration_fit_end),
        "calibration_policy": dates.between(config.calibration_fit_end + pd.Timedelta(days=1), config.calibration_end),
        "final_test": dates.between(config.final_test_start, config.final_test_end),
    }
    end_dates = {
        "train": config.train_end,
        "calibration_fit": config.calibration_fit_end,
        "calibration_policy": config.calibration_end,
        "final_test": config.final_test_end,
    }
    embargo_sessions = {
        "train": set(),
        "calibration_fit": _first_sessions(calendar, config.calibration_start, config.embargo_window),
        "calibration_policy": _first_sessions(
            calendar, config.calibration_fit_end + pd.Timedelta(days=1), config.embargo_window
        ),
        "final_test": _first_sessions(calendar, config.final_test_start, config.embargo_window),
    }
    partitions: dict[str, pd.DataFrame] = {}
    excluded_frames: list[pd.DataFrame] = []
    audit: dict[str, Any] = {
        "max_horizon": config.max_horizon,
        "purge_window": config.purge_window,
        "embargo_window": config.embargo_window,
        "calendar_min": calendar.min().date().isoformat(),
        "calendar_max": calendar.max().date().isoformat(),
        "boundaries": {
            "train_end": config.train_end.date().isoformat(),
            "calibration_start": config.calibration_start.date().isoformat(),
            "calibration_fit_end": config.calibration_fit_end.date().isoformat(),
            "calibration_end": config.calibration_end.date().isoformat(),
            "final_test_start": config.final_test_start.date().isoformat(),
        },
        "partitions": {},
    }
    covered = pd.Series(False, index=framed.index)
    for name, raw_mask in raw_masks.items():
        covered |= raw_mask
        raw = framed.loc[raw_mask].copy()
        missing_outcome = raw["outcome_end_date"].isna()
        purged = raw["outcome_end_date"] > end_dates[name]
        embargoed = raw["event_date_revision"].isin(embargo_sessions[name])
        keep = ~(missing_outcome | purged | embargoed)
        partition = raw.loc[keep].copy()
        partitions[name] = partition
        for reason, mask in [
            ("missing_outcome_session", missing_outcome),
            ("purged_label_overlap", purged),
            ("embargo", embargoed),
        ]:
            removed = raw.loc[mask & ~pd.Series(False, index=raw.index)].copy()
            if not removed.empty:
                removed["exclusion_reason"] = reason
                removed["partition_candidate"] = name
                excluded_frames.append(removed)
        audit["partitions"][name] = {
            "original": len(raw),
            "purged": int(purged.sum()),
            "embargoed": int(embargoed.sum()),
            "missing_outcome": int(missing_outcome.sum()),
            "final": len(partition),
            "event_min": _date_or_none(partition["event_date_revision"].min()),
            "event_max": _date_or_none(partition["event_date_revision"].max()),
            "outcome_max": _date_or_none(partition["outcome_end_date"].max()),
        }
    outside = framed.loc[~covered | framed["event_date_revision"].isna()].copy()
    if not outside.empty:
        outside["exclusion_reason"] = "outside_protocol_or_missing_date"
        outside["partition_candidate"] = "none"
        excluded_frames.append(outside)
    excluded = pd.concat(excluded_frames, ignore_index=True) if excluded_frames else pd.DataFrame()
    result = RevisionSplit(excluded=excluded, audit=audit, **partitions)
    assert_split_integrity(result, config)
    return result


def assert_split_integrity(split: RevisionSplit, config: RevisionConfig) -> None:
    """Ensure partition ordering and maximum-label outcomes do not cross boundaries."""

    partitions = [split.train, split.calibration_fit, split.calibration_policy, split.final_test]
    for left, right in zip(partitions, partitions[1:]):
        if not left.empty and not right.empty and left["event_date_revision"].max() >= right["event_date_revision"].min():
            raise AssertionError("Chronological partitions overlap or are out of order.")
    for frame, boundary in [
        (split.train, config.train_end),
        (split.calibration_fit, config.calibration_fit_end),
        (split.calibration_policy, config.calibration_end),
        (split.final_test, config.final_test_end),
    ]:
        if not frame.empty and (frame["outcome_end_date"] > boundary).any():
            raise AssertionError(f"Outcome window crosses partition boundary {boundary.date()}.")


def _date_or_none(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()
