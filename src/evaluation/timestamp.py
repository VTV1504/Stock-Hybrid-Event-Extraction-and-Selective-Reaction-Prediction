"""Prediction timestamp policy for daily event-reaction models."""

from __future__ import annotations

from datetime import time
from zoneinfo import ZoneInfo

import pandas as pd

VIETNAM_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
CONSERVATIVE_AFTER_CLOSE = time(15, 0)


def get_prediction_timestamp(event_session_date: object, policy: str = "after_event_session_close") -> pd.Timestamp:
    """Return the declared timestamp at which event-session features are available.

    The current daily feature set includes close_a and volume_a, so the only
    defensible timestamp is after the event trading session has closed.
    """

    if policy != "after_event_session_close":
        raise ValueError(f"Unsupported prediction timestamp policy: {policy}")
    date = pd.Timestamp(event_session_date)
    if pd.isna(date):
        return pd.NaT
    naive = pd.Timestamp.combine(date.date(), CONSERVATIVE_AFTER_CLOSE)
    return naive.tz_localize(VIETNAM_TZ)
