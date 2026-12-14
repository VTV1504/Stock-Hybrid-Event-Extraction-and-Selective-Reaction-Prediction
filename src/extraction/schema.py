from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


EventType = Literal[
    "cash_dividend",
    "stock_dividend",
    "mixed_dividend",
    "rights_issue",
    "bonus_share",
    "other",
    "unknown",
]


class ExtractedEvent(BaseModel):
    source_url: str
    ticker: Optional[str] = None
    exchange: Optional[str] = None
    company_name: Optional[str] = None
    event_type: EventType = "unknown"
    event_description: Optional[str] = None
    ex_right_date: Optional[str] = Field(default=None, description="YYYY-MM-DD if known")
    record_date: Optional[str] = Field(default=None, description="YYYY-MM-DD if known")
    payment_date: Optional[str] = Field(default=None, description="YYYY-MM-DD if known")
    cash_dividend_rate: Optional[float] = Field(default=None, description="25% -> 0.25")
    cash_dividend_per_share: Optional[float] = Field(default=None, description="VND per share")
    stock_dividend_rate: Optional[float] = Field(default=None, description="20% -> 0.20")
    rights_ratio: Optional[str] = None
    issue_price: Optional[float] = None
    raw_evidence: Optional[str] = None
    confidence: float = 0.0
