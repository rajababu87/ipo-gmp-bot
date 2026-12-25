"""Data models for Indian IPO Grey Market Premium (GMP) records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Optional


class IpoCategory(str, Enum):
    """Exchange board category for an Indian IPO."""

    MAINBOARD = "Mainboard"
    SME = "SME"
    UNKNOWN = "Unknown"


class IpoStatus(str, Enum):
    """Current lifecycle status of an IPO."""

    OPEN = "Open"
    UPCOMING = "Upcoming"
    CLOSED = "Closed"
    LISTED = "Listed"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class IpoGmpRecord:
    """Normalized GMP record for a single Mainboard or SME IPO."""

    name: str
    category: IpoCategory
    status: IpoStatus
    issue_price: Optional[float] = None
    price_band: Optional[str] = None
    gmp: Optional[float] = None
    gmp_percent: Optional[float] = None
    est_listing_price: Optional[float] = None
    gain_per_lot: Optional[str] = None
    subscription: Optional[str] = None
    issue_size: Optional[str] = None
    dates_text: Optional[str] = None
    open_date: Optional[date] = None
    close_date: Optional[date] = None
    exchange: Optional[str] = None
    url: Optional[str] = None
    source: str = ""

    @property
    def short_category(self) -> str:
        """Return compact single-letter category tag for mobile tables."""
        if self.category == IpoCategory.MAINBOARD:
            return "M"
        if self.category == IpoCategory.SME:
            return "S"
        return "?"

    @property
    def is_open_or_upcoming(self) -> bool:
        """True if the IPO is currently open for bidding or upcoming."""
        return self.status in (IpoStatus.OPEN, IpoStatus.UPCOMING)


@dataclass(frozen=True)
class GmpSnapshot:
    """A fetched snapshot of IPO GMP records with metadata."""

    records: list[IpoGmpRecord]
    source_name: str
    source_url: str
    fetched_at: datetime
