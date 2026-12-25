"""Async scraper and caching service for Indian IPO GMP data.

Primary source: ipomaster.net/ipo-gmp
Fallback source: theipolist.in/ipo-gmp
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import httpx
from bs4 import BeautifulSoup, Tag

from .models import GmpSnapshot, IpoCategory, IpoGmpRecord, IpoStatus

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

IPOMASTER_URL = "https://ipomaster.net/ipo-gmp"
THEIPOLIST_URL = "https://theipolist.in/ipo-gmp"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9",
}

_NUMBER_RE = re.compile(r"([+\-−]?)\s*₹?\s*(\d+(?:,\d+)*(?:\.\d+)?)")
_PCT_RE = re.compile(r"([+\-−]?)\s*(\d+(?:\.\d+)?)\s*%")


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _strip_ipo_suffix(name: str) -> str:
    cleaned = _clean_text(name)
    cleaned = re.sub(r"\s+IPO$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _parse_number(text: str) -> Optional[float]:
    cleaned = _clean_text(text)
    if not cleaned or cleaned in {"-", "—", "–", "N/A", "No GMP"}:
        return None
    if "no gmp" in cleaned.lower():
        return None
    match = _NUMBER_RE.search(cleaned)
    if not match:
        return None
    sign, raw = match.groups()
    value = float(raw.replace(",", ""))
    if sign in {"-", "−"}:
        value = -value
    return value


def _parse_percent(text: str) -> Optional[float]:
    cleaned = _clean_text(text)
    if not cleaned or "no gmp" in cleaned.lower():
        return None
    match = _PCT_RE.search(cleaned)
    if not match:
        return None
    sign, raw = match.groups()
    value = float(raw)
    if sign in {"-", "−"}:
        value = -value
    return value


def _parse_upper_price(price_text: str) -> Optional[float]:
    """Extract upper band price from strings like '₹252–265' or '₹84'."""
    cleaned = _clean_text(price_text)
    if not cleaned or cleaned in {"-", "—", "–"}:
        return None
    nums = re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", cleaned)
    if not nums:
        return None
    return float(nums[-1].replace(",", ""))


def _parse_iso_date(raw: Optional[str]) -> Optional[date]:
    if not raw:
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _infer_status_from_dates(
    open_dt: Optional[date],
    close_dt: Optional[date],
    today: Optional[date] = None,
) -> IpoStatus:
    ref = today or datetime.now(IST).date()
    if open_dt and close_dt:
        if open_dt <= ref <= close_dt:
            return IpoStatus.OPEN
        if ref < open_dt:
            return IpoStatus.UPCOMING
        return IpoStatus.CLOSED
    if open_dt:
        return IpoStatus.UPCOMING if ref < open_dt else IpoStatus.OPEN
    return IpoStatus.UNKNOWN


def _parse_category(text: str) -> IpoCategory:
    lowered = text.lower()
    if "sme" in lowered:
        return IpoCategory.SME
    if "mainboard" in lowered or "mainline" in lowered:
        return IpoCategory.MAINBOARD
    return IpoCategory.UNKNOWN


def _parse_status_label(text: str) -> IpoStatus:
    lowered = text.lower().strip()
    if "open" in lowered or "closing" in lowered or "live" in lowered:
        return IpoStatus.OPEN
    if "upcoming" in lowered:
        return IpoStatus.UPCOMING
    if "closed" in lowered or "allotted" in lowered:
        return IpoStatus.CLOSED
    if "listed" in lowered:
        return IpoStatus.LISTED
    return IpoStatus.UNKNOWN


def parse_ipomaster_html(
    html: str,
    today: Optional[date] = None,
) -> list[IpoGmpRecord]:
    """Parse IPO GMP table rows from ipomaster.net/ipo-gmp."""
    soup = BeautifulSoup(html, "html.parser")
    target_table: Optional[Tag] = None

    for table in soup.find_all("table"):
        headers = [_clean_text(th.get_text()).lower() for th in table.select("thead th")]
        if "ipo" in headers and any("gmp" in h for h in headers) and any("price" in h for h in headers):
            target_table = table
            break

    if target_table is None:
        raise ValueError("Could not locate IPO GMP table in ipomaster.net HTML")

    records: list[IpoGmpRecord] = []
    tbody = target_table.find("tbody") or target_table

    for tr in tbody.find_all("tr"):
        th = tr.find("th")
        tds = tr.find_all("td")
        if not th or len(tds) < 6:
            continue

        link = th.find("a")
        raw_name = link.get_text() if link else th.get_text()
        name = _strip_ipo_suffix(raw_name)
        if not name:
            continue

        url = link.get("href") if link and link.get("href") else None

        # Extract category badge and exchange text inside the <th> metadata span
        meta_spans = th.find_all("span")
        category = IpoCategory.UNKNOWN
        exchange: Optional[str] = None
        if meta_spans:
            outer_meta = _clean_text(meta_spans[0].get_text())
            category = _parse_category(outer_meta)
            exch_clean = re.sub(r"\b(Mainboard|SME)\b", "", outer_meta, flags=re.IGNORECASE).strip()
            exchange = exch_clean or None

        gmp = _parse_number(tds[0].get_text())
        gmp_percent = _parse_percent(tds[1].get_text())
        est_listing = _parse_number(tds[2].get_text())
        gain_per_lot = _clean_text(tds[3].get_text()) if len(tds) > 3 else None
        subscription = _clean_text(tds[4].get_text()) if len(tds) > 4 else None
        issue_price = _parse_number(tds[5].get_text()) if len(tds) > 5 else None
        issue_size = _clean_text(tds[6].get_text()) if len(tds) > 6 else None

        dates_td = tds[7] if len(tds) > 7 else None
        dates_text = _clean_text(dates_td.get_text()) if dates_td else None
        open_dt: Optional[date] = None
        close_dt: Optional[date] = None
        if dates_td:
            time_tags = dates_td.find_all("time")
            if len(time_tags) >= 1:
                open_dt = _parse_iso_date(time_tags[0].get("datetime"))
            if len(time_tags) >= 2:
                close_dt = _parse_iso_date(time_tags[1].get("datetime"))

        status = _infer_status_from_dates(open_dt, close_dt, today=today)

        if gmp_percent is None and gmp is not None and issue_price and issue_price > 0:
            gmp_percent = round((gmp / issue_price) * 100, 2)
        if est_listing is None and gmp is not None and issue_price is not None:
            est_listing = round(issue_price + gmp, 2)

        if subscription in {"-", "—", "–", ""}:
            subscription = None

        records.append(
            IpoGmpRecord(
                name=name,
                category=category,
                status=status,
                issue_price=issue_price,
                price_band=f"₹{issue_price:g}" if issue_price is not None else None,
                gmp=gmp,
                gmp_percent=gmp_percent,
                est_listing_price=est_listing,
                gain_per_lot=gain_per_lot or None,
                subscription=subscription,
                issue_size=issue_size or None,
                dates_text=dates_text,
                open_date=open_dt,
                close_date=close_dt,
                exchange=exchange,
                url=url,
                source="IPO Master",
            )
        )

    return records


def parse_theipolist_html(html: str) -> list[IpoGmpRecord]:
    """Parse active Mainboard and SME GMP tables from theipolist.in/ipo-gmp."""
    soup = BeautifulSoup(html, "html.parser")
    records: list[IpoGmpRecord] = []

    for table in soup.find_all("table"):
        caption_el = table.find("caption")
        caption = _clean_text(caption_el.get_text()).lower() if caption_el else ""

        # Skip recently listed archive table
        if "recently listed" in caption:
            continue

        if "mainboard" in caption:
            table_category = IpoCategory.MAINBOARD
        elif "sme" in caption:
            table_category = IpoCategory.SME
        else:
            continue

        tbody = table.find("tbody") or table
        for tr in tbody.find_all("tr"):
            th = tr.find("th")
            tds = tr.find_all("td")
            if not th or len(tds) < 4:
                continue

            link = th.find("a")
            if not link:
                continue
            name = _strip_ipo_suffix(link.get_text())
            if not name:
                continue

            href = link.get("href")
            url = (
                f"https://theipolist.in{href}"
                if href and href.startswith("/")
                else href
            )

            # td[0]: Status pill + date hint span
            status_spans = tds[0].find_all("span")
            status_raw = _clean_text(status_spans[0].get_text()) if status_spans else _clean_text(tds[0].get_text())
            dates_hint = _clean_text(status_spans[1].get_text()) if len(status_spans) > 1 else None
            status = _parse_status_label(status_raw)

            # td[1]: Price band
            price_band = _clean_text(tds[1].get_text())
            issue_price = _parse_upper_price(price_band)

            # td[2]: GMP + "% of price"
            gmp_spans = tds[2].find_all("span")
            gmp_raw = _clean_text(gmp_spans[0].get_text()) if gmp_spans else _clean_text(tds[2].get_text())
            pct_raw = _clean_text(gmp_spans[1].get_text()) if len(gmp_spans) > 1 else ""
            gmp = _parse_number(gmp_raw)
            gmp_percent = _parse_percent(pct_raw)

            # td[3]: Implied listing price
            est_listing = _parse_number(tds[3].get_text())

            # td[4]: Subscription
            sub_raw = _clean_text(tds[4].get_text()) if len(tds) > 4 else ""
            subscription = None if sub_raw in {"", "-", "—", "–"} else sub_raw

            if gmp_percent is None and gmp is not None and issue_price and issue_price > 0:
                gmp_percent = round((gmp / issue_price) * 100, 2)
            if est_listing is None and gmp is not None and issue_price is not None:
                est_listing = round(issue_price + gmp, 2)

            records.append(
                IpoGmpRecord(
                    name=name,
                    category=table_category,
                    status=status,
                    issue_price=issue_price,
                    price_band=price_band or None,
                    gmp=gmp,
                    gmp_percent=gmp_percent,
                    est_listing_price=est_listing,
                    subscription=subscription,
                    dates_text=dates_hint,
                    url=url,
                    source="The IPO List",
                )
            )

    if not records:
        raise ValueError("Could not parse any IPO GMP rows from theipolist.in HTML")

    return records


class GmpService:
    """Fetches and caches live Indian IPO GMP data with automatic fallback."""

    def __init__(
        self,
        cache_ttl_seconds: int = 300,
        preferred_source: str = "auto",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.cache_ttl_seconds = max(0, cache_ttl_seconds)
        self.preferred_source = preferred_source.lower().strip()
        self.timeout_seconds = timeout_seconds
        self._cache: Optional[GmpSnapshot] = None
        self._cache_monotonic: float = 0.0
        self._lock = asyncio.Lock()

    async def get_snapshot(self, force_refresh: bool = False) -> GmpSnapshot:
        """Return a cached or freshly fetched GMP snapshot."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._cache is not None
            and (now - self._cache_monotonic) < self.cache_ttl_seconds
        ):
            return self._cache

        async with self._lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._cache is not None
                and (now - self._cache_monotonic) < self.cache_ttl_seconds
            ):
                return self._cache

            snapshot = await self._fetch_with_fallback()
            self._cache = snapshot
            self._cache_monotonic = time.monotonic()
            return snapshot

    async def _fetch_with_fallback(self) -> GmpSnapshot:
        sources = self._ordered_sources()
        errors: list[str] = []

        async with httpx.AsyncClient(
            headers=DEFAULT_HEADERS,
            timeout=self.timeout_seconds,
            follow_redirects=True,
        ) as client:
            for source_key in sources:
                try:
                    if source_key == "ipomaster":
                        resp = await client.get(IPOMASTER_URL)
                        resp.raise_for_status()
                        records = parse_ipomaster_html(resp.text)
                        if records:
                            return GmpSnapshot(
                                records=records,
                                source_name="IPO Master",
                                source_url=IPOMASTER_URL,
                                fetched_at=datetime.now(IST),
                            )
                        raise ValueError("IPO Master returned 0 records")
                    elif source_key == "theipolist":
                        resp = await client.get(THEIPOLIST_URL)
                        resp.raise_for_status()
                        records = parse_theipolist_html(resp.text)
                        if records:
                            return GmpSnapshot(
                                records=records,
                                source_name="The IPO List",
                                source_url=THEIPOLIST_URL,
                                fetched_at=datetime.now(IST),
                            )
                        raise ValueError("The IPO List returned 0 records")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("GMP fetch failed for source %s: %s", source_key, exc)
                    errors.append(f"{source_key}: {exc}")

        raise RuntimeError(f"All IPO GMP sources failed: {'; '.join(errors)}")

    def _ordered_sources(self) -> list[str]:
        if self.preferred_source == "theipolist":
            return ["theipolist", "ipomaster"]
        if self.preferred_source == "ipomaster":
            return ["ipomaster", "theipolist"]
        return ["ipomaster", "theipolist"]
