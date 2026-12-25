"""Unit tests for IPO Master and The IPO List HTML parsers and fallback caching."""

from __future__ import annotations

from datetime import date, datetime
from unittest.mock import AsyncMock, patch

import pytest

from ipo_gmp.models import GmpSnapshot, IpoCategory, IpoStatus
from ipo_gmp.scraper import (
    IST,
    GmpService,
    parse_ipomaster_html,
    parse_theipolist_html,
)

SAMPLE_IPOMASTER_HTML = """
<table>
  <thead>
    <tr>
      <th>IPO</th><th>GMP</th><th>GMP %</th><th>Est. listing</th>
      <th>Gain / lot</th><th>Subs.</th><th>Price</th><th>Size</th><th>Dates</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>
        <a href="https://ipomaster.net/ipo/conceptia-technologies-ipo/gmp">Conceptia Technologies IPO</a>
        <span><span>SME</span> NSE</span>
      </th>
      <td>₹50</td>
      <td><span>+61.73%</span></td>
      <td>₹131</td>
      <td>+₹80,000</td>
      <td>—</td>
      <td>₹81</td>
      <td>₹21.07 Cr</td>
      <td><time datetime="2026-12-28">28 Dec</time> – <time datetime="2026-12-30">30 Dec 2026</time></td>
    </tr>
    <tr>
      <th>
        <a href="https://ipomaster.net/ipo/transline-technologies-ipo/gmp">Transline Technologies IPO</a>
        <span><span>Mainboard</span> BSE,NSE</span>
      </th>
      <td>₹16</td>
      <td><span>+6.04%</span></td>
      <td>₹281</td>
      <td>+₹896</td>
      <td>1.52x</td>
      <td>₹265</td>
      <td>₹429.07 Cr</td>
      <td><time datetime="2026-12-24">24 Dec</time> – <time datetime="2026-12-26">26 Dec 2026</time></td>
    </tr>
    <tr>
      <th>
        <a href="https://ipomaster.net/ipo/anjali-labtech-ipo/gmp">Anjali Labtech IPO</a>
        <span><span>Mainboard</span> BSE,NSE</span>
      </th>
      <td>₹264.5</td>
      <td><span>+49.07%</span></td>
      <td>₹803.5</td>
      <td>+₹7,141.5</td>
      <td>108.72x</td>
      <td>₹539</td>
      <td>₹1,100.00 Cr</td>
      <td><time datetime="2026-12-18">18 Dec</time> – <time datetime="2026-12-22">22 Dec 2026</time></td>
    </tr>
  </tbody>
</table>
"""

SAMPLE_THEIPOLIST_HTML = """
<table>
  <caption>Mainboard IPO GMP today</caption>
  <tbody>
    <tr>
      <th><a href="/ipo-details/oswal-cables">Oswal Cables</a></th>
      <td><span>Upcoming</span><span>Opens 28 Dec</span></td>
      <td>₹100–106</td>
      <td><span>+₹6</span><span>5.66% of price</span></td>
      <td>₹112</td>
      <td>–</td>
    </tr>
    <tr>
      <th><a href="/ipo-details/ndr-invit">NDR InvIT Trust</a></th>
      <td><span>Closed</span><span>Lists 31 Dec</span></td>
      <td>₹144–145</td>
      <td><span>No GMP</span></td>
      <td>–</td>
      <td>1.29×</td>
    </tr>
  </tbody>
</table>
<table>
  <caption>SME IPO GMP today</caption>
  <tbody>
    <tr>
      <th><a href="/ipo-details/conceptia-technologies">Conceptia Technologies</a></th>
      <td><span>Open</span><span>Closes 30 Dec</span></td>
      <td>₹77–81</td>
      <td><span>+₹50</span><span>61.73% of price</span></td>
      <td>₹131</td>
      <td>4.20×</td>
    </tr>
  </tbody>
</table>
<table>
  <caption>Recently listed IPOs: last GMP before listing and listing gain</caption>
  <tbody>
    <tr>
      <th><a href="/ipo-details/carlsberg-india">Carlsberg India</a></th>
      <td>24 Dec 2026</td>
      <td>₹404–425</td>
      <td><span>₹129</span><span>30.35% of price</span></td>
      <td>+19.76%</td>
    </tr>
  </tbody>
</table>
"""


def test_parse_ipomaster_html_statuses_and_fields() -> None:
    records = parse_ipomaster_html(SAMPLE_IPOMASTER_HTML, today=date(2026, 12, 25))
    assert len(records) == 3

    conceptia, transline, anjali = records
    assert conceptia.name == "Conceptia Technologies"
    assert conceptia.category == IpoCategory.SME
    assert conceptia.status == IpoStatus.UPCOMING
    assert conceptia.issue_price == 81.0
    assert conceptia.gmp == 50.0
    assert conceptia.gmp_percent == 61.73
    assert conceptia.est_listing_price == 131.0
    assert conceptia.exchange == "NSE"
    assert conceptia.subscription is None

    assert transline.name == "Transline Technologies"
    assert transline.category == IpoCategory.MAINBOARD
    assert transline.status == IpoStatus.OPEN
    assert transline.subscription == "1.52x"

    assert anjali.name == "Anjali Labtech"
    assert anjali.status == IpoStatus.CLOSED
    assert anjali.gmp == 264.5
    assert anjali.est_listing_price == 803.5


def test_parse_theipolist_html_skips_recently_listed() -> None:
    records = parse_theipolist_html(SAMPLE_THEIPOLIST_HTML)
    assert len(records) == 3

    names = [r.name for r in records]
    assert "Carlsberg India" not in names

    oswal, ndr, conceptia = records
    assert oswal.category == IpoCategory.MAINBOARD
    assert oswal.status == IpoStatus.UPCOMING
    assert oswal.issue_price == 106.0
    assert oswal.gmp == 6.0
    assert oswal.gmp_percent == 5.66
    assert oswal.est_listing_price == 112.0
    assert oswal.url == "https://theipolist.in/ipo-details/oswal-cables"

    assert ndr.gmp is None
    assert ndr.gmp_percent is None
    assert ndr.est_listing_price is None

    assert conceptia.category == IpoCategory.SME
    assert conceptia.status == IpoStatus.OPEN
    assert conceptia.subscription == "4.20×"


@pytest.mark.asyncio
async def test_service_uses_cache_and_force_refresh() -> None:
    service = GmpService(cache_ttl_seconds=300)
    fake_snap = GmpSnapshot(
        records=[],
        source_name="IPO Master",
        source_url="https://ipomaster.net/ipo-gmp",
        fetched_at=datetime(2026, 12, 25, 21, 0, tzinfo=IST),
    )

    with patch.object(service, "_fetch_with_fallback", new=AsyncMock(return_value=fake_snap)) as mock_fetch:
        snap1 = await service.get_snapshot()
        snap2 = await service.get_snapshot()
        assert snap1 is snap2
        assert mock_fetch.await_count == 1

        await service.get_snapshot(force_refresh=True)
        assert mock_fetch.await_count == 2
