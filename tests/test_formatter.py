"""Unit tests for compact GMP table and Telegram message formatting."""

from __future__ import annotations

from datetime import datetime

from ipo_gmp.formatter import (
    TELEGRAM_MAX_LEN,
    build_compact_table,
    build_ipo_detail_message,
    build_telegram_gmp_message,
    filter_records,
)
from ipo_gmp.models import GmpSnapshot, IpoCategory, IpoGmpRecord, IpoStatus
from ipo_gmp.scraper import IST


def _sample_records() -> list[IpoGmpRecord]:
    return [
        IpoGmpRecord(
            name="Transline Technologies",
            category=IpoCategory.MAINBOARD,
            status=IpoStatus.UPCOMING,
            issue_price=265.0,
            price_band="₹252–265",
            gmp=16.0,
            gmp_percent=6.04,
            est_listing_price=281.0,
            gain_per_lot="+₹896",
            dates_text="28 Dec – 30 Dec 2026",
            exchange="BSE,NSE",
            url="https://ipomaster.net/ipo/transline-technologies-ipo/gmp",
            source="IPO Master",
        ),
        IpoGmpRecord(
            name="Conceptia Technologies",
            category=IpoCategory.SME,
            status=IpoStatus.OPEN,
            issue_price=81.0,
            gmp=102.0,
            gmp_percent=125.93,
            est_listing_price=183.0,
            source="IPO Master",
        ),
        IpoGmpRecord(
            name="Anjali Labtech",
            category=IpoCategory.MAINBOARD,
            status=IpoStatus.CLOSED,
            issue_price=539.0,
            gmp=264.5,
            gmp_percent=49.07,
            est_listing_price=803.5,
            subscription="108.72x",
            source="IPO Master",
        ),
    ]


def test_filter_records_by_category_and_status() -> None:
    recs = _sample_records()

    active = filter_records(recs, status_filter="active")
    assert [r.name for r in active] == ["Conceptia Technologies", "Transline Technologies"]

    mainboard_active = filter_records(recs, category=IpoCategory.MAINBOARD, status_filter="active")
    assert [r.name for r in mainboard_active] == ["Transline Technologies"]

    sme_open = filter_records(recs, category=IpoCategory.SME, status_filter="open")
    assert [r.name for r in sme_open] == ["Conceptia Technologies"]


def test_compact_table_stays_within_mobile_width() -> None:
    table = build_compact_table(_sample_records(), show_category_tag=True, name_width=18)
    lines = table.splitlines()
    assert len(lines) == 5
    # 18 + 1 + 7 + 1 + 6 + 1 + 6 = 40 chars max per line
    for line in lines:
        assert len(line) == 40, f"Unexpected line width ({len(line)}): {line!r}"
    assert "+125.9%" in table
    assert "₹803.5" in table


def test_telegram_message_respects_length_limit() -> None:
    many = [
        IpoGmpRecord(
            name=f"Long Company Name Number {i}",
            category=IpoCategory.MAINBOARD if i % 2 == 0 else IpoCategory.SME,
            status=IpoStatus.UPCOMING,
            issue_price=100.0 + i,
            gmp=float(i),
            gmp_percent=float(i),
            est_listing_price=100.0 + 2 * i,
            source="IPO Master",
        )
        for i in range(150)
    ]
    snap = GmpSnapshot(
        records=many,
        source_name="IPO Master",
        source_url="https://ipomaster.net/ipo-gmp",
        fetched_at=datetime(2026, 12, 25, 21, 0, tzinfo=IST),
    )
    msg = build_telegram_gmp_message(snap, status_filter="active", max_rows=150)
    assert len(msg) <= TELEGRAM_MAX_LEN
    assert "<pre>" in msg and "</pre>" in msg


def test_detail_message_escapes_html() -> None:
    rec = IpoGmpRecord(
        name="Alpha & Beta <Tech>",
        category=IpoCategory.MAINBOARD,
        status=IpoStatus.UPCOMING,
        issue_price=200.0,
        gmp=25.0,
        gmp_percent=12.5,
        est_listing_price=225.0,
        source="IPO Master",
    )
    card = build_ipo_detail_message(rec)
    assert "Alpha &amp; Beta &lt;Tech&gt;" in card
    assert "₹25 (+12.50%)" in card
