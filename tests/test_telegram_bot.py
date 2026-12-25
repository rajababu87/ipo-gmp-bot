"""Unit tests for Telegram bot command and callback handlers."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ipo_gmp.models import GmpSnapshot, IpoCategory, IpoGmpRecord, IpoStatus
from ipo_gmp.scraper import IST
from ipo_gmp.telegram_bot import IpoGmpTelegramBot


def _make_service() -> SimpleNamespace:
    snap = GmpSnapshot(
        records=[
            IpoGmpRecord(
                name="Transline Technologies",
                category=IpoCategory.MAINBOARD,
                status=IpoStatus.UPCOMING,
                issue_price=265.0,
                gmp=16.0,
                gmp_percent=6.04,
                est_listing_price=281.0,
                source="IPO Master",
            ),
            IpoGmpRecord(
                name="Conceptia Technologies",
                category=IpoCategory.SME,
                status=IpoStatus.UPCOMING,
                issue_price=81.0,
                gmp=50.0,
                gmp_percent=61.73,
                est_listing_price=131.0,
                source="IPO Master",
            ),
        ],
        source_name="IPO Master",
        source_url="https://ipomaster.net/ipo-gmp",
        fetched_at=datetime(2026, 12, 25, 21, 0, tzinfo=IST),
    )
    return SimpleNamespace(get_snapshot=AsyncMock(return_value=snap))


@pytest.mark.asyncio
async def test_gmp_command_replies_with_table_and_buttons() -> None:
    service = _make_service()
    bot = IpoGmpTelegramBot(service)  # type: ignore[arg-type]

    reply_mock = AsyncMock()
    update = SimpleNamespace(effective_message=SimpleNamespace(reply_text=reply_mock))
    context = SimpleNamespace(args=[])

    await bot.gmp_cmd(update, context)  # type: ignore[arg-type]

    reply_mock.assert_awaited_once()
    sent_text = reply_mock.call_args.args[0]
    assert "Conceptia" in sent_text
    assert "Transline" in sent_text
    assert reply_mock.call_args.kwargs["reply_markup"] is not None


@pytest.mark.asyncio
async def test_search_command_returns_detail_card() -> None:
    service = _make_service()
    bot = IpoGmpTelegramBot(service)  # type: ignore[arg-type]

    reply_mock = AsyncMock()
    update = SimpleNamespace(effective_message=SimpleNamespace(reply_text=reply_mock))
    context = SimpleNamespace(args=["transline"])

    await bot.search_cmd(update, context)  # type: ignore[arg-type]

    reply_mock.assert_awaited_once()
    sent_text = reply_mock.call_args.args[0]
    assert "Transline Technologies" in sent_text
    assert "₹281" in sent_text


@pytest.mark.asyncio
async def test_callback_handler_filters_sme_and_refreshes() -> None:
    service = _make_service()
    bot = IpoGmpTelegramBot(service)  # type: ignore[arg-type]

    query = SimpleNamespace(
        data="gmp:sme:active:1",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    update = SimpleNamespace(callback_query=query)
    context = SimpleNamespace()

    await bot.callback_handler(update, context)  # type: ignore[arg-type]

    service.get_snapshot.assert_awaited_once_with(force_refresh=True)
    query.edit_message_text.assert_awaited_once()
    edited_text = query.edit_message_text.call_args.kwargs["text"]
    assert "Conceptia" in edited_text
    assert "Transline" not in edited_text
