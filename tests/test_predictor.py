"""End-to-end tests for local IPO PDF extraction, ML GMP prediction, and Telegram PDF upload."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pymupdf
import pytest

from ipo_gmp.formatter import build_prediction_cli_output, build_prediction_telegram_message
from ipo_gmp.models import IpoCategory
from ipo_gmp.pdf_extractor import extract_ipo_features_from_pdf, extract_ipo_features_from_text
from ipo_gmp.predictor import LocalGmpPredictor
from ipo_gmp.telegram_bot import IpoGmpTelegramBot


def _make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


STRONG_MAINBOARD_RHP = """
RED HERRING PROSPECTUS
Zenith MedTech Limited

OFFER DETAILS
Total Offer Size: aggregating up to ₹850.00 Crore
Fresh Issue: aggregating up to ₹680.00 Crore
Offer for Sale: aggregating up to ₹170.00 Crore
Price Band: ₹380 to ₹400 per Equity Share
Lot Size: 37 shares

BASIS FOR ISSUE PRICE & KEY PERFORMANCE INDICATORS
Post-IPO P/E: 22.5x
Industry Average P/E: 44.0x
Return on Net Worth (RoNW): 28.4%
PAT Margin: 16.8%
Revenue Growth (CAGR): 42.5%
PAT Growth (CAGR): 61.0%
Debt to Equity Ratio: 0.18x
"""

WEAK_MEGA_OFS_RHP = """
RED HERRING PROSPECTUS
Legacy Heavy Motors Limited

OFFER DETAILS
Issue Size: ₹18,500 Crore
100% Offer for Sale (OFS)
Price Band: ₹1,865 to ₹1,960 per share
Lot Size: 7 shares

BASIS FOR ISSUE PRICE
P/E Ratio: 95.0x
Industry P/E: 35.0x
RoNW: 4.5%
PAT Margin: 2.1%
Revenue Growth: 3.0%
PAT Growth: -12.0%
Debt to Equity: 2.4x
"""

SME_DRHP_NO_PRICE = """
DRAFT RED HERRING PROSPECTUS
Nova Precision Components Limited
Proposed listing on NSE Emerge SME Platform

Issue Size: ₹240 million
100% Fresh Issue
Basic EPS: ₹9.50
Industry P/E: 32.0x
RoNW: 31.2%
PAT Margin: 14.5%
Revenue CAGR: 45.0%
PAT CAGR: 68.0%
Debt to Equity: 0.25x
Lot Size: 1,200 shares
"""


def test_pdf_extractor_parses_real_pdf_and_converts_millions(tmp_path: Path) -> None:
    pdf_path = _make_pdf(tmp_path / "nova_drhp.pdf", [SME_DRHP_NO_PRICE])
    features = extract_ipo_features_from_pdf(pdf_path)

    assert features.company_name == "Nova Precision Components"
    assert features.category == IpoCategory.SME
    assert features.issue_size_cr == 24.0  # 240 million == 24 Cr
    assert features.fresh_issue_ratio == 1.0
    assert features.price_band_high is None
    assert features.eps == 9.5
    assert features.industry_pe == 32.0
    assert features.ronw_pct == 31.2
    assert features.revenue_growth_pct == 45.0
    assert features.pat_growth_pct == 68.0
    assert features.lot_size == 1200
    assert any("Price band not found" in w for w in features.warnings)


def test_local_predictor_ranks_strong_ipo_above_weak_mega_ofs(tmp_path: Path) -> None:
    predictor = LocalGmpPredictor()
    stats = predictor.train()
    assert stats["samples"] >= 50
    assert stats["cv_mae_with_subscription"] < stats["cv_mae_fundamentals"]

    strong_pdf = _make_pdf(tmp_path / "zenith_rhp.pdf", [STRONG_MAINBOARD_RHP])
    weak_pdf = _make_pdf(tmp_path / "legacy_rhp.pdf", [WEAK_MEGA_OFS_RHP])

    strong_pred = predictor.predict(extract_ipo_features_from_pdf(strong_pdf))
    weak_pred = predictor.predict(extract_ipo_features_from_pdf(weak_pdf))

    assert strong_pred.issue_price == 400.0
    assert strong_pred.predicted_gmp_rupees is not None
    assert strong_pred.est_listing_price is not None
    assert strong_pred.confidence == "High"
    assert strong_pred.predicted_gmp_percent > weak_pred.predicted_gmp_percent + 15.0

    # Subscription boost should meaningfully lift predicted GMP%
    low_sub = predictor.predict(
        extract_ipo_features_from_pdf(strong_pdf), subscription_override=1.2
    )
    high_sub = predictor.predict(
        extract_ipo_features_from_pdf(strong_pdf), subscription_override=95.0
    )
    assert high_sub.predicted_gmp_percent > low_sub.predicted_gmp_percent + 15.0

    # Formatters render cleanly without errors
    tg_msg = build_prediction_telegram_message(strong_pred)
    cli_out = build_prediction_cli_output(strong_pred)
    assert "Zenith MedTech" in tg_msg and "<pre>" in tg_msg
    assert "Zenith MedTech" in cli_out and "Extracted Metrics:" in cli_out


def test_drhp_price_override_computes_pe_and_listing_price() -> None:
    features = extract_ipo_features_from_text(SME_DRHP_NO_PRICE, filename="nova_drhp.pdf")
    predictor = LocalGmpPredictor()
    pred = predictor.predict(features, price_override=152.0)

    assert pred.issue_price == 152.0
    assert pred.features is not None
    assert pred.features.pe_ratio == 16.0  # 152 / 9.5
    assert pred.predicted_gmp_rupees is not None
    assert pred.est_listing_price is not None
    assert pred.est_gain_per_lot is not None


@pytest.mark.asyncio
async def test_telegram_document_upload_and_refine(tmp_path: Path) -> None:
    source_pdf = _make_pdf(tmp_path / "zenith_rhp.pdf", [STRONG_MAINBOARD_RHP])

    predictor = LocalGmpPredictor()
    bot = IpoGmpTelegramBot(service=SimpleNamespace(), predictor=predictor)  # type: ignore[arg-type]

    async def fake_download(custom_path: str) -> str:
        Path(custom_path).write_bytes(source_pdf.read_bytes())
        return custom_path

    tg_file = SimpleNamespace(download_to_drive=AsyncMock(side_effect=fake_download))
    tg_doc = SimpleNamespace(
        file_name="zenith_rhp.pdf",
        mime_type="application/pdf",
        file_size=source_pdf.stat().st_size,
        get_file=AsyncMock(return_value=tg_file),
    )

    status_msg = SimpleNamespace(edit_text=AsyncMock())
    reply_mock = AsyncMock(return_value=status_msg)
    update = SimpleNamespace(
        effective_message=SimpleNamespace(
            document=tg_doc,
            caption="",
            reply_text=reply_mock,
        )
    )
    context = SimpleNamespace(user_data={}, args=[])

    await bot.document_handler(update, context)  # type: ignore[arg-type]

    status_msg.edit_text.assert_awaited_once()
    edited = status_msg.edit_text.call_args.args[0]
    assert "Zenith MedTech" in edited
    assert "last_ipo_features" in context.user_data

    # Now test /refine with subscription override
    refine_reply = AsyncMock()
    refine_update = SimpleNamespace(effective_message=SimpleNamespace(reply_text=refine_reply))
    refine_ctx = SimpleNamespace(user_data=context.user_data, args=["sub=85"])

    await bot.refine_cmd(refine_update, refine_ctx)  # type: ignore[arg-type]
    refine_reply.assert_awaited_once()
    refined_text = refine_reply.call_args.args[0]
    assert "85x" in refined_text
    assert "Fundamentals + Subscription" in refined_text


def test_sebi_multiline_rhp_tables_extraction() -> None:
    sebi_text = """
ACME LABTECH LIMITED
DETAILS OF THE OFFER TO THE PUBLIC
Type
Fresh Issue size
Offer for Sale size
Total Offer size
Fresh Issue and Offer for Sale
Up to [●] equity shares of face value of ₹5 each aggregating up to ₹ 9,250.00 million
Up to [●] equity shares of face value of ₹5 each aggregating up to ₹ 1,750.00 million
Up to [●] equity shares of face value of ₹5 each aggregating up to ₹ 11,000.00 million

BASIS FOR OFFER PRICE
I. Basic and diluted earnings per share ("EPS")
Fiscal/ Period ended
Basic EPS (in ₹)
March 31, 2026
13.40
13.40
3

III. Industry peer group P/E ratio
Particulars
Industry P/E
Highest
24.49
Lowest
24.49
Average
24.49

IV. Return on Net Worth ("RoNW")
March 31, 2026
48.01
3

Details of KPIs as at and for the three months period ended June 30, 2026:
Particulars
Units
For the three months ended June 30, 2026
2026
2025
2024
Revenue Growth (2)
%
-
30.27%
111.71%
46.01%
Profit After Tax (7)
₹ (in million)
775.84
2,009.23
1,467.88
900.61
Profit After Tax Margin (8)
%
31.59%
32.18%
30.68%
Return on Equity (9)
%
13.92%*
47.99%
59.81%
Debt to Equity Ratio (11)
X
0.25
0.27
0.35
"""
    f = extract_ipo_features_from_text(sebi_text, filename="acme_rhp.pdf")
    assert f.company_name == "Acme Labtech"
    assert f.issue_size_cr == 1100.0
    assert f.fresh_issue_cr == 925.0
    assert f.ofs_cr == 175.0
    assert f.fresh_issue_ratio == 0.841
    assert f.eps == 13.4
    assert f.industry_pe == 24.49
    assert f.ronw_pct == 48.01
    assert f.revenue_growth_pct == 30.27
    assert f.pat_growth_pct == 36.88
    assert f.pat_margin_pct == 32.18
    assert f.debt_to_equity == 0.25

