"""End-to-end tests for the FastAPI web app (HTML UI, PDF upload, refine, and live GMP API)."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, patch

import pymupdf
from fastapi.testclient import TestClient

import web_app
from ipo_gmp.models import GmpSnapshot, IpoCategory, IpoGmpRecord, IpoStatus
from ipo_gmp.scraper import IST


def _sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        (
            "ZENITH MEDTECH LIMITED\n"
            "Total Offer Size: Rs. 850.00 Crore\n"
            "Fresh Issue: Rs. 680.00 Crore\n"
            "Offer for Sale: Rs. 170.00 Crore\n"
            "Price Band: Rs. 380 to Rs. 400 per share\n"
            "Post-IPO P/E: 22.5x\n"
            "Industry Average P/E: 44.0x\n"
            "Return on Net Worth (RoNW): 28.4%\n"
            "PAT Margin: 16.8%\n"
            "Revenue Growth: 42.5%\n"
            "PAT Growth: 61.0%\n"
            "Debt to Equity: 0.18x\n"
            "Lot Size: 37 shares\n"
        ),
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_web_app_ui_health_predict_and_refine() -> None:
    with TestClient(web_app.app) as client:
        # 1. HTML index page
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Predict IPO GMP from Document" in r_idx.text

        # 2. Health endpoint
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health_json = r_health.json()
        assert health_json["status"] == "ok"
        assert health_json["training_samples"] >= 300

        # 3. Upload PDF to /api/predict
        pdf_bytes = _sample_pdf_bytes()
        r_pred = client.post(
            "/api/predict",
            files={"file": ("zenith_rhp.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_pred.status_code == 200, r_pred.text
        pred = r_pred.json()
        assert pred["company_name"] == "Zenith Medtech"
        assert pred["issue_price"] == 400.0
        assert pred["used_subscription"] is False
        assert pred["session_id"]

        # 4. Refine with subscription via /api/refine (no re-upload)
        r_ref = client.post(
            "/api/refine",
            json={"session_id": pred["session_id"], "price": 400.0, "subscription": 95.0},
        )
        assert r_ref.status_code == 200, r_ref.text
        refined = r_ref.json()
        assert refined["used_subscription"] is True
        assert refined["predicted_gmp_percent"] > pred["predicted_gmp_percent"]

        # 5. Live GMP endpoint (mocked upstream)
        fake_snap = GmpSnapshot(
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
                )
            ],
            source_name="IPO Master",
            source_url="https://ipomaster.net/ipo-gmp",
            fetched_at=datetime(2026, 12, 25, 21, 0, tzinfo=IST),
        )
        with patch.object(web_app.service, "get_snapshot", new=AsyncMock(return_value=fake_snap)):
            r_gmp = client.get("/api/gmp?category=mainboard&status=active")
            assert r_gmp.status_code == 200
            gmp_data = r_gmp.json()
            assert gmp_data["count"] == 1
            assert gmp_data["records"][0]["name"] == "Transline Technologies"
