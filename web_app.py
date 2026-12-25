"""FastAPI web app + optional Telegram webhook server for Indian IPO GMP.

Runs both:
1. Web UI with live Mainboard/SME GMP table + drag-and-drop local IPO PDF predictor.
2. Optional Username + Password authentication (auto-enabled when APP_USERNAME
   and APP_PASSWORD environment variables are set).
3. Optional Telegram bot webhook (/telegram/webhook) when TELEGRAM_BOT_TOKEN and
   WEBHOOK_URL are configured — allowing 100% free single-container hosting on
   Render or Railway.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import tempfile
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from telegram import Update

from ipo_gmp.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    get_authenticated_user,
    is_auth_enabled,
    is_https_request,
    verify_credentials,
)
from ipo_gmp.formatter import filter_records
from ipo_gmp.models import IpoCategory
from ipo_gmp.pdf_extractor import (
    ExtractedIpoFeatures,
    extract_ipo_features_from_pdf,
    extract_ipo_features_from_text,
)
from ipo_gmp.predictor import GmpPrediction, LocalGmpPredictor
from ipo_gmp.scraper import GmpService
from ipo_gmp.telegram_bot import create_application

load_dotenv()

logging.basicConfig(
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "ipo_gmp" / "web"
MAX_WEB_UPLOAD_BYTES = 80 * 1024 * 1024  # 80 MB (handles full 500-page SEBI RHPs)
MAX_CACHED_SESSIONS = 64

service = GmpService(
    cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "300")),
    preferred_source=os.getenv("GMP_SOURCE", "auto"),
)
predictor = LocalGmpPredictor()
_feature_sessions: OrderedDict[str, ExtractedIpoFeatures] = OrderedDict()
_tg_app = None
_webhook_secret = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()


def require_api_auth(request: Request) -> Optional[str]:
    """Protect API endpoints when APP_USERNAME & APP_PASSWORD are configured."""
    if not is_auth_enabled():
        return None
    user = get_authenticated_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


def _store_session(features: ExtractedIpoFeatures) -> str:
    sid = secrets.token_urlsafe(12)
    _feature_sessions[sid] = features
    _feature_sessions.move_to_end(sid)
    while len(_feature_sessions) > MAX_CACHED_SESSIONS:
        _feature_sessions.popitem(last=False)
    return sid


def _serialize_prediction(pred: GmpPrediction, session_id: str) -> dict:
    f = pred.features
    extracted = None
    if f is not None:
        extracted = {
            "company_name": f.company_name,
            "category": f.category.value,
            "price_band_low": f.price_band_low,
            "price_band_high": f.price_band_high,
            "issue_size_cr": f.issue_size_cr,
            "fresh_issue_cr": f.fresh_issue_cr,
            "ofs_cr": f.ofs_cr,
            "fresh_issue_ratio": f.fresh_issue_ratio,
            "pe_ratio": f.pe_ratio,
            "industry_pe": f.industry_pe,
            "eps": f.eps,
            "ronw_pct": f.ronw_pct,
            "roce_pct": f.roce_pct,
            "pat_margin_pct": f.pat_margin_pct,
            "ebitda_margin_pct": f.ebitda_margin_pct,
            "revenue_growth_pct": f.revenue_growth_pct,
            "pat_growth_pct": f.pat_growth_pct,
            "debt_to_equity": f.debt_to_equity,
            "lot_size": f.lot_size,
            "subscription_x": f.subscription_x,
            "pages_scanned": f.pages_scanned,
            "total_pages": f.total_pages,
            "source_filename": f.source_filename,
        }

    return {
        "session_id": session_id,
        "company_name": pred.company_name,
        "category": pred.category.value,
        "predicted_gmp_percent": pred.predicted_gmp_percent,
        "low_gmp_percent": pred.low_gmp_percent,
        "high_gmp_percent": pred.high_gmp_percent,
        "issue_price": pred.issue_price,
        "predicted_gmp_rupees": pred.predicted_gmp_rupees,
        "est_listing_price": pred.est_listing_price,
        "est_gain_per_lot": pred.est_gain_per_lot,
        "signal_label": pred.signal_label,
        "confidence": pred.confidence,
        "used_subscription": pred.used_subscription,
        "extracted_signals": pred.extracted_signals,
        "drivers": pred.drivers,
        "warnings": pred.warnings,
        "extracted": extracted,
    }


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid numeric value: {raw!r}") from exc


class LoginRequest(BaseModel):
    username: str
    password: str


class RefineRequest(BaseModel):
    session_id: str
    price: Optional[float] = None
    subscription: Optional[float] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _tg_app
    stats = await asyncio.to_thread(predictor.train)
    logger.info(
        "Local GMP Predictor ready (%d IPOs | Fund MAE: ±%.2f%% | +Sub MAE: ±%.2f%% | Auth: %s)",
        int(stats["samples"]),
        stats["cv_mae_fundamentals"],
        stats["cv_mae_with_subscription"],
        "enabled" if is_auth_enabled() else "disabled",
    )

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    webhook_url = os.getenv("WEBHOOK_URL", "").strip().rstrip("/")
    if token and token != "your_telegram_bot_token_here" and webhook_url:
        try:
            _tg_app = create_application(token=token, service=service, predictor=predictor)
            await _tg_app.initialize()
            await _tg_app.start()
            target = f"{webhook_url}/telegram/webhook"
            await _tg_app.bot.set_webhook(
                url=target,
                secret_token=_webhook_secret or None,
                drop_pending_updates=True,
            )
            logger.info("Telegram webhook registered at %s", target)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialize Telegram webhook: %s", exc)
            _tg_app = None

    yield

    if _tg_app is not None:
        await _tg_app.stop()
        await _tg_app.shutdown()


app = FastAPI(
    title="Indian IPO GMP Tracker & Local PDF Predictor",
    version="1.1.0",
    lifespan=lifespan,
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_model=None)
async def index(request: Request):
    if is_auth_enabled() and not get_authenticated_user(request):
        return RedirectResponse(url="/login", status_code=302)
    return FileResponse(WEB_DIR / "index.html")


@app.get("/login", response_model=None)
async def login_page(request: Request):
    if not is_auth_enabled() or get_authenticated_user(request):
        return RedirectResponse(url="/", status_code=302)
    return FileResponse(WEB_DIR / "login.html")


@app.post("/api/login")
async def api_login(payload: LoginRequest, request: Request, response: Response) -> dict:
    if not is_auth_enabled():
        return {"ok": True, "auth_enabled": False}
    if not verify_credentials(payload.username, payload.password):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    token = create_session_token(payload.username.strip())
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )
    return {"ok": True, "username": payload.username.strip()}


@app.post("/api/logout")
async def api_logout(response: Response) -> dict:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/me")
async def api_me(request: Request) -> dict:
    enabled = is_auth_enabled()
    user = get_authenticated_user(request) if enabled else None
    return {
        "auth_enabled": enabled,
        "authenticated": (user is not None) if enabled else True,
        "username": user,
    }


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "auth_enabled": is_auth_enabled(),
        "training_samples": predictor.training_samples,
        "cv_mae_fundamentals": round(predictor.cv_mae_fundamentals, 2),
        "cv_mae_with_subscription": round(predictor.cv_mae_with_subscription, 2),
        "telegram_webhook_active": _tg_app is not None,
    }


@app.get("/api/gmp")
async def get_live_gmp(
    category: str = "all",
    status: str = "active",
    refresh: bool = False,
    _user: Optional[str] = Depends(require_api_auth),
) -> dict:
    cat_enum: Optional[IpoCategory] = None
    if category.lower() == "mainboard":
        cat_enum = IpoCategory.MAINBOARD
    elif category.lower() == "sme":
        cat_enum = IpoCategory.SME

    status_key = status.lower() if status.lower() in {"active", "open", "upcoming", "all"} else "active"

    try:
        snapshot = await service.get_snapshot(force_refresh=refresh)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Live GMP fetch failed: {exc}") from exc

    rows = filter_records(snapshot.records, category=cat_enum, status_filter=status_key)
    serialized = []
    for rec in rows:
        d = asdict(rec)
        d["category"] = rec.category.value
        d["status"] = rec.status.value
        d["open_date"] = rec.open_date.isoformat() if rec.open_date else None
        d["close_date"] = rec.close_date.isoformat() if rec.close_date else None
        serialized.append(d)

    return {
        "source_name": snapshot.source_name,
        "source_url": snapshot.source_url,
        "fetched_at": snapshot.fetched_at.strftime("%d %b %Y, %I:%M %p IST"),
        "count": len(serialized),
        "records": serialized,
    }


@app.post("/api/predict")
async def predict_from_upload(
    file: UploadFile = File(...),
    price: Optional[str] = Form(default=None),
    subscription: Optional[str] = Form(default=None),
    _user: Optional[str] = Depends(require_api_auth),
) -> dict:
    filename = file.filename or "ipo_document.pdf"
    lower = filename.lower()
    is_pdf = lower.endswith(".pdf") or file.content_type == "application/pdf"
    is_txt = lower.endswith((".txt", ".md")) or (
        file.content_type is not None and file.content_type.startswith("text/")
    )
    if not (is_pdf or is_txt):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a PDF (RHP, DRHP, Broker Note) or .txt IPO summary.",
        )

    price_val = _parse_optional_float(price)
    sub_val = _parse_optional_float(subscription)

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_WEB_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_WEB_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )

    try:
        if is_pdf:
            with tempfile.TemporaryDirectory(prefix="ipo_web_") as tmp_dir:
                tmp_path = Path(tmp_dir) / Path(filename).name
                tmp_path.write_bytes(content)
                features = await asyncio.to_thread(extract_ipo_features_from_pdf, tmp_path)
        else:
            raw_text = content.decode("utf-8", errors="ignore")
            features = await asyncio.to_thread(extract_ipo_features_from_text, raw_text, filename)

        pred = await asyncio.to_thread(
            predictor.predict,
            features,
            price_override=price_val,
            subscription_override=sub_val,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Web PDF prediction failed for %s: %s", filename, exc)
        raise HTTPException(status_code=422, detail=f"Could not parse IPO document: {exc}") from exc

    sid = _store_session(features)
    return _serialize_prediction(pred, session_id=sid)


@app.post("/api/refine")
async def refine_prediction(
    payload: RefineRequest,
    _user: Optional[str] = Depends(require_api_auth),
) -> dict:
    features = _feature_sessions.get(payload.session_id)
    if features is None:
        raise HTTPException(
            status_code=404,
            detail="Document session expired. Please re-upload your IPO PDF.",
        )

    pred = await asyncio.to_thread(
        predictor.predict,
        features,
        price_override=payload.price,
        subscription_override=payload.subscription,
    )
    return _serialize_prediction(pred, session_id=payload.session_id)


@app.post("/telegram/webhook")
async def telegram_webhook(request: Request) -> JSONResponse:
    if _tg_app is None:
        raise HTTPException(status_code=503, detail="Telegram webhook is not configured.")
    if _webhook_secret:
        header_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if header_secret != _webhook_secret:
            raise HTTPException(status_code=403, detail="Invalid webhook secret.")

    data = await request.json()
    update = Update.de_json(data, _tg_app.bot)
    await _tg_app.process_update(update)
    return JSONResponse({"ok": True})


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("web_app:app", host="0.0.0.0", port=port)
