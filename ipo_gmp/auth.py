"""Lightweight HMAC-signed cookie authentication for the IPO GMP web app.

Enabled automatically whenever both APP_USERNAME and APP_PASSWORD are set in
environment variables (e.g. Render Environment or local .env). Never requires
an external database and stores no plaintext password in cookies.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import time
from typing import Optional

from fastapi import Request

SESSION_COOKIE_NAME = "ipo_gmp_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def get_auth_config() -> tuple[str, str, str]:
    """Read (username, password, signing_secret) from environment variables."""
    username = os.getenv("APP_USERNAME", "").strip()
    password = os.getenv("APP_PASSWORD", "")
    explicit_secret = os.getenv("AUTH_SECRET", "").strip()
    if explicit_secret:
        secret = explicit_secret
    else:
        # Derive a stable signing key so sessions survive restarts without extra config
        secret = hashlib.sha256(f"ipo-gmp-auth::{username}::{password}".encode("utf-8")).hexdigest()
    return username, password, secret


def is_auth_enabled() -> bool:
    """Return True when both APP_USERNAME and APP_PASSWORD are configured."""
    username, password, _ = get_auth_config()
    return bool(username and password)


def verify_credentials(username: str, password: str) -> bool:
    """Constant-time verification of supplied username and password."""
    expected_user, expected_pass, _ = get_auth_config()
    if not expected_user or not expected_pass:
        return False
    user_ok = hmac.compare_digest(username.strip(), expected_user)
    pass_ok = hmac.compare_digest(password, expected_pass)
    return user_ok and pass_ok


def create_session_token(username: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Create a signed, expiring session token: base64(user:exp).hmac_hex."""
    _, _, secret = get_auth_config()
    expires_at = int(time.time()) + ttl_seconds
    payload = f"{username}:{expires_at}".encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload).decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_session_token(token: Optional[str]) -> Optional[str]:
    """Verify signature, expiration, and active user; return username or None."""
    if not token or "." not in token:
        return None
    expected_user, expected_pass, secret = get_auth_config()
    if not expected_user or not expected_pass:
        return None

    try:
        payload_b64, sig = token.split(".", 1)
    except ValueError:
        return None

    expected_sig = hmac.new(
        secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None

    try:
        decoded = base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8")
        user, exp_str = decoded.rsplit(":", 1)
        exp = int(exp_str)
    except Exception:  # noqa: BLE001
        return None

    if exp < int(time.time()):
        return None
    if not hmac.compare_digest(user, expected_user):
        return None
    return user


def _verify_basic_auth_header(auth_header: Optional[str]) -> Optional[str]:
    """Optional HTTP Basic Auth support for CLI/API requests."""
    if not auth_header or not auth_header.lower().startswith("basic "):
        return None
    try:
        raw = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
        user, pwd = raw.split(":", 1)
    except Exception:  # noqa: BLE001
        return None
    return user if verify_credentials(user, pwd) else None


def get_authenticated_user(request: Request) -> Optional[str]:
    """Return authenticated username from session cookie or HTTP Basic header."""
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    user = verify_session_token(cookie_token)
    if user:
        return user
    return _verify_basic_auth_header(request.headers.get("Authorization"))


def is_https_request(request: Request) -> bool:
    """Detect HTTPS directly or behind reverse proxies (Render, Railway, Nginx)."""
    if request.url.scheme == "https":
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    return forwarded_proto.split(",")[0].strip().lower() == "https"
