"""
Step 4A: Lightweight Signed Session Token Authentication (HMAC-SHA256)
Modules applied:
  - Fundamentals of Data Communication and Security (Signed Bearer Tokens, Expiration, Constant-time Check)
  - Development of Enterprise Applications I (FastAPI Security Dependencies)
"""

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Dict, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

SECRET_KEY = os.getenv("AUTH_SECRET_KEY", "nsbm-ethical-churn-dev-secret-2026")
security_scheme = HTTPBearer(auto_error=False)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


def create_access_token(
    username: str, role: str, expires_minutes: int = 480
) -> str:
    """Create a compact HMAC-SHA256 signed Bearer token (payload.signature)."""
    payload = {
        "sub": username,
        "role": role,
        "exp": int(time.time()) + (expires_minutes * 60),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    signature = hmac.new(
        SECRET_KEY.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload_b64}.{signature}"


def verify_access_token(token: str) -> Optional[Dict[str, str]]:
    """Verify token signature and expiration. Returns user dict or None."""
    try:
        payload_b64, received_sig = token.split(".", 1)
    except ValueError:
        return None

    expected_sig = hmac.new(
        SECRET_KEY.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(received_sig, expected_sig):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None

    if int(payload.get("exp", 0)) < int(time.time()):
        return None

    username = payload.get("sub")
    role = payload.get("role", "analyst")
    if not username:
        return None

    return {"username": str(username), "role": str(role)}


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
) -> Dict[str, str]:
    """FastAPI dependency protecting endpoints with Bearer token auth."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in first.",
        )

    user = verify_access_token(credentials.credentials)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session token. Please log in again.",
        )
    return user
