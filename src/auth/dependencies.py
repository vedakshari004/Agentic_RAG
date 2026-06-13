from __future__ import annotations

import os
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.auth.models import User, UserStore
from src.auth.service import AuthService

_ENABLE_AUTH = os.getenv("ENABLE_AUTH", "false").lower() == "true"

_bearer = HTTPBearer(auto_error=False)
_store = UserStore()
_service = AuthService(store=_store)


def get_auth_service() -> AuthService:
    return _service


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> User:
    """Hard dependency — raises 401 when auth is enabled and token is invalid/missing."""
    if not _ENABLE_AUTH:
        # Auth disabled: return a synthetic default user so protected endpoints still work
        return User(id="anonymous", username="anonymous", hashed_password="")

    if not credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated.")

    payload = _service.decode_access_token(credentials.credentials)
    if not payload:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token.")

    user = _store.get_by_id(payload["sub"])
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found.")
    return user


def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> Optional[User]:
    """Soft dependency — returns None if no valid token (used for public endpoints)."""
    if not _ENABLE_AUTH:
        return None
    if not credentials:
        return None
    payload = _service.decode_access_token(credentials.credentials)
    if not payload:
        return None
    return _store.get_by_id(payload["sub"])
