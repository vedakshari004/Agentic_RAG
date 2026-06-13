from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from src.auth.models import User, UserStore

# ── Constants ─────────────────────────────────────────────────────────────────
_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change-me-in-production-use-256-bit-random")
_ALGORITHM = "HS256"
_ACCESS_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
_REFRESH_EXPIRE_DAYS = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))


def _jose():
    from jose import jwt, JWTError
    return jwt, JWTError


def _passlib():
    from passlib.context import CryptContext
    return CryptContext(schemes=["bcrypt"], deprecated="auto")


class AuthService:
    def __init__(self, store: UserStore | None = None) -> None:
        self.store = store or UserStore()
        self._pwd = _passlib()

    # ── Password ──────────────────────────────────────────────────────────────

    def hash_password(self, plain: str) -> str:
        return self._pwd.hash(plain)

    def verify_password(self, plain: str, hashed: str) -> bool:
        return self._pwd.verify(plain, hashed)

    # ── User management ───────────────────────────────────────────────────────

    def register(self, username: str, password: str, email: str = "") -> User:
        if self.store.get_by_username(username):
            raise ValueError(f"Username '{username}' already taken.")
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        hashed = self.hash_password(password)
        return self.store.create_user(username, hashed, email)

    def authenticate(self, username: str, password: str) -> Optional[User]:
        user = self.store.get_by_username(username)
        if not user:
            return None
        if not self.verify_password(password, user.hashed_password):
            return None
        return user

    # ── Token creation ────────────────────────────────────────────────────────

    def create_access_token(self, user_id: str, username: str) -> str:
        jwt, _ = _jose()
        expire = datetime.now(timezone.utc) + timedelta(minutes=_ACCESS_EXPIRE_MINUTES)
        payload = {
            "sub": user_id,
            "username": username,
            "type": "access",
            "exp": expire,
        }
        return jwt.encode(payload, _SECRET_KEY, algorithm=_ALGORITHM)

    def create_refresh_token(self, user_id: str) -> tuple[str, str]:
        """Returns (token, expires_at_iso)."""
        import secrets
        jwt, _ = _jose()
        expire = datetime.now(timezone.utc) + timedelta(days=_REFRESH_EXPIRE_DAYS)
        token = secrets.token_urlsafe(48)
        self.store.save_refresh_token(token, user_id, expire.isoformat())
        return token, expire.isoformat()

    def decode_access_token(self, token: str) -> dict[str, Any] | None:
        jwt, JWTError = _jose()
        try:
            payload = jwt.decode(token, _SECRET_KEY, algorithms=[_ALGORITHM])
            if payload.get("type") != "access":
                return None
            return payload
        except JWTError:
            return None

    def refresh_access_token(self, refresh_token: str) -> Optional[str]:
        """Validate refresh token and issue a new access token."""
        record = self.store.get_refresh_token(refresh_token)
        if not record:
            return None
        expires_at = datetime.fromisoformat(record["expires_at"])
        if expires_at < datetime.now(timezone.utc):
            self.store.revoke_refresh_token(refresh_token)
            return None
        user = self.store.get_by_id(record["user_id"])
        if not user:
            return None
        return self.create_access_token(user.id, user.username)

    def logout(self, refresh_token: str) -> None:
        self.store.revoke_refresh_token(refresh_token)

    def logout_all(self, user_id: str) -> None:
        self.store.revoke_all_user_tokens(user_id)
