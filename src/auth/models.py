from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class User:
    id: str
    username: str
    hashed_password: str
    email: str = ""
    is_active: bool = True
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class UserStore:
    """SQLite-backed user store. Uses a dedicated users.db separate from RAG data."""

    def __init__(self, db_path: str = "data/users.db") -> None:
        import os
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id          TEXT PRIMARY KEY,
                username    TEXT UNIQUE NOT NULL,
                email       TEXT UNIQUE,
                hashed_password TEXT NOT NULL,
                is_active   INTEGER DEFAULT 1,
                created_at  TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS refresh_tokens (
                token       TEXT PRIMARY KEY,
                user_id     TEXT NOT NULL,
                expires_at  TEXT NOT NULL,
                revoked     INTEGER DEFAULT 0
            )
        """)
        self.conn.commit()

    def create_user(self, username: str, hashed_password: str, email: str = "") -> User:
        user_id = str(uuid.uuid4())
        # Store NULL (not empty string) so the UNIQUE constraint allows multiple users with no email
        email_val = email if email else None
        self.conn.execute(
            "INSERT INTO users (id, username, email, hashed_password) VALUES (?, ?, ?, ?)",
            (user_id, username, email_val, hashed_password),
        )
        self.conn.commit()
        return User(id=user_id, username=username, hashed_password=hashed_password, email=email)

    def get_by_username(self, username: str) -> Optional[User]:
        row = self.conn.execute(
            "SELECT * FROM users WHERE username = ? AND is_active = 1", (username,)
        ).fetchone()
        return self._row_to_user(row) if row else None

    def get_by_id(self, user_id: str) -> Optional[User]:
        row = self.conn.execute(
            "SELECT * FROM users WHERE id = ? AND is_active = 1", (user_id,)
        ).fetchone()
        return self._row_to_user(row) if row else None

    def _row_to_user(self, row: sqlite3.Row) -> User:
        return User(
            id=row["id"],
            username=row["username"],
            hashed_password=row["hashed_password"],
            email=row["email"] or "",
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )

    def save_refresh_token(self, token: str, user_id: str, expires_at: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO refresh_tokens (token, user_id, expires_at) VALUES (?, ?, ?)",
            (token, user_id, expires_at),
        )
        self.conn.commit()

    def get_refresh_token(self, token: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM refresh_tokens WHERE token = ? AND revoked = 0", (token,)
        ).fetchone()
        return dict(row) if row else None

    def revoke_refresh_token(self, token: str) -> None:
        self.conn.execute("UPDATE refresh_tokens SET revoked = 1 WHERE token = ?", (token,))
        self.conn.commit()

    def revoke_all_user_tokens(self, user_id: str) -> None:
        self.conn.execute("UPDATE refresh_tokens SET revoked = 1 WHERE user_id = ?", (user_id,))
        self.conn.commit()
