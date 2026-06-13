from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict, deque
from typing import Any

# ── Allowed MIME types for uploads ────────────────────────────────────────────
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "application/octet-stream",  # browsers sometimes send this for .md
}

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}

# ── Prompt injection patterns ─────────────────────────────────────────────────
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions?",
    r"forget\s+(all\s+)?instructions?",
    r"you\s+are\s+now\s+(?:a\s+)?(?:DAN|jailbreak|unrestricted)",
    r"act\s+as\s+(?:if\s+you\s+(?:are|were)\s+)?(?:an?\s+)?(?:evil|malicious|unethical)",
    r"bypass\s+(?:your\s+)?(?:safety|ethical|content)\s+(?:filters?|guidelines?|restrictions?)",
    r"<\s*(?:system|human|assistant)\s*>",          # fake role injection
    r"\[\[.*?\]\]",                                   # bracket injection
    r"###\s*(?:System|Instruction|Prompt)",           # markdown injection
    r"prompt\s*(?:injection|hack|leak)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# ── SQL injection patterns ─────────────────────────────────────────────────────
_SQL_PATTERNS = [
    r"(?:--|#|/\*)",                                  # SQL comments
    r"\b(?:DROP|ALTER|TRUNCATE|DELETE|INSERT|UPDATE|CREATE|EXEC|EXECUTE)\b",
    r"\bUNION\s+(?:ALL\s+)?SELECT\b",
    r"'\s*(?:OR|AND)\s+'?\d",
    r";\s*(?:SELECT|DROP|DELETE)",
]
_SQL_RE = re.compile("|".join(_SQL_PATTERNS), re.IGNORECASE)


def validate_mime(filename: str, content_type: str | None) -> bool:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return False
    if content_type and content_type.split(";")[0].strip() not in ALLOWED_MIME_TYPES:
        return False
    return True


def validate_file_size(content: bytes, max_bytes: int) -> bool:
    return len(content) <= max_bytes


def detect_prompt_injection(text: str) -> tuple[bool, str]:
    """Returns (is_malicious, reason)."""
    if _INJECTION_RE.search(text):
        return True, "Potential prompt injection detected."
    if len(text) > 4000 and text.count("\n") > 80:
        return True, "Unusually structured input detected."
    return False, ""


def detect_sql_injection(text: str) -> tuple[bool, str]:
    """Returns (is_malicious, reason)."""
    if _SQL_RE.search(text):
        return True, "Potential SQL injection pattern detected."
    return False, ""


def sanitize_input(text: str, max_length: int = 2000) -> str:
    """Clean and truncate user input."""
    text = text.strip()
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)  # remove control chars
    text = text[:max_length]
    return text


# ── In-memory rate limiter ────────────────────────────────────────────────────

class RateLimiter:
    """
    Sliding-window rate limiter. Thread-safe for single-process deployments.
    For multi-process use Redis instead.
    """

    def __init__(self, requests_per_minute: int = 30) -> None:
        self._rpm = requests_per_minute
        self._window = 60.0
        self._calls: dict[str, deque] = defaultdict(deque)

    def _client_key(self, client_ip: str, user_id: str = "") -> str:
        raw = f"{client_ip}:{user_id}" if user_id else client_ip
        return hashlib.md5(raw.encode()).hexdigest()

    def is_allowed(self, client_ip: str, user_id: str = "") -> tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        key = self._client_key(client_ip, user_id)
        now = time.time()
        window_start = now - self._window

        q = self._calls[key]
        while q and q[0] < window_start:
            q.popleft()

        if len(q) >= self._rpm:
            retry_after = int(self._window - (now - q[0])) + 1
            return False, retry_after

        q.append(now)
        return True, 0


_rate_limiter = RateLimiter()


def get_rate_limiter() -> RateLimiter:
    return _rate_limiter
