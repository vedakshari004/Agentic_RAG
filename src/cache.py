from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any


def _cache_key(prefix: str, *parts: str) -> str:
    raw = ":".join([prefix] + list(parts))
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


# ── In-memory TTL cache (fallback when Redis unavailable) ────────────────────

class _TTLCache:
    def __init__(self, ttl: int = 3600, maxsize: int = 512) -> None:
        self._ttl = ttl
        self._maxsize = maxsize
        self._store: dict[str, tuple[Any, float]] = {}

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        value, expires_at = item
        if time.time() > expires_at:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        if len(self._store) >= self._maxsize:
            # Evict oldest
            oldest = min(self._store.items(), key=lambda x: x[1][1])
            del self._store[oldest[0]]
        self._store[key] = (value, time.time() + (ttl or self._ttl))

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    @property
    def size(self) -> int:
        return len(self._store)


class CacheBackend:
    """
    Unified cache backend.
    Uses Redis when available, falls back to in-memory TTL cache.
    """

    def __init__(self, ttl: int | None = None) -> None:
        self._ttl = ttl or int(os.getenv("CACHE_TTL_SECONDS", "3600"))
        self._redis = None
        self._local = _TTLCache(ttl=self._ttl)

        if os.getenv("ENABLE_CACHE", "true").lower() == "false":
            return

        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        try:
            import redis
            client = redis.from_url(redis_url, socket_connect_timeout=1, decode_responses=True)
            client.ping()
            self._redis = client
        except Exception:
            self._redis = None

    @property
    def backend_name(self) -> str:
        return "redis" if self._redis else "memory"

    def get(self, key: str) -> Any | None:
        if self._redis:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        return self._local.get(key)

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ttl = ttl or self._ttl
        if self._redis:
            try:
                self._redis.setex(key, ttl, json.dumps(value, ensure_ascii=True))
                return
            except Exception:
                pass
        self._local.set(key, value, ttl=ttl)

    def delete(self, key: str) -> None:
        if self._redis:
            try:
                self._redis.delete(key)
            except Exception:
                pass
        self._local.delete(key)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "memory_size": self._local.size,
        }


# ── Query result cache ────────────────────────────────────────────────────────

class QueryCache:
    """Cache for full RAG pipeline results keyed by (question, sources, user_id)."""

    def __init__(self, backend: CacheBackend | None = None) -> None:
        self._cache = backend or CacheBackend()

    def _key(self, question: str, sources: list[str], user_id: str) -> str:
        return _cache_key("query", question.lower().strip(), ",".join(sorted(sources)), user_id)

    def get(self, question: str, sources: list[str], user_id: str = "anonymous") -> dict | None:
        return self._cache.get(self._key(question, sources, user_id))

    def set(self, question: str, sources: list[str], result: dict, user_id: str = "anonymous", ttl: int = 1800) -> None:
        self._cache.set(self._key(question, sources, user_id), result, ttl=ttl)

    def stats(self) -> dict:
        return self._cache.stats()


# ── Singleton ─────────────────────────────────────────────────────────────────
_query_cache = QueryCache()


def get_query_cache() -> QueryCache:
    return _query_cache
