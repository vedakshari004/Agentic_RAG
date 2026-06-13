from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any


class MemoryBackend(ABC):
    @abstractmethod
    def append(self, session_id: str, turn: dict[str, Any]) -> None: ...

    @abstractmethod
    def get(self, session_id: str, last_n: int = 5) -> list[dict[str, Any]]: ...

    @abstractmethod
    def clear(self, session_id: str) -> None: ...


class InMemoryBackend(MemoryBackend):
    """Thread-safe in-process memory store. Suitable for single-process deployments."""

    def __init__(self, max_turns_per_session: int = 50) -> None:
        self._store: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._max = max_turns_per_session

    def append(self, session_id: str, turn: dict[str, Any]) -> None:
        turns = self._store[session_id]
        turns.append({**turn, "_ts": time.time()})
        if len(turns) > self._max:
            self._store[session_id] = turns[-self._max :]

    def get(self, session_id: str, last_n: int = 5) -> list[dict[str, Any]]:
        return list(self._store[session_id][-last_n:])

    def clear(self, session_id: str) -> None:
        self._store.pop(session_id, None)


class RedisBackend(MemoryBackend):
    """Redis-backed memory store. Falls back to InMemoryBackend if Redis unavailable."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        ttl_seconds: int = 3600,
        max_turns_per_session: int = 50,
        password: str | None = None,
    ) -> None:
        self._ttl = ttl_seconds
        self._max = max_turns_per_session
        self._redis = None
        self._fallback = InMemoryBackend(max_turns_per_session)

        try:
            import redis

            self._redis = redis.Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=True,
                socket_connect_timeout=2,
            )
            self._redis.ping()
        except Exception:
            self._redis = None

    @property
    def available(self) -> bool:
        return self._redis is not None

    def _key(self, session_id: str) -> str:
        return f"rag:memory:{session_id}"

    def append(self, session_id: str, turn: dict[str, Any]) -> None:
        if not self._redis:
            self._fallback.append(session_id, turn)
            return
        try:
            key = self._key(session_id)
            payload = json.dumps({**turn, "_ts": time.time()}, ensure_ascii=True)
            self._redis.rpush(key, payload)
            self._redis.ltrim(key, -self._max, -1)
            self._redis.expire(key, self._ttl)
        except Exception:
            self._fallback.append(session_id, turn)

    def get(self, session_id: str, last_n: int = 5) -> list[dict[str, Any]]:
        if not self._redis:
            return self._fallback.get(session_id, last_n)
        try:
            key = self._key(session_id)
            raw = self._redis.lrange(key, -last_n, -1)
            return [json.loads(r) for r in raw]
        except Exception:
            return self._fallback.get(session_id, last_n)

    def clear(self, session_id: str) -> None:
        if not self._redis:
            self._fallback.clear(session_id)
            return
        try:
            self._redis.delete(self._key(session_id))
        except Exception:
            self._fallback.clear(session_id)
