from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque

_MAX_HISTORY = 500  # keep last N requests in memory


@dataclass
class RequestMetrics:
    request_id: str
    question: str = ""
    user_id: str = "anonymous"
    session_id: str = "default"
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    total_ms: float = 0.0
    iteration_count: int = 0
    sources: list[str] = field(default_factory=list)
    confidence: float = 0.0
    overall_score: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    node_timings: dict[str, float] = field(default_factory=dict)  # node → ms
    error: str = ""
    status: str = "pending"  # pending | ok | error


class MetricsStore:
    """In-memory ring buffer of recent request metrics. Thread-safe for reads."""

    def __init__(self) -> None:
        self._history: Deque[RequestMetrics] = deque(maxlen=_MAX_HISTORY)
        self._totals: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)

    def new_request(self, question: str, user_id: str = "anonymous", session_id: str = "default") -> RequestMetrics:
        req = RequestMetrics(
            request_id=str(uuid.uuid4()),
            question=question[:200],
            user_id=user_id,
            session_id=session_id,
        )
        self._history.append(req)
        return req

    def record_node(self, node: str, elapsed_ms: float, status: str = "ok", request_id: str = "") -> None:
        self._totals[f"node.{node}.ms"] += elapsed_ms
        self._counts[f"node.{node}.calls"] += 1
        # Attach to open request if matched
        for req in reversed(self._history):
            if req.request_id == request_id:
                req.node_timings[node] = elapsed_ms
                break

    def finish_request(self, req: RequestMetrics, state: dict[str, Any]) -> None:
        req.finished_at = time.time()
        req.total_ms = round((req.finished_at - req.started_at) * 1000, 2)
        req.iteration_count = int(state.get("iteration_count", 0))
        req.sources = state.get("sources", [])
        req.confidence = float(state.get("confidence", 0.0) or 0.0)
        req.overall_score = float((state.get("evaluation") or {}).get("overall", 0.0))
        req.status = "ok"
        self._totals["total_requests"] += 1
        self._totals["total_ms"] += req.total_ms
        self._counts["total_requests"] += 1

    def record_error(self, req: RequestMetrics, error: str) -> None:
        req.status = "error"
        req.error = error[:300]
        self._counts["errors"] += 1

    def summary(self) -> dict[str, Any]:
        total = self._counts.get("total_requests", 0)
        avg_ms = (self._totals.get("total_ms", 0) / total) if total else 0.0
        recent = list(self._history)[-20:]
        return {
            "total_requests": total,
            "errors": self._counts.get("errors", 0),
            "avg_latency_ms": round(avg_ms, 1),
            "node_avg_ms": {
                k.replace("node.", "").replace(".ms", ""): round(v / max(self._counts.get(k.replace(".ms", ".calls"), 1), 1), 1)
                for k, v in self._totals.items()
                if k.startswith("node.")
            },
            "recent_requests": [
                {
                    "request_id": r.request_id,
                    "question": r.question[:80],
                    "user_id": r.user_id,
                    "status": r.status,
                    "total_ms": r.total_ms,
                    "confidence": r.confidence,
                    "iterations": r.iteration_count,
                    "sources": r.sources,
                }
                for r in reversed(recent)
            ],
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
_store = MetricsStore()


def get_metrics_store() -> MetricsStore:
    return _store
