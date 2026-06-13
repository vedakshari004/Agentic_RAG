from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Generator

# ── Structured logging setup ──────────────────────────────────────────────────

def _setup_structlog():
    try:
        import structlog
        structlog.configure(
            processors=[
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.BoundLogger,
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(),
        )
        return structlog.get_logger
    except ImportError:
        # Fallback to stdlib logging
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        class _FallbackLogger:
            def __init__(self, name="rag"):
                self._log = logging.getLogger(name)
            def info(self, msg, **kw): self._log.info(f"{msg} {kw}")
            def warning(self, msg, **kw): self._log.warning(f"{msg} {kw}")
            def error(self, msg, **kw): self._log.error(f"{msg} {kw}")
            def bind(self, **kw): return self
        def _factory(name="rag"): return _FallbackLogger(name)
        return _factory


_get_logger = _setup_structlog()


def get_tracer(name: str = "agentic-rag"):
    return _get_logger(name)


# ── LangSmith optional integration ───────────────────────────────────────────

def _setup_langsmith() -> bool:
    api_key = os.getenv("LANGSMITH_API_KEY")
    if not api_key:
        return False
    try:
        import langsmith
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGSMITH_PROJECT", "agentic-rag"))
        return True
    except ImportError:
        return False


LANGSMITH_ENABLED = _setup_langsmith()


# ── Node timing context manager ───────────────────────────────────────────────

class NodeTimer:
    """
    Usage inside a node function:

        with NodeTimer("RETRIEVER", metrics_store, request_id) as t:
            docs = retriever.search(query)
        # t.elapsed_ms is available after the block
    """

    def __init__(self, node_name: str, metrics_store=None, request_id: str = "") -> None:
        self.node_name = node_name
        self.metrics_store = metrics_store
        self.request_id = request_id
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0
        self._log = get_tracer()

    def __enter__(self) -> "NodeTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed_ms = round((time.perf_counter() - self._start) * 1000, 2)
        status = "error" if exc_type else "ok"
        self._log.info(
            "node_executed",
            node=self.node_name,
            elapsed_ms=self.elapsed_ms,
            status=status,
            request_id=self.request_id,
        )
        if self.metrics_store:
            self.metrics_store.record_node(
                node=self.node_name,
                elapsed_ms=self.elapsed_ms,
                status=status,
                request_id=self.request_id,
            )
