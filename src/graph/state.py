from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

QueryType = Literal["factual", "analytical", "comparison", "how-to"]


class RetrievedDoc(TypedDict, total=False):
    id: str
    content: str
    source: str
    score: float
    metadata: dict[str, Any]


class Evaluation(TypedDict, total=False):
    # Legacy scalar scores (kept for backward compatibility)
    relevance: float
    completeness: float
    freshness: float
    overall: float
    good_enough: bool
    reason: str
    # Phase 5: Hybrid scores
    semantic_similarity: float
    source_authority: float


class TraceEvent(TypedDict, total=False):
    node: str
    message: str
    data: dict[str, Any]


class RAGState(TypedDict, total=False):
    # ── Core ──────────────────────────────────────────────────────────
    question: str
    query: str
    optimized_query: str
    refined_query: str
    query_type: QueryType
    needs_retrieval: bool

    # ── Phase 2: Query Decomposition ──────────────────────────────────
    sub_queries: list[str]          # Decomposed sub-queries (empty = single query)

    # ── Phase 3: Conversation Memory ─────────────────────────────────
    session_id: str                 # Session identifier for memory lookup
    memory_context: str             # Rendered conversation history for prompt injection

    # ── Retrieval ─────────────────────────────────────────────────────
    retrieved_docs: list[RetrievedDoc]
    sources: list[str]
    requested_sources: list[str]
    iteration_count: int
    max_iterations: int

    # ── Evaluation ────────────────────────────────────────────────────
    evaluation: Evaluation

    # ── Generation ────────────────────────────────────────────────────
    answer: str
    confidence: float
    unanswerable_points: list[str]
    fact_check: list[dict[str, Any]]

    # ── Phase 6–7: Auth / User isolation ─────────────────────────────
    user_id: str                    # Authenticated user ID (namespace for vector store)

    # ── Telemetry ─────────────────────────────────────────────────────
    retrieval_trace: list[TraceEvent]
    request_id: str                 # Correlation ID for observability
    error: NotRequired[str]
