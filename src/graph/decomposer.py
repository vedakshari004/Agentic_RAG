from __future__ import annotations

import json
from typing import Any

from src.graph.state import RAGState
from src.llm import LLMAdapter

# Query types that benefit from decomposition into sub-queries.
_DECOMPOSE_TYPES = {"comparison", "analytical"}

# Minimum word count to attempt decomposition.
_MIN_WORDS = 6

# Max sub-queries to generate (configurable via SubQueryDecomposer).
_DEFAULT_MAX_SUB = 5


def _heuristic_decompose(question: str, query_type: str) -> list[str]:
    """
    Fallback decomposition when LLM is unavailable.
    Generates sub-queries by splitting on comparison markers and appending topic suffixes.
    """
    lower = question.lower()
    sub_queries: list[str] = []

    if query_type == "comparison":
        # Try to extract two subjects from "X vs Y" or "compare X and Y"
        for sep in [" vs ", " versus ", " compared to ", " and "]:
            if sep in lower:
                parts = lower.split(sep, 1)
                a = parts[0].strip().split()[-2:]  # last 2 words as subject
                b = parts[1].strip().split()[:2]   # first 2 words as subject
                subject_a = " ".join(a)
                subject_b = " ".join(b)
                sub_queries.append(f"{subject_a} performance features")
                sub_queries.append(f"{subject_b} performance features")
                sub_queries.append(f"{subject_a} cost pricing")
                sub_queries.append(f"{subject_b} cost pricing")
                sub_queries.append(f"{subject_a} vs {subject_b} scalability")
                break

    if not sub_queries:
        # Generic: append aspect suffixes
        aspects = ["overview", "performance", "cost", "scalability", "use cases"]
        base = question.strip().rstrip("?")
        sub_queries = [f"{base} {aspect}" for aspect in aspects[:_DEFAULT_MAX_SUB]]

    return sub_queries[:_DEFAULT_MAX_SUB]


class SubQueryDecomposer:
    """
    LangGraph node: decomposes a complex question into focused sub-queries.

    Complex questions (comparison / analytical, >= _MIN_WORDS words) are split
    into N sub-queries that can be retrieved in parallel.  Simple questions pass
    through unchanged with sub_queries=[optimized_query].
    """

    def __init__(self, llm: LLMAdapter, max_sub_queries: int = _DEFAULT_MAX_SUB) -> None:
        self.llm = llm
        self.max_sub_queries = max(2, min(max_sub_queries, 8))

    def _should_decompose(self, query_type: str, question: str) -> bool:
        if query_type not in _DECOMPOSE_TYPES:
            return False
        return len(question.split()) >= _MIN_WORDS

    def __call__(self, state: RAGState) -> dict[str, Any]:
        question = state.get("question", "")
        query_type = state.get("query_type", "factual")
        optimized_query = state.get("optimized_query") or question
        trace = list(state.get("retrieval_trace", []))

        if not self._should_decompose(query_type, question):
            trace.append({
                "node": "DECOMPOSER",
                "message": "Decomposition skipped — simple query.",
                "data": {"sub_queries": [optimized_query]},
            })
            return {"sub_queries": [optimized_query], "retrieval_trace": trace}

        sub_queries: list[str] = []

        llm_result = self.llm.json_response(
            system_prompt=(
                "You are a query decomposition expert. Break the user question into "
                f"{self.max_sub_queries} focused, independent sub-queries for retrieval. "
                "Each sub-query should target a specific aspect of the original question. "
                "Return JSON with key: sub_queries (array of strings). "
                "Each sub-query must be a complete, self-contained search string."
            ),
            user_prompt=json.dumps(
                {
                    "question": question,
                    "query_type": query_type,
                    "optimized_query": optimized_query,
                    "max_sub_queries": self.max_sub_queries,
                },
                ensure_ascii=True,
            ),
        )

        if llm_result and isinstance(llm_result.get("sub_queries"), list):
            raw = llm_result["sub_queries"]
            sub_queries = [
                str(q).strip() for q in raw
                if isinstance(q, str) and q.strip()
            ][: self.max_sub_queries]

        if not sub_queries:
            sub_queries = _heuristic_decompose(question, query_type)

        # Always include the original optimized query as safety net
        if optimized_query not in sub_queries:
            sub_queries.insert(0, optimized_query)

        sub_queries = sub_queries[: self.max_sub_queries]

        trace.append({
            "node": "DECOMPOSER",
            "message": f"Decomposed into {len(sub_queries)} sub-queries.",
            "data": {"sub_queries": sub_queries, "query_type": query_type},
        })

        return {"sub_queries": sub_queries, "retrieval_trace": trace}
