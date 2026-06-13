"""Tests for Phase 2 (Decomposition), Phase 3 (Memory), Phase 4 (Parallel), Phase 5 (Hybrid)."""
from __future__ import annotations

import time
from typing import Any

import pytest

from src.evaluators.hybrid import HybridEvaluator, _source_authority, _doc_freshness
from src.graph.decomposer import SubQueryDecomposer, _heuristic_decompose
from src.graph.nodes import AgenticRAGNodes
from src.graph.state import RAGState
from src.graph.workflow import AgenticRAGEngine
from src.memory.backends import InMemoryBackend, RedisBackend
from src.memory.manager import MemoryManager


# ─────────────────────────────────────────────────────────────────────────────
# Shared fakes
# ─────────────────────────────────────────────────────────────────────────────

class FakeLLM:
    def __init__(self, json_payload=None, text_payload=None):
        self._json = json_payload
        self._text = text_payload
        self.api_key = None

    def json_response(self, system_prompt, user_prompt):
        return self._json

    def text_response(self, system_prompt, user_prompt):
        return self._text


class DummyRetriever:
    def __init__(self, docs=None, delay=0.0):
        self.docs = docs or []
        self.delay = delay
        self.call_count = 0

    def search(self, query: str, k: int = 5):
        self.call_count += 1
        if self.delay:
            time.sleep(self.delay)
        return self.docs[:k]


class DummyVectorRetriever(DummyRetriever):
    def add_documents(self, docs):
        return len(docs)


SAMPLE_DOCS = [
    {
        "id": "d1",
        "content": "PostgreSQL offers advanced ACID compliance and JSONB support for 2026.",
        "source": "https://postgresql.org/docs",
        "score": 0.85,
        "metadata": {"published_date": "2026-01"},
    },
    {
        "id": "d2",
        "content": "MySQL is widely used for web applications and offers high performance.",
        "source": "https://mysql.com/docs",
        "score": 0.80,
        "metadata": {"published_date": "2025-11"},
    },
]


def make_engine(vector_docs=None, web_docs=None, sql_docs=None, llm=None):
    from src.llm import LLMAdapter
    nodes = AgenticRAGNodes(
        llm=llm or LLMAdapter(api_key=""),
        vector_retriever=DummyVectorRetriever(vector_docs or SAMPLE_DOCS),
        web_retriever=DummyRetriever(web_docs or SAMPLE_DOCS),
        sql_retriever=DummyRetriever(sql_docs or []),
        retrieval_threshold=0.5,
    )
    return AgenticRAGEngine(nodes=nodes)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: Query Decomposition
# ─────────────────────────────────────────────────────────────────────────────

class TestQueryDecomposition:
    def test_heuristic_decompose_comparison(self):
        subs = _heuristic_decompose("PostgreSQL vs MySQL performance", "comparison")
        assert len(subs) >= 2
        assert any("postgresql" in s.lower() or "mysql" in s.lower() for s in subs)

    def test_heuristic_decompose_fallback_generic(self):
        subs = _heuristic_decompose("Analyze cloud costs", "analytical")
        assert len(subs) >= 3

    def test_decomposer_skips_simple_queries(self):
        llm = FakeLLM()
        decomposer = SubQueryDecomposer(llm=llm)
        state: RAGState = {
            "question": "What is Python?",
            "query_type": "factual",
            "optimized_query": "What is Python?",
            "retrieval_trace": [],
        }
        result = decomposer(state)
        # Simple factual query → not decomposed
        assert result["sub_queries"] == ["What is Python?"]

    def test_decomposer_decomposes_complex_comparison(self):
        sub_list = [
            "PostgreSQL performance 2026",
            "MySQL performance 2026",
            "PostgreSQL scalability",
            "MySQL scalability",
            "PostgreSQL vs MySQL cost",
        ]
        llm = FakeLLM(json_payload={"sub_queries": sub_list})
        decomposer = SubQueryDecomposer(llm=llm, max_sub_queries=5)
        state: RAGState = {
            "question": "Compare PostgreSQL vs MySQL performance, scalability, and cost in 2026",
            "query_type": "comparison",
            "optimized_query": "Compare PostgreSQL vs MySQL performance scalability cost 2026",
            "retrieval_trace": [],
        }
        result = decomposer(state)
        assert len(result["sub_queries"]) >= 3
        assert any("PostgreSQL" in q or "postgresql" in q.lower() for q in result["sub_queries"])

    def test_decomposer_llm_failure_falls_back_to_heuristic(self):
        llm = FakeLLM(json_payload=None)  # LLM unavailable
        decomposer = SubQueryDecomposer(llm=llm)
        state: RAGState = {
            "question": "Compare PostgreSQL vs MySQL features and cost",
            "query_type": "comparison",
            "optimized_query": "PostgreSQL vs MySQL features cost",
            "retrieval_trace": [],
        }
        result = decomposer(state)
        assert len(result["sub_queries"]) >= 2

    def test_decomposer_respects_max_sub_queries(self):
        llm = FakeLLM(json_payload={"sub_queries": [f"sub query {i}" for i in range(20)]})
        decomposer = SubQueryDecomposer(llm=llm, max_sub_queries=4)
        state: RAGState = {
            "question": "Compare A vs B with multiple aspects and considerations",
            "query_type": "comparison",
            "optimized_query": "Compare A vs B aspects",
            "retrieval_trace": [],
        }
        result = decomposer(state)
        assert len(result["sub_queries"]) <= 4

    def test_engine_routes_comparison_through_decomposer(self):
        engine = make_engine(vector_docs=SAMPLE_DOCS)
        state = engine.run(
            "Compare PostgreSQL vs MySQL performance, scalability, and cost in 2026",
            max_iterations=1,
        )
        decomposer_events = [e for e in state["retrieval_trace"] if e["node"] == "DECOMPOSER"]
        assert len(decomposer_events) >= 1

    def test_engine_simple_factual_skips_decomposer(self):
        engine = make_engine(vector_docs=SAMPLE_DOCS)
        state = engine.run("What is PostgreSQL?", max_iterations=1)
        decomposer_events = [e for e in state["retrieval_trace"] if e["node"] == "DECOMPOSER"]
        assert len(decomposer_events) == 0


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3: Conversation Memory
# ─────────────────────────────────────────────────────────────────────────────

class TestConversationMemory:
    def test_inmemory_backend_stores_and_retrieves(self):
        backend = InMemoryBackend()
        backend.append("sess1", {"question": "What is LangGraph?", "answer": "A graph framework."})
        turns = backend.get("sess1", last_n=5)
        assert len(turns) == 1
        assert turns[0]["question"] == "What is LangGraph?"

    def test_inmemory_backend_respects_max_turns(self):
        backend = InMemoryBackend(max_turns_per_session=3)
        for i in range(10):
            backend.append("sess", {"question": f"Q{i}", "answer": f"A{i}"})
        turns = backend.get("sess", last_n=10)
        assert len(turns) == 3
        # Most recent turns retained
        assert turns[-1]["question"] == "Q9"

    def test_inmemory_backend_clear(self):
        backend = InMemoryBackend()
        backend.append("sess", {"question": "Q", "answer": "A"})
        backend.clear("sess")
        assert backend.get("sess") == []

    def test_memory_manager_get_context_empty(self):
        mm = MemoryManager()
        assert mm.get_context("new-session") == ""

    def test_memory_manager_get_context_after_turns(self):
        mm = MemoryManager()
        mm.save_turn("s1", "What is LangGraph?", "LangGraph is a graph orchestration library.")
        ctx = mm.get_context("s1")
        assert "LangGraph" in ctx
        assert "Previous conversation context:" in ctx

    def test_memory_manager_different_sessions_isolated(self):
        mm = MemoryManager()
        mm.save_turn("sess-a", "Q for A", "Answer for A")
        mm.save_turn("sess-b", "Q for B", "Answer for B")
        assert "Answer for A" not in mm.get_context("sess-b")
        assert "Answer for B" not in mm.get_context("sess-a")

    def test_redis_backend_falls_back_to_memory_when_unavailable(self):
        # Redis on a closed port — should fall back gracefully
        backend = RedisBackend(host="localhost", port=19999)
        assert backend.available is False
        backend.append("sess", {"q": "hello", "a": "world"})
        turns = backend.get("sess", last_n=5)
        assert len(turns) == 1

    def test_engine_memory_persists_across_calls(self):
        engine = make_engine(vector_docs=SAMPLE_DOCS)
        engine.run("What is LangGraph?", session_id="test-session", user_id="anonymous")
        # Memory key is now "{user_id}:{session_id}"
        turns = engine.memory.get_turns("anonymous:test-session")
        assert len(turns) == 1
        assert turns[0]["question"] == "What is LangGraph?"

    def test_engine_memory_context_injected_on_second_call(self):
        engine = make_engine(vector_docs=SAMPLE_DOCS)
        engine.run("What is LangGraph?", session_id="ctx-session", user_id="anonymous")
        context = engine.memory.get_context("anonymous:ctx-session")
        assert "LangGraph" in context

    def test_engine_memory_clear(self):
        engine = make_engine(vector_docs=SAMPLE_DOCS)
        engine.run("First question", session_id="clear-session", user_id="anonymous")
        engine.memory.clear("anonymous:clear-session")
        assert engine.memory.get_turns("anonymous:clear-session") == []


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4: Parallel Retrieval
# ─────────────────────────────────────────────────────────────────────────────

class TestParallelRetrieval:
    def test_parallel_retrieve_merges_all_sources(self):
        from src.llm import LLMAdapter
        vector_docs = [{"id": "v1", "content": "Vector content A", "source": "vector_store", "score": 0.9, "metadata": {}}]
        web_docs = [{"id": "w1", "content": "Web content B", "source": "https://example.com", "score": 0.8, "metadata": {}}]
        sql_docs = [{"id": "s1", "content": "SQL content C", "source": "sqlite:t", "score": 0.7, "metadata": {}}]

        nodes = AgenticRAGNodes(
            llm=LLMAdapter(api_key=""),
            vector_retriever=DummyVectorRetriever(vector_docs),
            web_retriever=DummyRetriever(web_docs),
            sql_retriever=DummyRetriever(sql_docs),
        )
        docs = nodes._parallel_retrieve("test query", ["vector", "web", "sql"], k_per_source=4)
        sources_found = {d["source"] for d in docs}
        assert "vector_store" in sources_found
        assert "https://example.com" in sources_found
        assert "sqlite:t" in sources_found

    def test_parallel_retrieve_isolates_source_failure(self):
        from src.llm import LLMAdapter

        class FailingRetriever:
            def search(self, query, k=5):
                raise RuntimeError("Simulated failure")

        vector_docs = [{"id": "v1", "content": "Good content", "source": "vector_store", "score": 0.9, "metadata": {}}]

        nodes = AgenticRAGNodes(
            llm=LLMAdapter(api_key=""),
            vector_retriever=DummyVectorRetriever(vector_docs),
            web_retriever=FailingRetriever(),
            sql_retriever=DummyRetriever([]),
        )
        # Web fails — vector should still come through
        docs = nodes._parallel_retrieve("test query", ["vector", "web"])
        assert any(d["source"] == "vector_store" for d in docs)

    def test_parallel_retrieve_is_faster_than_sequential(self):
        """Parallel should finish in ~max(source_delays) not sum(source_delays)."""
        from src.llm import LLMAdapter

        delay = 0.15
        nodes = AgenticRAGNodes(
            llm=LLMAdapter(api_key=""),
            vector_retriever=DummyVectorRetriever([{"id": "v", "content": "v", "source": "vs", "score": 0.5, "metadata": {}}], delay=delay),
            web_retriever=DummyRetriever([{"id": "w", "content": "w", "source": "ws", "score": 0.5, "metadata": {}}], delay=delay),
            sql_retriever=DummyRetriever([], delay=delay),
        )
        start = time.perf_counter()
        nodes._parallel_retrieve("query", ["vector", "web", "sql"])
        elapsed = time.perf_counter() - start
        # Should be ~delay (parallel) not 3*delay (sequential)
        assert elapsed < delay * 2.5, f"Took {elapsed:.3f}s — parallel not working"


# ─────────────────────────────────────────────────────────────────────────────
# Phase 5: Hybrid Evaluation Engine
# ─────────────────────────────────────────────────────────────────────────────

class TestHybridEvaluator:
    def test_evaluate_returns_all_score_keys(self):
        evaluator = HybridEvaluator(openai_api_key=None)
        scores = evaluator.evaluate("What is PostgreSQL?", SAMPLE_DOCS, "factual")
        assert set(scores.keys()) == {"semantic_similarity", "completeness", "freshness", "source_authority", "overall"}

    def test_evaluate_scores_in_range(self):
        evaluator = HybridEvaluator(openai_api_key=None)
        scores = evaluator.evaluate("PostgreSQL performance features", SAMPLE_DOCS, "factual")
        for key, val in scores.items():
            assert 0.0 <= val <= 1.0, f"{key}={val} out of range"

    def test_evaluate_empty_docs_returns_zeros(self):
        evaluator = HybridEvaluator(openai_api_key=None)
        scores = evaluator.evaluate("What is PostgreSQL?", [], "factual")
        assert scores["overall"] == 0.0
        assert scores["semantic_similarity"] == 0.0

    def test_source_authority_known_domains(self):
        assert _source_authority("https://arxiv.org/paper") >= 0.90
        assert _source_authority("https://reddit.com/r/db") < 0.60
        assert _source_authority("sqlite:kpi") == 0.70

    def test_source_authority_unknown_http(self):
        score = _source_authority("https://unknownsite.xyz/article")
        assert 0.50 <= score <= 0.80

    def test_doc_freshness_with_year(self):
        doc_2026 = {"content": "New features in 2026", "source": "https://x.com", "metadata": {"published_date": "2026-01"}}
        doc_2020 = {"content": "Old features in 2020", "source": "https://x.com", "metadata": {}}
        assert _doc_freshness(doc_2026) > _doc_freshness(doc_2020)

    def test_doc_freshness_current_year_is_max(self):
        doc = {"content": "Released in 2026", "source": "https://example.com", "metadata": {"published_date": "2026-03"}}
        assert _doc_freshness(doc) == 1.0

    def test_evaluation_node_uses_hybrid_scores(self):
        from src.llm import LLMAdapter
        nodes = AgenticRAGNodes(
            llm=LLMAdapter(api_key=""),
            vector_retriever=DummyVectorRetriever(SAMPLE_DOCS),
            web_retriever=DummyRetriever(SAMPLE_DOCS),
            sql_retriever=DummyRetriever([]),
        )
        state: RAGState = {
            "question": "What is PostgreSQL?",
            "optimized_query": "PostgreSQL features 2026",
            "query_type": "factual",
            "retrieved_docs": SAMPLE_DOCS,
            "iteration_count": 1,
            "max_iterations": 3,
            "retrieval_trace": [],
        }
        result = nodes.evaluator(state)
        evaluation = result["evaluation"]
        assert "semantic_similarity" in evaluation
        assert "source_authority" in evaluation
        assert "overall" in evaluation
        # Legacy fields still present for backward compat
        assert "relevance" in evaluation

    def test_hybrid_weights_sum_to_one(self):
        weights = HybridEvaluator.WEIGHTS
        assert abs(sum(weights.values()) - 1.0) < 1e-9
