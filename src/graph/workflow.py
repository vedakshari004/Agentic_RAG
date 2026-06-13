from __future__ import annotations

import os
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.graph.decomposer import SubQueryDecomposer
from src.graph.nodes import AgenticRAGNodes
from src.graph.state import RAGState
from src.llm import LLMAdapter
from src.memory.manager import MemoryManager
from src.retrievers.sql import SQLiteRetriever
from src.retrievers.vector import VectorRetriever
from src.retrievers.web import TavilyWebRetriever


# ──────────────────────────────────────────────────────────────────────────────
# Routing functions
# ──────────────────────────────────────────────────────────────────────────────

def _route_after_query_analyzer(state: RAGState) -> str:
    if not state.get("needs_retrieval", True):
        return "GENERATOR"
    # Complex queries go through decomposer first
    query_type = state.get("query_type", "factual")
    question = state.get("question", "")
    if query_type in {"comparison", "analytical"} and len(question.split()) >= 6:
        return "DECOMPOSER"
    return "RETRIEVER"


def _route_after_evaluator(state: RAGState) -> str:
    evaluation = state.get("evaluation", {})
    if evaluation.get("good_enough", False):
        return "GENERATOR"

    iteration_count = int(state.get("iteration_count", 0))
    max_iterations = int(state.get("max_iterations", 3))
    if iteration_count >= max_iterations:
        return "GENERATOR"

    return "RETRIEVER"


# ──────────────────────────────────────────────────────────────────────────────
# Graph builder
# ──────────────────────────────────────────────────────────────────────────────

def build_workflow(nodes: AgenticRAGNodes, decomposer: SubQueryDecomposer):
    builder = StateGraph(RAGState)

    builder.add_node("QUERY_ANALYZER", nodes.query_analyzer)
    builder.add_node("DECOMPOSER", decomposer)
    builder.add_node("RETRIEVER", nodes.retriever)
    builder.add_node("EVALUATOR", nodes.evaluator)
    builder.add_node("GENERATOR", nodes.generator)
    builder.add_node("FACT_CHECKER", nodes.fact_checker)

    builder.add_edge(START, "QUERY_ANALYZER")

    builder.add_conditional_edges(
        "QUERY_ANALYZER",
        _route_after_query_analyzer,
        {
            "DECOMPOSER": "DECOMPOSER",
            "RETRIEVER": "RETRIEVER",
            "GENERATOR": "GENERATOR",
        },
    )

    # Decomposer always feeds into retriever
    builder.add_edge("DECOMPOSER", "RETRIEVER")

    builder.add_edge("RETRIEVER", "EVALUATOR")

    builder.add_conditional_edges(
        "EVALUATOR",
        _route_after_evaluator,
        {
            "RETRIEVER": "RETRIEVER",
            "GENERATOR": "GENERATOR",
        },
    )

    builder.add_edge("GENERATOR", "FACT_CHECKER")
    builder.add_edge("FACT_CHECKER", END)

    return builder.compile()


# ──────────────────────────────────────────────────────────────────────────────
# Engine
# ──────────────────────────────────────────────────────────────────────────────

class AgenticRAGEngine:
    def __init__(
        self,
        nodes: AgenticRAGNodes | None = None,
        memory_manager: MemoryManager | None = None,
        max_sub_queries: int = 5,
    ) -> None:
        if nodes is None:
            nodes = AgenticRAGNodes(
                llm=LLMAdapter(),
                vector_retriever=VectorRetriever(),
                web_retriever=TavilyWebRetriever(),
                sql_retriever=SQLiteRetriever(),
            )
        self.nodes = nodes
        self.memory = memory_manager or MemoryManager()
        self.decomposer = SubQueryDecomposer(llm=nodes.llm, max_sub_queries=max_sub_queries)
        self.graph = build_workflow(nodes, self.decomposer)

    def run(
        self,
        question: str,
        sources: list[str] | None = None,
        max_iterations: int = 3,
        session_id: str = "default",
        user_id: str = "anonymous",
        request_id: str = "",
    ) -> dict[str, Any]:
        # Phase 3: inject conversation memory (scoped to user)
        memory_key = f"{user_id}:{session_id}"
        memory_context = self.memory.get_context(memory_key)

        initial_state: RAGState = {
            "question": question,
            "requested_sources": sources or [],
            "max_iterations": max_iterations,
            "retrieval_trace": [],
            "iteration_count": 0,
            "retrieved_docs": [],
            "sources": [],
            "session_id": session_id,
            "memory_context": memory_context,
            "sub_queries": [],
            "user_id": user_id,
            "request_id": request_id,
        }

        result = self.graph.invoke(initial_state)

        # Phase 3: save turn to memory (user-scoped)
        self.memory.save_turn(
            session_id=memory_key,
            question=question,
            answer=result.get("answer", ""),
            query_type=result.get("query_type", "factual"),
            sources=result.get("sources", []),
            confidence=float(result.get("confidence", 0.0) or 0.0),
        )

        return result
