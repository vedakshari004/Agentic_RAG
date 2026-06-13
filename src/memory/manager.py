from __future__ import annotations

from typing import Any

from src.memory.backends import InMemoryBackend, MemoryBackend


class MemoryManager:
    """
    Stores and retrieves per-session conversation turns.

    Each turn is: {question, answer, query_type, sources, confidence}.
    Context is rendered as a compact text block for injection into LLM prompts.
    """

    def __init__(self, backend: MemoryBackend | None = None, context_turns: int = 5) -> None:
        self._backend = backend or InMemoryBackend()
        self._context_turns = context_turns

    def save_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        query_type: str = "factual",
        sources: list[str] | None = None,
        confidence: float = 0.0,
    ) -> None:
        self._backend.append(
            session_id,
            {
                "question": question,
                "answer": answer[:600],  # cap to keep Redis values small
                "query_type": query_type,
                "sources": sources or [],
                "confidence": round(confidence, 3),
            },
        )

    def get_context(self, session_id: str) -> str:
        """Return a formatted string of recent turns for prompt injection."""
        turns = self._backend.get(session_id, self._context_turns)
        if not turns:
            return ""
        lines = ["Previous conversation context:"]
        for t in turns:
            lines.append(f"  Q: {t.get('question', '')}")
            lines.append(f"  A: {t.get('answer', '')[:300]}")
        return "\n".join(lines)

    def get_turns(self, session_id: str) -> list[dict[str, Any]]:
        return self._backend.get(session_id, self._context_turns)

    def clear(self, session_id: str) -> None:
        self._backend.clear(session_id)
