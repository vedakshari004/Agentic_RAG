"""
RAGAS-inspired evaluation framework for the Agentic RAG Engine.

Implements four core metrics without requiring the full RAGAS library:
  - Faithfulness:        Are claims in the answer supported by retrieved context?
  - Context Precision:   Are retrieved docs actually relevant to the question?
  - Context Recall:      Does the context contain the information needed to answer?
  - Answer Relevancy:    Does the answer directly address the question asked?

Install full RAGAS (optional, enables richer scoring):
    pip install ragas datasets
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.utils.text import keyword_set, overlap_ratio


@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: list[str]          # retrieved document contents
    ground_truth: str = ""       # optional reference answer


@dataclass
class EvalResult:
    faithfulness: float
    context_precision: float
    context_recall: float
    answer_relevancy: float
    overall: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness": round(self.faithfulness, 3),
            "context_precision": round(self.context_precision, 3),
            "context_recall": round(self.context_recall, 3),
            "answer_relevancy": round(self.answer_relevancy, 3),
            "overall": round(self.overall, 3),
            "details": self.details,
        }


class RAGASEvaluator:
    """
    Lightweight RAGAS-compatible evaluator.

    Uses LLM when available for richer scoring; falls back to
    statistical methods (keyword overlap) when no LLM is configured.
    """

    def __init__(self, llm=None) -> None:
        self.llm = llm

    # ── Faithfulness ──────────────────────────────────────────────────────────

    def _faithfulness(self, sample: EvalSample) -> float:
        """Fraction of answer claims that are supported by context."""
        if not sample.answer or not sample.contexts:
            return 0.0

        if self.llm and self.llm.available:
            context_text = "\n".join(sample.contexts[:5])
            result = self.llm.json_response(
                system_prompt=(
                    "You are a faithfulness evaluator. Given an answer and context, "
                    "identify all factual claims in the answer and check how many are "
                    "supported by the context. Return JSON: "
                    "{\"total_claims\": int, \"supported_claims\": int, \"score\": float 0-1}"
                ),
                user_prompt=json.dumps({
                    "answer": sample.answer[:800],
                    "context": context_text[:1500],
                }),
            )
            if result and "score" in result:
                return min(float(result["score"]), 1.0)

        # Fallback: keyword overlap between answer and contexts
        answer_kw = keyword_set(sample.answer)
        if not answer_kw:
            return 0.5
        context_kw: set[str] = set()
        for ctx in sample.contexts:
            context_kw.update(keyword_set(ctx))
        supported = len(answer_kw & context_kw) / len(answer_kw)
        return round(min(supported * 1.2, 1.0), 3)  # slight boost for partial matches

    # ── Context Precision ─────────────────────────────────────────────────────

    def _context_precision(self, sample: EvalSample) -> float:
        """Fraction of retrieved contexts that are relevant to the question."""
        if not sample.contexts:
            return 0.0

        relevant = 0
        for ctx in sample.contexts:
            score = overlap_ratio(sample.question, ctx)
            if score > 0.15:
                relevant += 1
        return round(relevant / len(sample.contexts), 3)

    # ── Context Recall ────────────────────────────────────────────────────────

    def _context_recall(self, sample: EvalSample) -> float:
        """How well the contexts cover what's needed to answer the question."""
        if not sample.contexts:
            return 0.0

        question_kw = keyword_set(sample.question)
        if not question_kw:
            return 0.5

        context_kw: set[str] = set()
        for ctx in sample.contexts:
            context_kw.update(keyword_set(ctx))

        covered = len(question_kw & context_kw) / len(question_kw)

        # If ground truth provided, measure against it too
        if sample.ground_truth:
            gt_kw = keyword_set(sample.ground_truth)
            gt_covered = len(gt_kw & context_kw) / len(gt_kw) if gt_kw else 0.5
            covered = (covered + gt_covered) / 2

        return round(min(covered * 1.3, 1.0), 3)

    # ── Answer Relevancy ──────────────────────────────────────────────────────

    def _answer_relevancy(self, sample: EvalSample) -> float:
        """How directly and completely the answer addresses the question."""
        if not sample.answer:
            return 0.0

        if self.llm and self.llm.available:
            result = self.llm.json_response(
                system_prompt=(
                    "Rate how directly the answer addresses the question. "
                    "Return JSON: {\"score\": float 0-1, \"reason\": string}. "
                    "1.0 = perfectly relevant, 0.0 = completely off-topic."
                ),
                user_prompt=json.dumps({
                    "question": sample.question,
                    "answer": sample.answer[:600],
                }),
            )
            if result and "score" in result:
                return min(float(result["score"]), 1.0)

        # Fallback: overlap between question and answer
        return round(min(overlap_ratio(sample.question, sample.answer) * 2.0, 1.0), 3)

    # ── Main evaluate ─────────────────────────────────────────────────────────

    def evaluate(self, sample: EvalSample) -> EvalResult:
        faith = self._faithfulness(sample)
        precision = self._context_precision(sample)
        recall = self._context_recall(sample)
        relevancy = self._answer_relevancy(sample)

        overall = round(
            faith * 0.35 + precision * 0.20 + recall * 0.20 + relevancy * 0.25, 3
        )

        return EvalResult(
            faithfulness=faith,
            context_precision=precision,
            context_recall=recall,
            answer_relevancy=relevancy,
            overall=overall,
            details={
                "question": sample.question[:100],
                "answer_length": len(sample.answer),
                "context_count": len(sample.contexts),
                "has_ground_truth": bool(sample.ground_truth),
            },
        )

    def evaluate_batch(self, samples: list[EvalSample]) -> dict[str, Any]:
        results = [self.evaluate(s) for s in samples]
        if not results:
            return {}

        def avg(metric: str) -> float:
            return round(sum(getattr(r, metric) for r in results) / len(results), 3)

        return {
            "num_samples": len(results),
            "faithfulness": avg("faithfulness"),
            "context_precision": avg("context_precision"),
            "context_recall": avg("context_recall"),
            "answer_relevancy": avg("answer_relevancy"),
            "overall": avg("overall"),
            "per_sample": [r.to_dict() for r in results],
        }
