from __future__ import annotations

import time
from typing import Any

from src.utils.text import keyword_set, overlap_ratio


# ---------------------------------------------------------------------------
# Embedding-based semantic similarity (optional)
# ---------------------------------------------------------------------------

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def _embed_openai(texts: list[str], api_key: str, model: str = "text-embedding-3-small") -> list[list[float]] | None:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.embeddings.create(input=texts, model=model)
        return [item.embedding for item in resp.data]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Source authority scoring
# ---------------------------------------------------------------------------

_AUTHORITY_DOMAINS = {
    "arxiv.org": 0.95,
    "nature.com": 0.95,
    "ieee.org": 0.93,
    "acm.org": 0.93,
    "openai.com": 0.90,
    "anthropic.com": 0.90,
    "google.com": 0.85,
    "microsoft.com": 0.85,
    "github.com": 0.80,
    "stackoverflow.com": 0.78,
    "wikipedia.org": 0.72,
    "medium.com": 0.55,
    "reddit.com": 0.45,
}

_SQL_AUTHORITY = 0.70   # internal structured data
_VEC_AUTHORITY = 0.75   # indexed documents


def _source_authority(source: str) -> float:
    if not source:
        return 0.50
    if source.startswith("sqlite:"):
        return _SQL_AUTHORITY
    if source == "vector_store":
        return _VEC_AUTHORITY
    source_lower = source.lower()
    for domain, score in _AUTHORITY_DOMAINS.items():
        if domain in source_lower:
            return score
    if source_lower.startswith("http"):
        return 0.65  # Unknown web source
    return 0.55


# ---------------------------------------------------------------------------
# Freshness scoring (improved — parses actual year mentions)
# ---------------------------------------------------------------------------

import re as _re

_YEAR_PATTERN = _re.compile(r"\b(202[0-9])\b")
_CURRENT_YEAR = 2026


def _doc_freshness(doc: dict[str, Any]) -> float:
    pub_date = doc.get("metadata", {}).get("published_date", "") or ""
    content = doc.get("content", "") or ""
    source = doc.get("source", "") or ""

    combined = f"{pub_date} {content[:400]} {source}"
    years = [int(y) for y in _YEAR_PATTERN.findall(combined)]
    if years:
        most_recent = max(years)
        age = _CURRENT_YEAR - most_recent
        if age <= 0:
            return 1.0
        if age == 1:
            return 0.85
        if age == 2:
            return 0.70
        return max(0.30, 0.70 - (age - 2) * 0.10)

    # No year found — penalise slightly
    if source.startswith("http"):
        return 0.65  # web but undated
    return 0.55


# ---------------------------------------------------------------------------
# HybridEvaluator
# ---------------------------------------------------------------------------

class HybridEvaluator:
    """
    Produces a weighted hybrid score:

        overall = 0.40 * semantic_similarity
                + 0.30 * completeness
                + 0.20 * freshness
                + 0.10 * source_authority

    Semantic similarity uses OpenAI embeddings when available and falls back
    to keyword overlap_ratio otherwise.
    """

    WEIGHTS = {
        "semantic_similarity": 0.40,
        "completeness": 0.30,
        "freshness": 0.20,
        "source_authority": 0.10,
    }

    def __init__(self, openai_api_key: str | None = None, embedding_model: str = "text-embedding-3-small") -> None:
        self._api_key = openai_api_key
        self._embedding_model = embedding_model

    # ------------------------------------------------------------------
    # Semantic similarity
    # ------------------------------------------------------------------

    def _semantic_similarity(self, query: str, docs: list[dict[str, Any]]) -> float:
        if not docs:
            return 0.0

        snippets = [doc.get("content", "")[:512] for doc in docs[:6]]

        # Try embedding-based similarity
        if self._api_key:
            embeddings = _embed_openai([query] + snippets, self._api_key, self._embedding_model)
            if embeddings and len(embeddings) == len(snippets) + 1:
                q_vec = embeddings[0]
                doc_vecs = embeddings[1:]
                sims = [_cosine(q_vec, d) for d in doc_vecs]
                return round(sum(sims) / len(sims), 3)

        # Fallback: keyword overlap
        scores = [overlap_ratio(query, s) for s in snippets if s]
        return round(sum(scores) / len(scores), 3) if scores else 0.0

    # ------------------------------------------------------------------
    # Completeness
    # ------------------------------------------------------------------

    def _completeness(self, query: str, docs: list[dict[str, Any]], query_type: str) -> float:
        if not docs:
            return 0.0
        expected = {"factual": 2, "analytical": 4, "comparison": 4, "how-to": 3}.get(query_type, 3)
        query_kw = keyword_set(query)
        if not query_kw:
            return 0.6
        coverage: set[str] = set()
        for doc in docs[:6]:
            coverage.update(query_kw & keyword_set(doc.get("content", "")))
        kw_cov = len(coverage) / len(query_kw)
        depth = min(len(docs) / expected, 1.0)
        return round(kw_cov * 0.65 + depth * 0.35, 3)

    # ------------------------------------------------------------------
    # Freshness
    # ------------------------------------------------------------------

    def _freshness(self, query: str, docs: list[dict[str, Any]]) -> float:
        if not docs:
            return 0.0
        freshness_kw = {"today", "latest", "current", "recent", "2026", "2025", "yesterday", "new"}
        needs_fresh = any(tok in query.lower() for tok in freshness_kw)
        doc_scores = [_doc_freshness(d) for d in docs[:6]]
        avg = sum(doc_scores) / len(doc_scores)
        if needs_fresh:
            return round(avg * 1.1, 3)  # boost by 10 % when freshness is critical
        return round(avg, 3)

    # ------------------------------------------------------------------
    # Source authority
    # ------------------------------------------------------------------

    def _authority(self, docs: list[dict[str, Any]]) -> float:
        if not docs:
            return 0.0
        scores = [_source_authority(doc.get("source", "")) for doc in docs[:6]]
        return round(sum(scores) / len(scores), 3)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def evaluate(
        self,
        query: str,
        docs: list[dict[str, Any]],
        query_type: str = "factual",
    ) -> dict[str, float]:
        sem = min(self._semantic_similarity(query, docs), 1.0)
        comp = min(self._completeness(query, docs, query_type), 1.0)
        fresh = min(self._freshness(query, docs), 1.0)
        auth = min(self._authority(docs), 1.0)

        overall = round(
            sem * self.WEIGHTS["semantic_similarity"]
            + comp * self.WEIGHTS["completeness"]
            + fresh * self.WEIGHTS["freshness"]
            + auth * self.WEIGHTS["source_authority"],
            3,
        )

        return {
            "semantic_similarity": sem,
            "completeness": comp,
            "freshness": fresh,
            "source_authority": auth,
            "overall": overall,
        }
