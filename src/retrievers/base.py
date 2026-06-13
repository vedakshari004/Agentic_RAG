from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseRetriever(ABC):
    """
    Plug-and-play retriever interface.

    Every retriever — built-in or custom — must implement this contract.
    Add a new source by subclassing, implementing the three members below,
    and registering it with RetrieverRegistry.
    """

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """
        Return up to k documents relevant to query.

        Each document must be a dict with at minimum:
            id       (str)   — unique identifier
            content  (str)   — text content
            source   (str)   — origin URL, file path, or identifier
            score    (float) — relevance score 0.0–1.0
            metadata (dict)  — arbitrary extra fields
        """
        ...

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Short identifier used in source plans, e.g. 'vector', 'github'."""
        ...

    @property
    def available(self) -> bool:
        """False if the retriever cannot service requests (missing keys, etc.)."""
        return True


class RetrieverRegistry:
    """
    Central registry for all retrievers.

    Usage:
        registry = RetrieverRegistry()
        registry.register(GitHubRetriever(token="..."))
        registry.register(YouTubeRetriever())

        docs = registry.search("query", sources=["github", "youtube"])
    """

    def __init__(self) -> None:
        self._retrievers: dict[str, BaseRetriever] = {}

    def register(self, retriever: BaseRetriever) -> "RetrieverRegistry":
        self._retrievers[retriever.source_name] = retriever
        return self

    def get(self, name: str) -> BaseRetriever | None:
        return self._retrievers.get(name)

    def available_sources(self) -> list[str]:
        return [name for name, r in self._retrievers.items() if r.available]

    def search(
        self,
        query: str,
        sources: list[str] | None = None,
        k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search across all (or specified) available sources."""
        targets = sources or self.available_sources()
        results: list[dict[str, Any]] = []
        for name in targets:
            r = self._retrievers.get(name)
            if r and r.available:
                try:
                    results.extend(r.search(query, k=k))
                except Exception:
                    pass
        return results

    def __repr__(self) -> str:
        return f"RetrieverRegistry(sources={list(self._retrievers.keys())})"
