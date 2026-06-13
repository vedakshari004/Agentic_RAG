"""Tests for Phase 10: Retriever interface and advanced sources."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.retrievers.base import BaseRetriever, RetrieverRegistry
from src.retrievers.local_folder import LocalFolderRetriever


# ─────────────────────────────────────────────────────────────────────────────
# Retriever Interface (BaseRetriever)
# ─────────────────────────────────────────────────────────────────────────────

class ConcreteRetriever(BaseRetriever):
    """Minimal concrete implementation for testing the interface."""
    def search(self, query, k=5):
        return [{"id": "t1", "content": "test content", "source": "test", "score": 0.9, "metadata": {}}]

    @property
    def source_name(self):
        return "test"


class TestBaseRetriever:
    def test_concrete_retriever_implements_interface(self):
        r = ConcreteRetriever()
        results = r.search("hello")
        assert isinstance(results, list)
        assert results[0]["id"] == "t1"

    def test_available_defaults_to_true(self):
        assert ConcreteRetriever().available is True

    def test_source_name_is_string(self):
        assert isinstance(ConcreteRetriever().source_name, str)


# ─────────────────────────────────────────────────────────────────────────────
# RetrieverRegistry
# ─────────────────────────────────────────────────────────────────────────────

class TestRetrieverRegistry:
    def test_register_and_retrieve(self):
        registry = RetrieverRegistry()
        registry.register(ConcreteRetriever())
        assert registry.get("test") is not None

    def test_available_sources_lists_only_available(self):
        class UnavailableRetriever(ConcreteRetriever):
            @property
            def available(self): return False
            @property
            def source_name(self): return "unavailable"

        registry = RetrieverRegistry()
        registry.register(ConcreteRetriever())
        registry.register(UnavailableRetriever())
        sources = registry.available_sources()
        assert "test" in sources
        assert "unavailable" not in sources

    def test_search_merges_results(self):
        class ARetriever(ConcreteRetriever):
            @property
            def source_name(self): return "a"
            def search(self, q, k=5):
                return [{"id": "a1", "content": "A content", "source": "a", "score": 0.8, "metadata": {}}]

        class BRetriever(ConcreteRetriever):
            @property
            def source_name(self): return "b"
            def search(self, q, k=5):
                return [{"id": "b1", "content": "B content", "source": "b", "score": 0.7, "metadata": {}}]

        registry = RetrieverRegistry()
        registry.register(ARetriever())
        registry.register(BRetriever())
        results = registry.search("query")
        ids = {r["id"] for r in results}
        assert "a1" in ids and "b1" in ids

    def test_search_isolates_failed_source(self):
        class FailingRetriever(ConcreteRetriever):
            @property
            def source_name(self): return "failing"
            def search(self, q, k=5): raise RuntimeError("boom")

        registry = RetrieverRegistry()
        registry.register(ConcreteRetriever())
        registry.register(FailingRetriever())
        results = registry.search("query")
        # Should still get results from ConcreteRetriever
        assert any(r["id"] == "t1" for r in results)

    def test_method_chaining(self):
        registry = (
            RetrieverRegistry()
            .register(ConcreteRetriever())
        )
        assert isinstance(registry, RetrieverRegistry)


# ─────────────────────────────────────────────────────────────────────────────
# LocalFolderRetriever
# ─────────────────────────────────────────────────────────────────────────────

class TestLocalFolderRetriever:
    def test_indexes_txt_files(self, tmp_path):
        (tmp_path / "doc1.txt").write_text("LangGraph is a graph orchestration library for AI agents.")
        (tmp_path / "doc2.txt").write_text("ChromaDB is a vector database for semantic search.")
        retriever = LocalFolderRetriever(folders=[str(tmp_path)])
        assert retriever.available
        assert len(retriever._index) == 2

    def test_search_returns_relevant_docs(self, tmp_path):
        (tmp_path / "langgraph.txt").write_text("LangGraph orchestrates AI agent workflows using graphs.")
        (tmp_path / "databases.txt").write_text("SQL databases store structured relational data.")
        retriever = LocalFolderRetriever(folders=[str(tmp_path)])
        results = retriever.search("LangGraph agent graph", k=5)
        assert results
        assert any("LangGraph" in r["content"] for r in results)

    def test_search_ranks_by_relevance(self, tmp_path):
        (tmp_path / "relevant.txt").write_text("LangGraph LangGraph LangGraph agents graphs workflows")
        (tmp_path / "irrelevant.txt").write_text("Cooking recipes pasta tomato sauce ingredients")
        retriever = LocalFolderRetriever(folders=[str(tmp_path)])
        results = retriever.search("LangGraph agents", k=5)
        assert results[0]["source"].endswith("relevant.txt")

    def test_skips_unsupported_extensions(self, tmp_path):
        (tmp_path / "valid.txt").write_text("valid content here to search")
        (tmp_path / "binary.exe").write_bytes(b"\x00\x01\x02")
        (tmp_path / "image.png").write_bytes(b"\x89PNG")
        retriever = LocalFolderRetriever(folders=[str(tmp_path)])
        assert len(retriever._index) == 1

    def test_indexes_markdown_files(self, tmp_path):
        (tmp_path / "readme.md").write_text("# Project\nThis is a RAG project using LangGraph.")
        retriever = LocalFolderRetriever(folders=[str(tmp_path)])
        results = retriever.search("RAG LangGraph project")
        assert results

    def test_empty_folder_not_available(self, tmp_path):
        retriever = LocalFolderRetriever(folders=[str(tmp_path)])
        assert not retriever.available

    def test_add_folder_reindexes(self, tmp_path):
        folder_a = tmp_path / "a"
        folder_a.mkdir()
        (folder_a / "doc.txt").write_text("content in folder a")
        retriever = LocalFolderRetriever(folders=[str(folder_a)])
        assert len(retriever._index) == 1

        folder_b = tmp_path / "b"
        folder_b.mkdir()
        (folder_b / "doc2.txt").write_text("content in folder b")
        count = retriever.add_folder(str(folder_b))
        assert count == 2

    def test_source_name_is_local(self):
        retriever = LocalFolderRetriever(folders=[])
        assert retriever.source_name == "local"


# ─────────────────────────────────────────────────────────────────────────────
# Unavailable retriever stubs (no keys configured)
# ─────────────────────────────────────────────────────────────────────────────

class TestUnavailableRetrievers:
    def test_github_unavailable_without_token(self):
        from src.retrievers.github import GitHubRetriever
        r = GitHubRetriever(token="")
        assert not r.available
        assert r.search("query") == []

    def test_youtube_search_returns_empty_without_package(self):
        from src.retrievers.youtube import YouTubeRetriever
        r = YouTubeRetriever(api_key="")
        # If youtube_transcript_api not installed, available=False → returns []
        if not r.available:
            assert r.search("query") == []

    def test_notion_unavailable_without_key(self):
        from src.retrievers.notion import NotionRetriever
        r = NotionRetriever(api_key="")
        assert not r.available
        assert r.search("query") == []

    def test_gdrive_unavailable_without_credentials(self):
        from src.retrievers.gdrive import GoogleDriveRetriever
        r = GoogleDriveRetriever()
        assert not r.available
        assert r.search("query") == []
