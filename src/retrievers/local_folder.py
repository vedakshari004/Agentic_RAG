from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.retrievers.base import BaseRetriever
from src.utils.text import overlap_ratio

_SUPPORTED_EXTENSIONS = {".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".csv", ".html", ".rst"}


class LocalFolderRetriever(BaseRetriever):
    """
    Index and search files from one or more local directories.

    Usage:
        retriever = LocalFolderRetriever(folders=["docs/", "notes/"])
        retriever.index()   # call once or whenever files change
        docs = retriever.search("my query", k=5)

    Or set LOCAL_FOLDERS env var (comma-separated paths):
        LOCAL_FOLDERS=docs/,notes/,/home/user/research
    """

    def __init__(
        self,
        folders: list[str] | None = None,
        extensions: set[str] | None = None,
        max_file_bytes: int = 512_000,
    ) -> None:
        env_folders = os.getenv("LOCAL_FOLDERS", "")
        parsed_env = [f.strip() for f in env_folders.split(",") if f.strip()]
        self.folders = folders or parsed_env
        self.extensions = extensions or _SUPPORTED_EXTENSIONS
        self.max_file_bytes = max_file_bytes
        self._index: list[dict[str, Any]] = []

        if self.folders:
            self.index()

    @property
    def source_name(self) -> str:
        return "local"

    @property
    def available(self) -> bool:
        return bool(self.folders) and bool(self._index)

    def index(self) -> int:
        """Scan configured folders and build the search index. Returns file count."""
        self._index.clear()
        seen: set[str] = set()

        for folder in self.folders:
            root = Path(folder)
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() not in self.extensions:
                    continue
                abs_path = str(path.resolve())
                if abs_path in seen:
                    continue
                seen.add(abs_path)
                try:
                    stat = path.stat()
                    if stat.st_size > self.max_file_bytes:
                        continue
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    if not text.strip():
                        continue
                    self._index.append({
                        "id": f"local-{abs_path}",
                        "content": text,
                        "source": abs_path,
                        "mtime": stat.st_mtime,
                    })
                except Exception:
                    continue

        return len(self._index)

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self._index:
            return []

        scored: list[dict[str, Any]] = []
        for doc in self._index:
            score = overlap_ratio(query, doc["content"])
            if score <= 0:
                continue
            scored.append({
                "id": doc["id"],
                "content": doc["content"][:1200],
                "source": doc["source"],
                "score": round(score, 3),
                "metadata": {
                    "path": doc["source"],
                    "mtime": doc.get("mtime", 0),
                },
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def add_folder(self, folder: str) -> int:
        """Dynamically add a new folder and re-index."""
        if folder not in self.folders:
            self.folders.append(folder)
        return self.index()
