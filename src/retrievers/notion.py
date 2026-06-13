from __future__ import annotations

import os
from typing import Any

from src.retrievers.base import BaseRetriever


class NotionRetriever(BaseRetriever):
    """
    Search and retrieve content from Notion pages and databases.

    Requires:
        pip install notion-client
        NOTION_API_KEY environment variable (Notion integration token)

    Setup:
        1. Go to notion.so/my-integrations and create an integration
        2. Copy the Internal Integration Token → set as NOTION_API_KEY
        3. Share the pages/databases you want to search with your integration
    """

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("NOTION_API_KEY")
        self._client = None

        if self.api_key:
            try:
                from notion_client import Client
                self._client = Client(auth=self.api_key)
            except ImportError:
                self._client = None

    @property
    def source_name(self) -> str:
        return "notion"

    @property
    def available(self) -> bool:
        return self._client is not None

    def _extract_text(self, block: dict) -> str:
        """Extract plain text from a Notion block."""
        block_type = block.get("type", "")
        block_data = block.get(block_type, {})
        rich_text = block_data.get("rich_text", [])
        return " ".join(t.get("plain_text", "") for t in rich_text)

    def _page_text(self, page_id: str, max_chars: int = 1000) -> str:
        try:
            blocks = self._client.blocks.children.list(block_id=page_id)
            lines = [self._extract_text(b) for b in blocks.get("results", [])]
            return " ".join(l for l in lines if l)[:max_chars]
        except Exception:
            return ""

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self._client:
            return []
        try:
            resp = self._client.search(query=query, page_size=k)
            results: list[dict[str, Any]] = []
            for i, item in enumerate(resp.get("results", [])[:k]):
                obj_type = item.get("object", "page")
                page_id = item["id"]
                title = ""

                # Extract title
                props = item.get("properties", {})
                for prop in props.values():
                    if prop.get("type") == "title":
                        texts = prop.get("title", [])
                        title = " ".join(t.get("plain_text", "") for t in texts)
                        break

                content = self._page_text(page_id)
                url = item.get("url", f"https://notion.so/{page_id.replace('-', '')}")

                if not content:
                    continue

                results.append({
                    "id": f"notion-{page_id}",
                    "content": f"Title: {title}\n\n{content}",
                    "source": url,
                    "score": max(0.1, 1.0 - (i * 0.1)),
                    "metadata": {
                        "title": title,
                        "page_id": page_id,
                        "object_type": obj_type,
                        "last_edited": item.get("last_edited_time", ""),
                    },
                })
            return results
        except Exception:
            return []
