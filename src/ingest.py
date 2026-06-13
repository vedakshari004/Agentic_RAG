from __future__ import annotations

from io import BytesIO
from typing import Any


def extract_text(filename: str, content: bytes) -> str:
    """Extract plain text from PDF, TXT, or MD files."""
    if not filename or not content:
        return ""

    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(BytesIO(content))
            return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        except Exception:
            return ""

    if lower.endswith(".txt") or lower.endswith(".md"):
        return content.decode("utf-8", errors="ignore").strip()

    return ""


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """
    Split text into overlapping chunks for better retrieval.

    Args:
        text:       Full document text.
        chunk_size: Target characters per chunk.
        overlap:    Characters of overlap between consecutive chunks.
    """
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            last_period = max(chunk.rfind(". "), chunk.rfind(".\n"), chunk.rfind("\n\n"))
            if last_period > chunk_size // 2:
                end = start + last_period + 1
                chunk = text[start:end]

        chunks.append(chunk.strip())
        start = end - overlap

    return [c for c in chunks if c]


def batch_ingest(
    files: list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """
    Batch ingest multiple files into indexable document chunks.

    Args:
        files: List of {"filename": str, "content": bytes, "metadata": dict}
        chunk_size: Characters per chunk
        overlap: Overlap between chunks

    Returns:
        List of {"content", "source", "metadata"} dicts ready for VectorRetriever.
    """
    docs: list[dict[str, Any]] = []
    for file_info in files:
        filename = file_info.get("filename", "unknown")
        content = file_info.get("content", b"")
        extra_meta = file_info.get("metadata", {})

        text = extract_text(filename, content)
        if not text:
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(chunks):
            docs.append({
                "content": chunk,
                "source": filename,
                "metadata": {
                    "source": filename,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    **extra_meta,
                },
            })

    return docs
