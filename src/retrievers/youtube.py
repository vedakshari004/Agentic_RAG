from __future__ import annotations

import os
import re
from typing import Any

from src.retrievers.base import BaseRetriever


class YouTubeRetriever(BaseRetriever):
    """
    Search YouTube and retrieve video transcripts.

    Requires:
        pip install youtube-transcript-api google-api-python-client

    Optional env vars:
        YOUTUBE_API_KEY  — for searching videos by query
                           (without it, pass video_ids directly)
    """

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("YOUTUBE_API_KEY")
        self._youtube = None

        if self.api_key:
            try:
                from googleapiclient.discovery import build
                self._youtube = build("youtube", "v3", developerKey=self.api_key)
            except ImportError:
                self._youtube = None

    @property
    def source_name(self) -> str:
        return "youtube"

    @property
    def available(self) -> bool:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            return True
        except ImportError:
            return False

    def _get_transcript(self, video_id: str, max_chars: int = 1200) -> str:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            entries = YouTubeTranscriptApi.get_transcript(video_id)
            text = " ".join(e["text"] for e in entries)
            return text[:max_chars]
        except Exception:
            return ""

    def _search_video_ids(self, query: str, k: int) -> list[dict[str, str]]:
        """Returns list of {video_id, title} dicts."""
        if not self._youtube:
            return []
        try:
            resp = self._youtube.search().list(
                q=query, part="snippet", maxResults=k, type="video"
            ).execute()
            return [
                {
                    "video_id": item["id"]["videoId"],
                    "title": item["snippet"]["title"],
                    "channel": item["snippet"]["channelTitle"],
                    "published": item["snippet"].get("publishedAt", ""),
                }
                for item in resp.get("items", [])
            ]
        except Exception:
            return []

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self.available:
            return []

        videos = self._search_video_ids(query, k)

        # Fallback: if no YouTube Data API key, try fetching transcript for IDs
        # embedded in the query (e.g. "https://youtube.com/watch?v=XXXX")
        if not videos:
            ids = re.findall(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", query)
            videos = [{"video_id": vid, "title": vid, "channel": "", "published": ""} for vid in ids[:k]]

        results: list[dict[str, Any]] = []
        for i, v in enumerate(videos[:k]):
            vid = v["video_id"]
            transcript = self._get_transcript(vid)
            if not transcript:
                continue
            results.append({
                "id": f"youtube-{vid}",
                "content": f"Video: {v['title']}\nChannel: {v.get('channel', '')}\n\nTranscript:\n{transcript}",
                "source": f"https://www.youtube.com/watch?v={vid}",
                "score": max(0.1, 1.0 - (i * 0.12)),
                "metadata": {
                    "video_id": vid,
                    "title": v["title"],
                    "channel": v.get("channel", ""),
                    "published_date": v.get("published", ""),
                },
            })

        return results
