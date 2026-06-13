from __future__ import annotations

import os
from typing import Any

from src.retrievers.base import BaseRetriever


class GoogleDriveRetriever(BaseRetriever):
    """
    Search and retrieve documents from Google Drive.

    Requires:
        pip install google-api-python-client google-auth google-auth-oauthlib

    Setup (Service Account — recommended for server use):
        1. GCP Console → APIs → Enable "Google Drive API"
        2. Create a Service Account → download JSON key
        3. Set GOOGLE_SERVICE_ACCOUNT_JSON=/path/to/key.json
        4. Share Drive folders with the service account email

    Setup (OAuth — for personal use):
        1. Set GOOGLE_CREDENTIALS_JSON=/path/to/credentials.json
        2. First run triggers browser auth flow; token saved to token.json
    """

    def __init__(self) -> None:
        self._service = None
        self._setup()

    def _setup(self) -> None:
        sa_json = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
        creds_json = os.getenv("GOOGLE_CREDENTIALS_JSON")

        if not (sa_json or creds_json):
            return

        try:
            from googleapiclient.discovery import build

            if sa_json and os.path.exists(sa_json):
                from google.oauth2 import service_account
                creds = service_account.Credentials.from_service_account_file(
                    sa_json,
                    scopes=["https://www.googleapis.com/auth/drive.readonly"],
                )
                self._service = build("drive", "v3", credentials=creds)

            elif creds_json and os.path.exists(creds_json):
                from google.oauth2.credentials import Credentials
                from google_auth_oauthlib.flow import InstalledAppFlow
                from google.auth.transport.requests import Request
                import pickle

                token_path = "data/google_token.pickle"
                creds = None
                if os.path.exists(token_path):
                    with open(token_path, "rb") as f:
                        creds = pickle.load(f)
                if not creds or not creds.valid:
                    if creds and creds.expired and creds.refresh_token:
                        creds.refresh(Request())
                    else:
                        flow = InstalledAppFlow.from_client_secrets_file(
                            creds_json,
                            ["https://www.googleapis.com/auth/drive.readonly"]
                        )
                        creds = flow.run_local_server(port=0)
                    with open(token_path, "wb") as f:
                        pickle.dump(creds, f)
                self._service = build("drive", "v3", credentials=creds)
        except Exception:
            self._service = None

    @property
    def source_name(self) -> str:
        return "gdrive"

    @property
    def available(self) -> bool:
        return self._service is not None

    def _get_file_text(self, file_id: str, mime_type: str, max_chars: int = 1200) -> str:
        try:
            from googleapiclient.http import MediaIoBaseDownload
            import io

            if "document" in mime_type:
                # Google Docs → export as plain text
                resp = self._service.files().export(
                    fileId=file_id, mimeType="text/plain"
                ).execute()
                return resp.decode("utf-8", errors="ignore")[:max_chars]
            else:
                req = self._service.files().get_media(fileId=file_id)
                buf = io.BytesIO()
                downloader = MediaIoBaseDownload(buf, req)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
                return buf.getvalue().decode("utf-8", errors="ignore")[:max_chars]
        except Exception:
            return ""

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self._service:
            return []
        try:
            resp = self._service.files().list(
                q=f"fullText contains '{query.replace(chr(39), '')}' and trashed=false",
                pageSize=k,
                fields="files(id,name,mimeType,webViewLink,modifiedTime)",
            ).execute()

            results: list[dict[str, Any]] = []
            for i, f in enumerate(resp.get("files", [])[:k]):
                content = self._get_file_text(f["id"], f.get("mimeType", ""))
                if not content:
                    content = f"Document: {f['name']}"
                results.append({
                    "id": f"gdrive-{f['id']}",
                    "content": f"File: {f['name']}\n\n{content}",
                    "source": f.get("webViewLink", f"https://drive.google.com/file/d/{f['id']}"),
                    "score": max(0.1, 1.0 - (i * 0.1)),
                    "metadata": {
                        "name": f["name"],
                        "mime_type": f.get("mimeType", ""),
                        "modified_time": f.get("modifiedTime", ""),
                    },
                })
            return results
        except Exception:
            return []
