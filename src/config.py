from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal


class Settings:
    """
    Central configuration. Reads from environment variables (loaded from .env).
    Values are validated at startup so misconfigurations fail fast.
    """

    # ── Environment ───────────────────────────────────────────────────────────
    ENV: Literal["development", "staging", "production"] = (
        os.getenv("APP_ENV", "development").lower()  # type: ignore[assignment]
    )
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # ── LLM ──────────────────────────────────────────────────────────────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "")

    # ── Retrieval ─────────────────────────────────────────────────────────────
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
    CHROMA_DIR: str = os.getenv("CHROMA_DIR", "data/chroma")
    SQLITE_DB: str = os.getenv("SQLITE_DB", "data/structured.db")
    RETRIEVAL_THRESHOLD: float = float(os.getenv("RETRIEVAL_THRESHOLD", "0.62"))
    MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "3"))

    # ── Auth ──────────────────────────────────────────────────────────────────
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "change-me-in-production")
    ENABLE_AUTH: bool = os.getenv("ENABLE_AUTH", "false").lower() == "true"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
    REFRESH_TOKEN_EXPIRE_DAYS: int = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))

    # ── Security ──────────────────────────────────────────────────────────────
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
    MAX_UPLOAD_MB: float = float(os.getenv("MAX_UPLOAD_MB", "20"))
    MAX_QUESTION_LENGTH: int = int(os.getenv("MAX_QUESTION_LENGTH", "2000"))

    # ── Cache ─────────────────────────────────────────────────────────────────
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    CACHE_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    ENABLE_CACHE: bool = os.getenv("ENABLE_CACHE", "true").lower() == "true"

    # ── Observability ─────────────────────────────────────────────────────────
    LANGSMITH_API_KEY: str = os.getenv("LANGSMITH_API_KEY", "")
    LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "agentic-rag")

    # ── Extended retrievers ───────────────────────────────────────────────────
    GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
    YOUTUBE_API_KEY: str = os.getenv("YOUTUBE_API_KEY", "")
    NOTION_API_KEY: str = os.getenv("NOTION_API_KEY", "")
    LOCAL_FOLDERS: str = os.getenv("LOCAL_FOLDERS", "")

    @property
    def is_production(self) -> bool:
        return self.ENV == "production"

    @property
    def is_development(self) -> bool:
        return self.ENV == "development"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.MAX_UPLOAD_MB * 1024 * 1024)

    def mask_secrets(self, text: str) -> str:
        """Replace API key values with masked versions in log output."""
        secrets = [
            self.GROQ_API_KEY, self.GEMINI_API_KEY, self.OPENAI_API_KEY,
            self.TAVILY_API_KEY, self.JWT_SECRET_KEY, self.LANGSMITH_API_KEY,
        ]
        for secret in secrets:
            if secret and len(secret) > 8:
                text = text.replace(secret, f"{secret[:6]}...{secret[-4:]}")
        return text

    def validate(self) -> list[str]:
        """Return list of warnings for misconfiguration."""
        warnings = []
        if self.is_production and self.JWT_SECRET_KEY == "change-me-in-production":
            warnings.append("JWT_SECRET_KEY is using the default value in production!")
        if self.is_production and self.DEBUG:
            warnings.append("DEBUG=true in production environment!")
        if not any([self.GROQ_API_KEY, self.GEMINI_API_KEY, self.OPENAI_API_KEY]):
            warnings.append("No LLM provider configured. Set GROQ_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY.")
        return warnings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
