from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

# Provider base URLs (all use OpenAI-compatible API)
_PROVIDER_URLS = {
    "groq":   "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openai": None,  # uses default
}

# Default models per provider
_DEFAULT_MODELS = {
    "groq":   "llama-3.1-8b-instant",
    "gemini": "gemini-1.5-flash",
    "openai": "gpt-4o-mini",
}


def _detect_provider() -> tuple[str, str, str]:
    """
    Auto-detect which LLM provider to use based on available env vars.
    Priority: GROQ > GEMINI > OPENAI

    Returns (provider, api_key, model).
    """
    # Explicit override
    provider = os.getenv("LLM_PROVIDER", "").lower()

    if provider == "groq" or (not provider and os.getenv("GROQ_API_KEY")):
        key = os.getenv("GROQ_API_KEY", "")
        model = os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL") or _DEFAULT_MODELS["groq"]
        return "groq", key, model

    if provider == "gemini" or (not provider and os.getenv("GEMINI_API_KEY")):
        key = os.getenv("GEMINI_API_KEY", "")
        model = os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL") or _DEFAULT_MODELS["gemini"]
        return "gemini", key, model

    if provider == "openai" or (not provider and os.getenv("OPENAI_API_KEY")):
        key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or _DEFAULT_MODELS["openai"]
        return "openai", key, model

    return "none", "", ""


class LLMAdapter:
    """
    Provider-agnostic LLM adapter.

    Auto-detects provider from environment variables:
        GROQ_API_KEY   → uses Groq  (free, fast)
        GEMINI_API_KEY → uses Gemini (free tier)
        OPENAI_API_KEY → uses OpenAI (paid)

    Override with LLM_PROVIDER=groq|gemini|openai
    Override model with LLM_MODEL=<model-name>
    """

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        # Allow explicit override (used in tests)
        if api_key is not None:
            self.provider = "openai"
            self.api_key = api_key
            self.model = model or _DEFAULT_MODELS["openai"]
            base_url = None
        else:
            self.provider, self.api_key, self.model = _detect_provider()
            if model:
                self.model = model
            base_url = _PROVIDER_URLS.get(self.provider)

        self._client = None
        self._async_client = None

        if self.api_key:
            try:
                from openai import AsyncOpenAI, OpenAI

                kwargs: dict[str, Any] = {"api_key": self.api_key}
                if base_url:
                    kwargs["base_url"] = base_url

                self._client = OpenAI(**kwargs)
                self._async_client = AsyncOpenAI(**kwargs)
            except Exception:
                self._client = None
                self._async_client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def provider_info(self) -> dict[str, str]:
        return {"provider": self.provider, "model": self.model}

    def _supports_json_mode(self) -> bool:
        """Gemini and some Groq models don't support response_format=json_object."""
        if self.provider == "gemini":
            return False
        # Groq's llama models support it; mixtral doesn't
        if self.provider == "groq" and "mixtral" in self.model:
            return False
        return True

    def json_response(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        if not self._client:
            return None
        try:
            kwargs: dict[str, Any] = dict(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt + " Respond with valid JSON only."},
                    {"role": "user", "content": user_prompt},
                ],
            )
            if self._supports_json_mode():
                kwargs["response_format"] = {"type": "json_object"}

            completion = self._client.chat.completions.create(**kwargs)
            content = (completion.choices[0].message.content or "{}").strip()

            # Strip markdown code fences if model wrapped JSON in them
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(
                    l for l in lines if not l.startswith("```")
                ).strip()

            return json.loads(content)
        except (json.JSONDecodeError, Exception):
            return None

    def text_response(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self._client:
            return None
        try:
            completion = self._client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return (completion.choices[0].message.content or "").strip()
        except Exception:
            return None

    async def stream_text_response(
        self, system_prompt: str, user_prompt: str
    ) -> AsyncIterator[str]:
        """Yield tokens one by one. Works with all providers."""
        if not self._async_client:
            yield "No LLM provider configured. Add GROQ_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY to .env"
            return
        try:
            stream = await self._async_client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                stream=True,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            yield f"[Stream error: {e}]"
