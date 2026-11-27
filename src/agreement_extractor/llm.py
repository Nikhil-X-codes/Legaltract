"""LLM provider abstractions, Groq API adapter, and deterministic mock provider."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import time
from typing import Any

import httpx

from agreement_extractor.config import Settings


class LLMProviderError(Exception):
    """Raised when an LLM provider fails, times out, or is misconfigured."""


class LLMProvider(ABC):
    """Abstract interface for structured JSON metadata extraction providers."""

    provider_name: str
    model_name: str | None

    @abstractmethod
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        """Return a JSON string response for the given prompt and JSON schema."""


class GroqProvider(LLMProvider):
    """Groq OpenAI-compatible chat completions adapter for structured JSON extraction."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMProviderError(
                "GROQ_API_KEY is required when using the Groq provider. "
                "Set GROQ_API_KEY in Assignment 1/.env or environment variables."
            )
        self.provider_name = "groq"
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        max_rate_limit_retries = 4
        data: dict[str, Any] | None = None
        for attempt in range(max_rate_limit_retries + 1):
            try:
                if self._external_client is not None:
                    response = self._external_client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        response = client.post(
                            f"{self.base_url}/chat/completions",
                            headers=headers,
                            json=payload,
                        )
                if response.status_code in (429, 503) and attempt < max_rate_limit_retries:
                    retry_after_raw = response.headers.get("retry-after")
                    try:
                        delay = float(retry_after_raw) if retry_after_raw else (5.0 * (2**attempt))
                    except ValueError:
                        delay = 5.0 * (2**attempt)
                    time.sleep(min(max(delay, 1.0), 60.0))
                    continue
                response.raise_for_status()
                data = response.json()
                break
            except httpx.HTTPError as exc:
                raise LLMProviderError(
                    f"Groq API request failed ({self.base_url}, model={self.model_name}): {exc}"
                ) from exc
            except ValueError as exc:
                raise LLMProviderError(f"Groq API returned invalid JSON envelope: {exc}") from exc

        if data is None:
            raise LLMProviderError(
                f"Groq API rate-limit retries exhausted ({self.base_url}, model={self.model_name})."
            )

        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError(f"Groq API returned no choices: {data!r}")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError(
                f"Groq API returned empty completion content for model={self.model_name}."
            )
        return content


class MockLLMProvider(LLMProvider):
    """Deterministic mock provider for offline unit and integration testing."""

    def __init__(
        self,
        responses: Sequence[str | Exception] | Callable[[str, str], str] | None = None,
        model_name: str = "mock-model",
    ) -> None:
        self.provider_name = "mock"
        self.model_name = model_name
        self._callable = responses if callable(responses) else None
        self._queue = list(responses) if (responses is not None and not callable(responses)) else []
        self.calls: list[tuple[str, str]] = []

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self._callable is not None:
            return self._callable(system_prompt, user_prompt)
        if not self._queue:
            raise LLMProviderError("MockLLMProvider exhausted its configured responses.")
        next_item = self._queue.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def build_provider(settings: Settings | None = None) -> LLMProvider:
    """Construct the configured LLMProvider from application settings."""
    cfg = settings or Settings()
    if cfg.extraction_provider == "groq":
        return GroqProvider(
            api_key=cfg.groq_api_key or "",
            model=cfg.groq_model,
            base_url=cfg.groq_base_url,
            timeout_seconds=cfg.groq_timeout_seconds,
        )
    if cfg.extraction_provider == "mock":
        return MockLLMProvider()
    raise LLMProviderError(f"Unsupported extraction provider: {cfg.extraction_provider}")
