"""Opt-in text providers using the Chat Completions API."""

from __future__ import annotations

import asyncio
import json

from forgeai.providers.base import BaseProvider


class _ChatProvider(BaseProvider):
    endpoint: str
    lock_model = False

    def __init__(self, model: str, key: str | None, timeout_s: float, retries: int) -> None:
        self.model = model.strip()
        # The FastAPI example lets callers pick a provider. Never infer authorization
        # from the server environment or a generic key passed through the factory.
        self._key = (key or "").strip(" ")
        self.timeout_s = timeout_s
        self.retries = retries

    async def generate(self, prompt: str) -> str:
        if not self._key or not self.model:
            return self._fallback("explicit key and model required")
        if not self._key.isascii() or not self._key.isprintable() or " " in self._key:
            return self._fallback("invalid API key")

        try:
            import httpx
        except ImportError:
            return self._fallback("httpx not installed")

        headers = {"Authorization": f"Bearer {self._key}"}
        if self.lock_model:
            headers["x-ci-model-lock"] = "1"
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        try:
            client = httpx.AsyncClient(follow_redirects=False)
        except (ImportError, OSError, ValueError, httpx.InvalidURL):
            return self._fallback("invalid HTTP client configuration")
        async with client:
            for attempt in range(self.retries + 1):
                try:
                    async with asyncio.timeout(self.timeout_s):
                        response = await client.post(
                            self.endpoint, json=body, headers=headers, timeout=self.timeout_s
                        )
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    # Retry connection setup only. A sent prompt may already be billed.
                    if attempt < self.retries:
                        await asyncio.sleep(0.25 * (attempt + 1))
                    continue
                except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError):
                    return self._fallback("request failed")

                if not response.is_success:
                    return self._fallback(f"HTTP {response.status_code}")
                try:
                    message = response.json()["choices"][0]["message"]
                except (ValueError, TypeError, KeyError, IndexError):
                    return self._fallback("invalid chat response")
                if not isinstance(message, dict):
                    return self._fallback("invalid chat response")
                refusal = message.get("refusal")
                if isinstance(refusal, str) and refusal.strip():
                    # A refusal is final, even if it quotes a JSON tool call.
                    return json.dumps({"final": refusal.strip()})
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
                return self._fallback("empty chat response")
        return self._fallback("connection failed")

    @staticmethod
    def _fallback(reason: str) -> str:
        return json.dumps(
            {
                "thought": f"Provider fallback active: {reason}",
                "final": "I cannot call the LLM right now, but the framework is operational.",
            }
        )


class CheaperInferenceProvider(_ChatProvider):
    """Paid chat with model lock."""

    endpoint = "https://api.cheaperinference.com/v1/chat/completions"
    lock_model = True

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        *,
        cheaper_inference_api_key: str | None = None,
        timeout_s: float = 30.0,
        retries: int = 1,
    ) -> None:
        super().__init__(model, cheaper_inference_api_key, timeout_s, retries)


class FreeAIProvider(_ChatProvider):
    """FreeAI chat. The selected backend may differ across calls."""

    endpoint = "https://www.freeai.com/api/v1/chat/completions"

    def __init__(
        self,
        model: str = "auto/chat:free",
        *,
        freeai_api_key: str | None = None,
        timeout_s: float = 30.0,
        retries: int = 1,
    ) -> None:
        super().__init__(model, freeai_api_key, timeout_s, retries)
