"""Offline checks for the two opt-in Chat Completions providers."""

import json
import sys

import httpx
import pytest

from forgeai import ForgeAIConfig, create_provider

CASES = [
    (
        "cheaper-inference",
        "cheaper_inference_api_key",
        "https://api.cheaperinference.com/v1/chat/completions",
        "gpt-4.1-mini",
    ),
    (
        "freeai",
        "freeai_api_key",
        "https://www.freeai.com/api/v1/chat/completions",
        "auto/chat:free",
    ),
]


@pytest.mark.parametrize("name,key,url,model", CASES)
async def test_chat_request(monkeypatch, name, key, url, model):
    seen = []

    async def respond(_, request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "  answer  "}}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.example")
    provider = create_provider(
        name, **{key: " dedicated "}, api_key="other", base_url="https://other.example"
    )
    assert not seen
    assert await provider.generate("question") == "answer"
    (request,) = seen
    assert str(request.url) == url
    assert request.headers.get_list("Authorization") == ["Bearer dedicated"]
    assert request.headers.get("x-ci-model-lock") == ("1" if name == "cheaper-inference" else None)
    assert json.loads(request.content) == {
        "model": model,
        "messages": [{"role": "user", "content": "question"}],
    }


async def test_only_explicit_matching_keys_authorize_calls(monkeypatch):
    seen = []

    async def respond(_, request):
        seen.append(request)
        return httpx.Response(200)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    for var in ("FREEAI_API_KEY", "CHEAPER_INFERENCE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(var, "ambient")
    monkeypatch.delenv("FORGEAI_DEFAULT_PROVIDER", raising=False)
    assert ForgeAIConfig.from_env().default_provider == "ollama"
    for name, key, _, model in CASES:
        other = "freeai_api_key" if key != "freeai_api_key" else "cheaper_inference_api_key"
        for kwargs in (
            {},
            {key: "  "},
            {key: "invalid\r\nX-Extra: header"},
            {key: "invalid\nkey"},
            {other: "wrong-service", "api_key": "shared"},
        ):
            # The FastAPI example forwards only the caller's provider and model.
            provider = create_provider(name, model=model, **kwargs)
            assert "fallback" in json.loads(await provider.generate("private"))["thought"]
    assert not seen


async def test_missing_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", None)
    provider = create_provider("freeai", freeai_api_key="explicit")
    assert "httpx" in json.loads(await provider.generate("private"))["thought"]


async def test_refusal_is_a_final_answer(monkeypatch):
    async def respond(_, request):
        message = {"content": None, "refusal": "Cannot help with this request."}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    provider = create_provider("freeai", freeai_api_key="explicit")
    assert json.loads(await provider.generate("question")) == {
        "final": "Cannot help with this request."
    }


async def test_connect_retry_preserves_selected_model(monkeypatch):
    seen = []

    async def respond(_, request):
        seen.append(json.loads(request.content)["model"])
        if len(seen) == 1:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    provider = create_provider("freeai", model="auto/coding:free", freeai_api_key="explicit")
    assert await provider.generate("question") == "ok"
    assert seen == ["auto/coding:free", "auto/coding:free"]


@pytest.mark.parametrize("status", [200, 307, 401, 429, 500])
async def test_failed_replies_are_not_replayed_or_echoed(monkeypatch, status):
    seen = []

    async def respond(_, request):
        seen.append(request)
        return httpx.Response(status, text="private", headers={"Location": "https://other.example"})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    provider = create_provider("cheaper-inference", cheaper_inference_api_key="sensitive")
    result = await provider.generate("private")
    assert "fallback" in json.loads(result)["thought"]
    assert "sensitive" not in result and "private" not in result
    assert len(seen) == 1


async def test_read_timeout_does_not_repeat_paid_request(monkeypatch):
    seen = []

    async def respond(_, request):
        seen.append(request)
        raise httpx.ReadTimeout("private")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    provider = create_provider("cheaper-inference", cheaper_inference_api_key="explicit", retries=2)
    assert "fallback" in json.loads(await provider.generate("question"))["thought"]
    assert len(seen) == 1
