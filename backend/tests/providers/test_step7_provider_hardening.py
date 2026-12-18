"""Offline regression tests for Step 7 live-discovered provider compatibility fixes.

Covers:
1. GeminiProvider HTTP 400 INVALID_ARGUMENT ('too many states' FSA schema limit)
   retrying once in JSON-only mode with explicit JSON Schema instructions while
   preserving strict downstream Pydantic validation and capturing SDK token usage.
2. GroqProvider HTTP 413 TPM rate-limit error classification into GroqRateLimitError
   and SDK completion token usage capture.
"""

from __future__ import annotations

import json
import ssl
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import groq
import httpx
import pytest
import truststore
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from app.providers.gemini import GeminiProvider, GeminiUnavailableError
from app.providers.groq import GroqProvider, GroqRateLimitError


class _ComplexSchema(BaseModel):
    title: str = Field(..., min_length=2, max_length=2000)
    ok: bool


def test_gemini_client_uses_verified_system_trust_context(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured: dict[str, Any] = {}

    def create_client(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    with patch("app.providers.gemini.genai.Client", side_effect=create_client):
        GeminiProvider()._create_client()

    options = captured["http_options"]
    context = options.client_args["verify"]
    assert isinstance(context, truststore.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_gemini_retries_once_in_json_only_mode_on_schema_complexity_400(monkeypatch):
    calls: list[dict[str, Any]] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any):
            calls.append({"model": model, "contents": contents, "config": config})
            if len(calls) == 1:
                raise genai_errors.ClientError(
                    400,
                    {
                        "error": {
                            "code": 400,
                            "message": (
                                "The specified schema produces a constraint that has too "
                                "many states for serving."
                            ),
                            "status": "INVALID_ARGUMENT",
                        }
                    },
                )
            return SimpleNamespace(
                text=json.dumps({"title": "Recovered JSON", "ok": True}),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=120,
                    candidates_token_count=35,
                    total_token_count=155,
                ),
            )

    class _FakeClient:
        def __init__(self) -> None:
            self.models = _FakeModels()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fake_client = _FakeClient()
    provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(provider, "_create_client", lambda: fake_client)

    raw = provider.generate_json(
        "Analyze idea",
        system_instruction="Be concise.",
        response_schema=_ComplexSchema,
    )

    assert len(calls) == 2
    assert calls[0]["config"].response_schema is _ComplexSchema
    assert calls[1]["config"].response_schema is None
    assert calls[1]["config"].response_mime_type == "application/json"
    assert "_ComplexSchema" in (calls[1]["config"].system_instruction or "")
    parsed = _ComplexSchema.model_validate_json(raw)
    assert parsed.ok is True
    assert parsed.title == "Recovered JSON"
    assert provider.last_usage == {
        "input_tokens": 120,
        "output_tokens": 35,
        "total_tokens": 155,
    }
    assert fake_client.closed is True


def test_gemini_non_schema_400_does_not_retry(monkeypatch):
    calls = 0

    class _FakeModels:
        def generate_content(self, **_kwargs: Any):
            nonlocal calls
            calls += 1
            raise genai_errors.ClientError(
                400,
                {"error": {"code": 400, "message": "Invalid model parameter."}},
            )

    fake_client = SimpleNamespace(models=_FakeModels(), close=lambda: None)
    provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")
    monkeypatch.setattr(provider, "_create_client", lambda: fake_client)

    with pytest.raises(GeminiUnavailableError):
        provider.generate_json("Analyze idea", response_schema=_ComplexSchema)

    assert calls == 1


def test_groq_classifies_http_413_tpm_limit_as_rate_limit_error(monkeypatch):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(
        413,
        request=req,
        json={
            "error": {
                "message": "Request too large on tokens per minute (TPM): Limit 8000",
                "type": "tokens",
                "code": "rate_limit_exceeded",
            }
        },
    )
    err_413 = groq.APIStatusError(
        "Request too large on tokens per minute (TPM): rate_limit_exceeded",
        response=resp,
        body=resp.json(),
    )

    class _FakeCompletions:
        def create(self, **_kwargs: Any):
            raise err_413

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeCompletions()),
        close=lambda: None,
    )
    provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b")
    monkeypatch.setattr(provider, "_create_client", lambda: fake_client)

    with pytest.raises(GroqRateLimitError):
        provider.generate_json("Large prompt")


def test_groq_captures_sdk_token_usage(monkeypatch):
    class _FakeCompletions:
        def create(self, **_kwargs: Any):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"title": "Groq OK", "ok": true}')
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=90,
                    completion_tokens=20,
                    total_tokens=110,
                ),
            )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeCompletions()),
        close=lambda: None,
    )
    provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b")
    monkeypatch.setattr(provider, "_create_client", lambda: fake_client)

    raw = provider.generate_json("Short prompt")
    assert _ComplexSchema.model_validate_json(raw).ok is True
    assert provider.last_usage == {
        "input_tokens": 90,
        "output_tokens": 20,
        "total_tokens": 110,
    }
