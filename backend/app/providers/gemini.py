"""Gemini LLM provider built on the official Google Gen AI Python SDK."""

from __future__ import annotations

import json
import os
import ssl
import threading

import httpx
import truststore
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 30.0


class GeminiProviderError(Exception):
    """Base exception for Gemini provider failures."""


class GeminiConfigError(GeminiProviderError):
    """Raised when Gemini configuration (such as API key or settings) is missing or invalid."""


class GeminiAuthError(GeminiProviderError):
    """Raised when Gemini rejects authentication credentials (HTTP 401/403)."""


class GeminiTimeoutError(GeminiProviderError):
    """Raised when a Gemini API request exceeds the configured timeout."""


class GeminiUnavailableError(GeminiProviderError):
    """Raised when the Gemini API is unavailable or rejects a request."""


class GeminiRateLimitError(GeminiUnavailableError):
    """Raised when the Gemini API rate limit or quota is exceeded."""


class GeminiInvalidResponseError(GeminiProviderError):
    """Raised when Gemini returns an empty or unreadable response."""


def _is_schema_complexity_error(exc: genai_errors.APIError) -> bool:
    """Return True when Gemini rejects a Pydantic response_schema for FSA state complexity."""
    if exc.code != 400:
        return False
    msg = str(exc).lower()
    return (
        "too many states" in msg
        or ("schema" in msg and "constraint" in msg)
        or "too deeply nested" in msg
    )


def _strip_nonessential_schema_metadata(node: object) -> object:
    """Remove nonessential JSON Schema `title`/`description` metadata while keeping constraints.

    Keys inside `properties`, `$defs`, and `definitions` mappings represent actual
    model field or definition names (for example, a Pydantic field named `title` or
    `description`) and are always preserved verbatim.
    """
    if isinstance(node, list):
        return [_strip_nonessential_schema_metadata(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, object] = {}
    for key, value in node.items():
        if key in ("title", "description"):
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            cleaned[key] = {
                prop_name: _strip_nonessential_schema_metadata(prop_schema)
                for prop_name, prop_schema in value.items()
            }
        else:
            cleaned[key] = _strip_nonessential_schema_metadata(value)
    return cleaned


def _compact_json_schema(response_schema: type[BaseModel]) -> dict[str, object]:
    """Return a compacted JSON Schema dict with nonessential metadata stripped."""
    compacted = _strip_nonessential_schema_metadata(response_schema.model_json_schema())
    return compacted if isinstance(compacted, dict) else {}


def _append_schema_instruction(
    system_instruction: str | None,
    response_schema: type[BaseModel],
) -> str:
    """Append compact JSON schema instructions when falling back to JSON-mode generation."""
    schema_json = json.dumps(_compact_json_schema(response_schema), separators=(",", ":"))
    directive = (
        "Return ONLY a single valid JSON object conforming strictly to "
        f"`{response_schema.__name__}` (do not wrap in markdown fences):\n{schema_json}"
    )
    if system_instruction and system_instruction.strip():
        return f"{system_instruction.strip()}\n\n{directive}"
    return directive


def _extract_gemini_usage(response: object) -> dict[str, int] | None:
    """Extract safe token usage counts when exposed by the Gemini SDK response."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)
    result: dict[str, int] = {}
    if isinstance(prompt_tokens, int):
        result["input_tokens"] = prompt_tokens
    if isinstance(output_tokens, int):
        result["output_tokens"] = output_tokens
    if isinstance(total_tokens, int):
        result["total_tokens"] = total_tokens
    return result or None


class GeminiProvider:
    """Thin wrapper around the official Google Gen AI SDK for structured generation."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._api_key_override = api_key
        self._model_override = model
        self._timeout_override = timeout_seconds
        self._usage_local = threading.local()
        self._schema_cache_lock = threading.Lock()
        self._complex_schema_cache: set[tuple[str, type[BaseModel]]] = set()

    def is_schema_complexity_cached(
        self,
        response_schema: type[BaseModel],
        *,
        model: str | None = None,
    ) -> bool:
        """Return True if `(model, response_schema)` hit FSA complexity fallback."""
        resolved_model = model if model is not None else self._get_model()
        with self._schema_cache_lock:
            return (resolved_model, response_schema) in self._complex_schema_cache

    @property
    def last_usage(self) -> dict[str, int] | None:
        """Return token usage metadata from the most recent call on this thread, if available."""
        return getattr(self._usage_local, "usage", None)

    def _get_api_key(self) -> str:
        raw_key = (
            self._api_key_override
            if self._api_key_override is not None
            else os.getenv("GEMINI_API_KEY", "")
        )
        api_key = raw_key.strip()
        if not api_key:
            raise GeminiConfigError("GEMINI_API_KEY is not configured.")
        return api_key

    def _get_model(self) -> str:
        raw_model = (
            self._model_override
            if self._model_override is not None
            else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        )
        model = raw_model.strip()
        return model or DEFAULT_GEMINI_MODEL

    def get_model(self) -> str:
        """Return the configured Gemini model name."""
        return self._get_model()

    def _get_timeout_ms(self) -> int:
        if self._timeout_override is not None:
            timeout_seconds = self._timeout_override
        else:
            raw_timeout = os.getenv("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)).strip()
            try:
                timeout_seconds = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_SECONDS
            except ValueError as exc:
                raise GeminiConfigError(
                    "GEMINI_TIMEOUT_SECONDS must be a positive number."
                ) from exc

        if timeout_seconds <= 0:
            raise GeminiConfigError("GEMINI_TIMEOUT_SECONDS must be greater than zero.")
        return max(1, int(timeout_seconds * 1000))

    def _create_client(self) -> genai.Client:
        api_key = self._get_api_key()
        timeout_ms = self._get_timeout_ms()
        return genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                timeout=timeout_ms,
                client_args={"verify": truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)},
            ),
        )

    def _classify_api_error(self, exc: genai_errors.APIError) -> GeminiProviderError:
        message_lower = str(exc).lower()
        if (
            exc.code in (401, 403)
            or "unauthenticated" in message_lower
            or "permission_denied" in message_lower
            or "api key not valid" in message_lower
        ):
            return GeminiAuthError("Gemini API authentication failed.")
        if exc.code in (408, 504) or "timeout" in message_lower or "deadline" in message_lower:
            return GeminiTimeoutError("Gemini API request timed out.")
        if (
            exc.code == 429
            or "rate limit" in message_lower
            or "resource_exhausted" in message_lower
            or "quota" in message_lower
        ):
            return GeminiRateLimitError("Gemini API rate limit exceeded.")
        return GeminiUnavailableError("Gemini API request failed or service is unavailable.")

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Send a prompt to Gemini and return the raw structured JSON text response."""
        client = self._create_client()
        model = self._get_model()
        self._usage_local.usage = None

        cache_key = (model, response_schema) if response_schema is not None else None
        use_json_only_directly = False
        if cache_key is not None:
            with self._schema_cache_lock:
                use_json_only_directly = cache_key in self._complex_schema_cache

        if use_json_only_directly and response_schema is not None:
            config = genai_types.GenerateContentConfig(
                system_instruction=_append_schema_instruction(
                    system_instruction, response_schema
                ),
                temperature=temperature,
                response_mime_type="application/json",
            )
        else:
            config = genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=response_schema,
            )

        try:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
            except genai_errors.APIError as exc:
                if (
                    not use_json_only_directly
                    and response_schema is not None
                    and _is_schema_complexity_error(exc)
                ):
                    with self._schema_cache_lock:
                        self._complex_schema_cache.add((model, response_schema))
                    # Retry once in JSON-only mode with explicit JSON Schema instructions;
                    # callers still enforce strict Pydantic validation on the returned JSON.
                    fallback_config = genai_types.GenerateContentConfig(
                        system_instruction=_append_schema_instruction(
                            system_instruction, response_schema
                        ),
                        temperature=temperature,
                        response_mime_type="application/json",
                    )
                    response = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=fallback_config,
                    )
                else:
                    raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise GeminiTimeoutError("Gemini API request timed out.") from exc
        except genai_errors.APIError as exc:
            raise self._classify_api_error(exc) from exc
        except (httpx.HTTPError, ConnectionError, OSError) as exc:
            raise GeminiUnavailableError("Unable to connect to the Gemini API.") from exc
        except GeminiProviderError:
            raise
        except Exception as exc:
            raise GeminiUnavailableError("Unexpected error communicating with Gemini API.") from exc
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()

        self._usage_local.usage = _extract_gemini_usage(response)
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise GeminiInvalidResponseError("Gemini returned an empty response.")

        return text.strip()
