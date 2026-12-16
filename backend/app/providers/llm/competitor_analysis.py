"""Gemini provider for competitor analysis — reasons over live search snippets."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from app.agents.competitor_analysis.schemas import SourceExcerpt
from app.config.settings import ApplicationConfig
from app.providers.llm.errors import ProviderFailure
from app.schemas.contracts import ProviderError

if TYPE_CHECKING:
    from app.agents.orchestrator.schemas import Agent3Context

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "competitor_analysis_v1.txt"


# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------


class CompetitorClaimOutput(BaseModel):
    field: Literal[
        "description", "offering", "strength", "weakness", "market_gap", "official_website"
    ]
    text: str
    claim_type: Literal["source_attributed", "inference"]
    source_ids: list[str] = Field(default_factory=list)
    source_excerpts: list[SourceExcerpt] = Field(default_factory=list)
    inference_basis: str | None = None


class CompetitorProfileOutput(BaseModel):
    name: str
    url: str
    official_url: str | None = None
    competitor_type: Literal["direct", "indirect", "substitute", "unknown"] = "unknown"
    classification_basis: str | None = None
    claims: list[CompetitorClaimOutput] = Field(default_factory=list)


class CompetitorAnalysisOutput(BaseModel):
    """Gemini wire-compatible response schema (omits extra='forbid' so REST API accepts it)."""

    competitors: list[CompetitorProfileOutput] = Field(default_factory=list)
    gap_analysis: list[CompetitorClaimOutput] = Field(default_factory=list)
    summary: str = ""


class _StrictCompetitorClaimOutput(CompetitorClaimOutput):
    model_config = ConfigDict(extra="forbid")


class _StrictCompetitorProfileOutput(CompetitorProfileOutput):
    model_config = ConfigDict(extra="forbid")
    claims: list[_StrictCompetitorClaimOutput] = Field(default_factory=list)


class _StrictCompetitorAnalysisOutput(CompetitorAnalysisOutput):
    model_config = ConfigDict(extra="forbid")
    competitors: list[_StrictCompetitorProfileOutput] = Field(default_factory=list)
    gap_analysis: list[_StrictCompetitorClaimOutput] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class GeminiCompetitorAnalysisProvider:
    """
    Calls Gemini to reason over raw search snippets and produce structured
    competitor profiles, gap analysis, and a summary.
    """

    def __init__(self, config: ApplicationConfig, client: Any | None = None) -> None:
        if config.mode != "live" or not config.gemini_api_key or not config.gemini_model:
            raise ValueError(
                "GeminiCompetitorAnalysisProvider requires LIVE mode, a key, and a model."
            )
        self._config = config
        self._client = client
        self._sync_client: Any | None = None
        self._prompt = PROMPT_PATH.read_text(encoding="utf-8")

    async def analyse(
        self,
        idea: str,
        snippets: list[dict[str, Any]],
        *,
        context: Agent3Context | None = None,
    ) -> CompetitorAnalysisOutput:
        """
        Args:
            idea: Plain-text startup idea.
            snippets: Retrieved source records with stable IDs and occurrences metadata.

        Returns:
            Structured CompetitorAnalysisOutput parsed from Gemini's response.
        """
        payload = {
            "startup_idea": idea,
            "search_snippets": snippets,
        }
        if context is not None:
            payload["upstream_context"] = context.model_dump(mode="json")
        input_text = (
            "Startup idea and web search evidence (untrusted):\n"
            + json.dumps(payload, ensure_ascii=False)
        )

        try:
            client = self._get_client()
            async with asyncio.timeout(self._config.gemini_timeout_seconds):
                response = await client.models.generate_content(
                    model=self._config.gemini_model,
                    contents=input_text,
                    config=self._generation_config(
                        system_instruction=self._prompt,
                        response_mime_type="application/json",
                        response_schema=CompetitorAnalysisOutput,
                        max_output_tokens=self._config.competitor_analysis_max_output_tokens,
                        temperature=0,
                    ),
                )
        except TimeoutError:
            raise self._failure("timeout", "Gemini competitor analysis timed out.", True)
        except ProviderFailure:
            raise
        except Exception as exc:
            raise self._classify(exc) from None

        if self._response_is_incomplete(response):
            raise self._failure(
                "incomplete_response",
                "Gemini competitor analysis output was truncated by the token limit.",
            )

        return self._parse(response)

    async def aclose(self) -> None:
        if self._client is not None and self._sync_client is not None:
            try:
                await self._client.aclose()
            finally:
                self._sync_client.close()
                self._client = None
                self._sync_client = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google import genai
        except ImportError:
            raise self._failure(
                "sdk_unavailable",
                "Gemini support is unavailable; the google-genai package is not installed.",
            ) from None

        key = self._config.gemini_api_key
        if key is None:
            raise self._failure("configuration_error", "Gemini credentials are not configured.")
        try:
            self._sync_client = genai.Client(
                api_key=key.get_secret_value(),
                http_options=types.HttpOptions(
                    timeout=round(self._config.gemini_timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            self._client = self._sync_client.aio
        except Exception:
            self._sync_client = None
            raise self._failure(
                "client_initialization_failed", "Gemini client could not be initialized."
            ) from None
        return self._client

    @staticmethod
    def _generation_config(**values: Any) -> types.GenerateContentConfig:
        fields = getattr(types.GenerateContentConfig, "model_fields", {})
        if "automatic_continuation" not in fields:
            raise GeminiCompetitorAnalysisProvider._failure(
                "sdk_incompatible",
                "Installed google-genai SDK lacks required automatic-continuation control.",
            )
        values["automatic_continuation"] = False
        return types.GenerateContentConfig(**values)

    @staticmethod
    def _response_is_incomplete(response: Any) -> bool:
        for candidate in getattr(response, "candidates", None) or []:
            reason = getattr(candidate, "finish_reason", None)
            reason_value = getattr(reason, "value", reason)
            normalized = str(reason_value).upper()
            if normalized.endswith("MAX_TOKENS") or normalized.endswith("CONTINUATION"):
                return True
        return False

    def _parse(self, response: Any) -> CompetitorAnalysisOutput:
        try:
            parsed = getattr(response, "parsed", None)
            if parsed is not None:
                validated = _StrictCompetitorAnalysisOutput.model_validate(
                    parsed.model_dump() if isinstance(parsed, BaseModel) else parsed
                )
                return CompetitorAnalysisOutput.model_validate(validated.model_dump())
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise self._failure("malformed_response", "Gemini returned no competitor analysis.")
            try:
                payload = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                raise self._failure(
                    "malformed_response", "Gemini returned malformed competitor analysis JSON."
                ) from None
            validated = _StrictCompetitorAnalysisOutput.model_validate(payload)
            return CompetitorAnalysisOutput.model_validate(validated.model_dump())
        except ProviderFailure:
            raise
        except Exception:
            raise self._failure(
                "malformed_response", "Gemini returned an unreadable competitor analysis."
            ) from None

    def _classify(self, exc: Exception) -> ProviderFailure:
        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        status_text = str(status).upper()
        type_names = {cls.__name__.casefold() for cls in type(exc).__mro__}
        if status in {401, 403} or any(
            m in status_text for m in ("UNAUTHENTICATED", "PERMISSION_DENIED")
        ):
            return self._failure(
                "authentication_failed", "Gemini authentication failed. Check server settings."
            )
        if status == 429 or "RESOURCE_EXHAUSTED" in status_text:
            return self._failure(
                "rate_limited", "Gemini rate limit reached. Try again later.", True
            )
        if any("timeout" in n for n in type_names):
            return self._failure("timeout", "Gemini request timed out. Try again later.", True)
        if isinstance(exc, OSError) or any(
            m in n
            for n in type_names
            for m in ("connectionerror", "connecterror", "networkerror")
        ):
            return self._failure("network_error", "Gemini could not be reached.", True)
        return self._failure("provider_error", "Gemini could not produce a competitor analysis.")

    @staticmethod
    def _failure(code: str, message: str, retryable: bool = False) -> ProviderFailure:
        return ProviderFailure(
            ProviderError(
                provider="gemini",
                stage="idea_understanding",  # closest available stage in the contract
                code=code,
                message=message,
                retryable=retryable,
            )
        )
