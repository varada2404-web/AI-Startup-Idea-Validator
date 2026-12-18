"""Execution policies, deadline helpers, and deterministic error classification for LangGraph."""

from __future__ import annotations

import asyncio
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.agents.web_search.agent1_runner import Agent1SearchFailedError
from app.agents.web_search.idea_analyzer import IdeaValidationError, InvalidModelOutputError
from app.agents.web_search.query_planner import (
    InvalidQueryPlanOutputError,
    QueryPlanValidationError,
)
from app.providers.gemini import (
    GeminiAuthError,
    GeminiConfigError,
    GeminiInvalidResponseError,
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from app.providers.groq import (
    GroqAuthError,
    GroqConfigError,
    GroqInvalidResponseError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqUnavailableError,
)
from app.providers.llm.errors import ProviderFailure
from app.providers.llm_budget import LLMConcurrencyCancelledError
from app.providers.llm_router import (
    LLMAllProvidersFailedError,
    LLMInvalidOutputError,
    LLMOutputValidationError,
)
from app.providers.tavily import (
    TavilyAuthError,
    TavilyConfigError,
    TavilyInvalidResponseError,
    TavilyRateLimitError,
    TavilyTimeoutError,
    TavilyUnavailableError,
)

RetryHint = Literal["none", "backoff", "rate_limit_backoff"]


class ErrorCategory(StrEnum):
    """Deterministic classification categories for orchestration failures."""

    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    CONFIG_OR_AUTH = "config_or_auth"
    VALIDATION_OR_SCHEMA = "validation_or_schema"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ErrorClassification:
    """Safe, deterministic error classification without raw exception text."""

    category: ErrorCategory
    safe_code: Literal["timeout", "agent_execution_failed", "cancelled"]
    retryable: bool
    retry_hint: RetryHint = "none"


class GraphExecutionPolicy(BaseModel):
    """Immutable execution policy for the Stage 2B shadow LangGraph orchestrator.

    Supports explicit bounded retries (0 to 2 retries after the initial attempt)
    subject to the overall workflow deadline, synchronous worker timeout safety,
    and provider-level retry coordination. ``agent2_failure_policy`` remains
    fixed to ``'skip_agent3'``.
    """

    model_config = ConfigDict(frozen=True)

    workflow_timeout_seconds: float = Field(default=300.0, gt=0.0, le=3600.0)
    agent1_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)
    agent2_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)
    agent3_timeout_seconds: float = Field(default=90.0, gt=0.0, le=3600.0)
    # Phase 2 strategic agents each execute 1 structured LLM call (Gemini 30s +
    # optional Groq fallback 30s + bounded permit wait/grounding headroom) in
    # parallel, fitting cleanly within remaining workflow_timeout_seconds (300s).
    swot_timeout_seconds: float = Field(default=90.0, gt=0.0, le=3600.0)
    mvp_timeout_seconds: float = Field(default=90.0, gt=0.0, le=3600.0)
    gtm_timeout_seconds: float = Field(default=90.0, gt=0.0, le=3600.0)
    min_node_budget_seconds: float = Field(default=5.0, ge=0.0, le=60.0)

    # Bounded per-agent retries (at most 2 retries after the initial attempt = 3 total attempts).
    # Defaults to 0 so retries are explicit and Stage 1 sequential parity is preserved by default.
    # Phase 2 strategic nodes default to 0 retries (LLMFallbackService already coordinates
    # Gemini->Groq fallback and timed-out asyncio.to_thread workers must not be retried).
    agent1_max_retries: int = Field(default=0, ge=0, le=2)
    agent2_max_retries: int = Field(default=0, ge=0, le=2)
    agent3_max_retries: int = Field(default=0, ge=0, le=2)
    swot_max_retries: int = Field(default=0, ge=0, le=2)
    mvp_max_retries: int = Field(default=0, ge=0, le=2)
    gtm_max_retries: int = Field(default=0, ge=0, le=2)
    retry_initial_backoff_seconds: float = Field(default=1.0, ge=0.0, le=30.0)
    retry_backoff_factor: float = Field(default=2.0, ge=1.0, le=10.0)
    retry_max_backoff_seconds: float = Field(default=6.0, ge=0.0, le=60.0)
    rate_limit_initial_backoff_seconds: float = Field(default=2.0, ge=0.0, le=60.0)
    rate_limit_max_backoff_seconds: float = Field(default=12.0, ge=0.0, le=120.0)
    retry_jitter_ratio: float = Field(default=0.0, ge=0.0, le=0.5)

    # Fixed to skip_agent3 (no continue_degraded mode).
    agent2_failure_policy: Literal["skip_agent3"] = "skip_agent3"

    @model_validator(mode="after")
    def validate_budget_bounds(self) -> GraphExecutionPolicy:
        if self.min_node_budget_seconds > self.workflow_timeout_seconds:
            raise ValueError(
                "min_node_budget_seconds cannot exceed workflow_timeout_seconds."
            )
        if self.retry_initial_backoff_seconds > self.retry_max_backoff_seconds:
            raise ValueError(
                "retry_initial_backoff_seconds cannot exceed retry_max_backoff_seconds."
            )
        if self.rate_limit_initial_backoff_seconds > self.rate_limit_max_backoff_seconds:
            raise ValueError(
                "rate_limit_initial_backoff_seconds cannot exceed rate_limit_max_backoff_seconds."
            )
        return self

    @property
    def retries_enabled(self) -> bool:
        """Return True iff at least one agent has graph-level retries configured."""
        return (
            self.agent1_max_retries > 0
            or self.agent2_max_retries > 0
            or self.agent3_max_retries > 0
            or self.swot_max_retries > 0
            or self.mvp_max_retries > 0
            or self.gtm_max_retries > 0
        )

    def timeout_for_phase2_agent(self, agent: str) -> float:
        """Return configured timeout seconds for a Phase 2 strategic agent."""
        normalized = agent.strip().lower()
        if normalized == "swot_risk":
            return self.swot_timeout_seconds
        if normalized == "mvp_recommendation":
            return self.mvp_timeout_seconds
        if normalized == "gtm_strategy":
            return self.gtm_timeout_seconds
        raise ValueError(f"Unsupported Phase 2 strategic agent for timeout policy: {agent!r}.")

    def max_retries_for_phase2_agent(self, agent: str) -> int:
        """Return configured graph-level max retries for a Phase 2 strategic agent."""
        normalized = agent.strip().lower()
        if normalized == "swot_risk":
            return self.swot_max_retries
        if normalized == "mvp_recommendation":
            return self.mvp_max_retries
        if normalized == "gtm_strategy":
            return self.gtm_max_retries
        raise ValueError(f"Unsupported Phase 2 strategic agent for retry policy: {agent!r}.")


DEFAULT_EXECUTION_POLICY = GraphExecutionPolicy()
DEMO_EXECUTION_POLICY = GraphExecutionPolicy(
    agent1_max_retries=0,
    agent2_max_retries=0,
    agent3_max_retries=0,
)
# LIVE policy enables only Agent 1's single bounded retry (sync Tavily has 0 provider retries).
# Agent 2 catches provider failures internally into schemas, and Agent 3 retries remain 0
# while async Tavily provider-level retries (tavily_max_retries) are enabled.
LIVE_EXECUTION_POLICY = GraphExecutionPolicy(
    agent1_max_retries=1,
    agent2_max_retries=0,
    agent3_max_retries=0,
)
BOUNDED_RETRY_EXECUTION_POLICY = LIVE_EXECUTION_POLICY


class PolicyConfigLike(Protocol):
    """Minimal structural config interface to avoid circular imports with app.config."""

    mode: str
    tavily_max_retries: int


def validate_policy_for_config(
    policy: GraphExecutionPolicy,
    config: PolicyConfigLike,
) -> GraphExecutionPolicy:
    """Validate that an execution policy is safe for the given application configuration.

    Rejects unsafe LIVE configurations where Agent 3 graph retries are enabled
    alongside async Tavily provider retries (which would multiply external calls).
    """
    mode = str(getattr(config, "mode", "")).strip().lower()
    if mode not in {"demo", "live"}:
        raise ValueError(f"Unsupported application mode for execution policy: {mode!r}.")

    raw_tavily_retries = getattr(config, "tavily_max_retries", 0)
    if (
        isinstance(raw_tavily_retries, bool)
        or not isinstance(raw_tavily_retries, int)
        or raw_tavily_retries < 0
    ):
        raise ValueError("config.tavily_max_retries must be a non-negative integer.")

    if mode == "live" and policy.agent3_max_retries > 0 and raw_tavily_retries > 0:
        raise ValueError(
            "Unsafe LIVE execution policy: agent3_max_retries cannot be greater than 0 "
            "while tavily_max_retries > 0 (would multiply async Tavily provider retries)."
        )
    return policy


def policy_for_config(
    config: PolicyConfigLike,
    *,
    enable_live_retries: bool = False,
    policy_override: GraphExecutionPolicy | None = None,
) -> GraphExecutionPolicy:
    """Select and validate a safe GraphExecutionPolicy for DEMO or LIVE configuration.

    - DEMO always selects DEMO_EXECUTION_POLICY (0 / 0 / 0 retries) unless a
      validated policy_override is explicitly supplied.
    - LIVE selects DEFAULT_EXECUTION_POLICY (0 / 0 / 0 retries) by default, and
      selects LIVE_EXECUTION_POLICY (1 / 0 / 0 retries) only when
      ``enable_live_retries=True``.
    - Rejects any LIVE configuration where ``agent3_max_retries > 0`` while
      ``config.tavily_max_retries > 0``.
    """
    mode = str(getattr(config, "mode", "")).strip().lower()
    if mode not in {"demo", "live"}:
        raise ValueError(f"Unsupported application mode for execution policy: {mode!r}.")

    if policy_override is not None:
        return validate_policy_for_config(policy_override, config)

    if mode == "demo":
        return validate_policy_for_config(DEMO_EXECUTION_POLICY, config)

    selected = LIVE_EXECUTION_POLICY if enable_live_retries else DEFAULT_EXECUTION_POLICY
    return validate_policy_for_config(selected, config)

_TIMEOUT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TimeoutError,
    httpx.TimeoutException,
    GeminiTimeoutError,
    GroqTimeoutError,
    TavilyTimeoutError,
)

# Checked before _PROVIDER_UNAVAILABLE_EXCEPTIONS because GeminiRateLimitError
# subclasses GeminiUnavailableError.
_RATE_LIMIT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    GeminiRateLimitError,
    GroqRateLimitError,
    TavilyRateLimitError,
)

# Narrow transient provider/network exceptions only — never generic OSError.
_PROVIDER_UNAVAILABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    GeminiUnavailableError,
    GroqUnavailableError,
    TavilyUnavailableError,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
    ConnectionError,
)

_CONFIG_OR_AUTH_EXCEPTIONS: tuple[type[BaseException], ...] = (
    GeminiAuthError,
    GeminiConfigError,
    GroqConfigError,
    GroqAuthError,
    TavilyConfigError,
    TavilyAuthError,
)

_VALIDATION_OR_SCHEMA_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ValidationError,
    IdeaValidationError,
    InvalidModelOutputError,
    QueryPlanValidationError,
    InvalidQueryPlanOutputError,
    LLMInvalidOutputError,
    LLMOutputValidationError,
    GeminiInvalidResponseError,
    GroqInvalidResponseError,
    TavilyInvalidResponseError,
    TypeError,
    ValueError,
)

_PROVIDER_FAILURE_CONFIG_AUTH_CODES = frozenset(
    {
        "authentication_failed",
        "configuration_error",
        "sdk_unavailable",
        "sdk_incompatible",
        "client_initialization_failed",
    }
)
_PROVIDER_FAILURE_UNAVAILABLE_CODES = frozenset(
    {
        "provider_unavailable",
        "network_error",
    }
)
_PROVIDER_FAILURE_VALIDATION_CODES = frozenset(
    {
        "malformed_response",
        "request_rejected",
        "response_too_large",
        "schema_validation_failed",
    }
)


def classify_exception(exc: BaseException) -> ErrorClassification:
    """Deterministically classify an exception without exposing raw messages or secrets."""
    if isinstance(exc, (asyncio.CancelledError, LLMConcurrencyCancelledError)):
        return ErrorClassification(
            category=ErrorCategory.CANCELLED,
            safe_code="cancelled",
            retryable=False,
            retry_hint="none",
        )

    if isinstance(exc, _TIMEOUT_EXCEPTIONS):
        return ErrorClassification(
            category=ErrorCategory.TIMEOUT,
            safe_code="timeout",
            retryable=True,
            retry_hint="backoff",
        )

    if isinstance(exc, ProviderFailure):
        return _classify_provider_failure(exc)

    if isinstance(exc, LLMAllProvidersFailedError):
        return _classify_llm_all_failed(exc)

    if isinstance(exc, Agent1SearchFailedError):
        return _classify_agent1_search_failed(exc)

    if isinstance(exc, _CONFIG_OR_AUTH_EXCEPTIONS):
        return ErrorClassification(
            category=ErrorCategory.CONFIG_OR_AUTH,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )

    if isinstance(exc, _RATE_LIMIT_EXCEPTIONS):
        return ErrorClassification(
            category=ErrorCategory.RATE_LIMIT,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="rate_limit_backoff",
        )

    if isinstance(exc, _PROVIDER_UNAVAILABLE_EXCEPTIONS):
        return ErrorClassification(
            category=ErrorCategory.PROVIDER_UNAVAILABLE,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="backoff",
        )

    if isinstance(exc, _VALIDATION_OR_SCHEMA_EXCEPTIONS):
        return ErrorClassification(
            category=ErrorCategory.VALIDATION_OR_SCHEMA,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )

    return ErrorClassification(
        category=ErrorCategory.UNKNOWN,
        safe_code="agent_execution_failed",
        retryable=False,
        retry_hint="none",
    )


def _classify_provider_failure(exc: ProviderFailure) -> ErrorClassification:
    code = exc.error.code
    if code == "timeout":
        retryable = bool(exc.error.retryable)
        return ErrorClassification(
            category=ErrorCategory.TIMEOUT,
            safe_code="timeout",
            retryable=retryable,
            retry_hint="backoff" if retryable else "none",
        )
    if code in _PROVIDER_FAILURE_CONFIG_AUTH_CODES:
        return ErrorClassification(
            category=ErrorCategory.CONFIG_OR_AUTH,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    if code in _PROVIDER_FAILURE_VALIDATION_CODES:
        return ErrorClassification(
            category=ErrorCategory.VALIDATION_OR_SCHEMA,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    if code == "rate_limited" and exc.error.retryable:
        return ErrorClassification(
            category=ErrorCategory.RATE_LIMIT,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="rate_limit_backoff",
        )
    if code in _PROVIDER_FAILURE_UNAVAILABLE_CODES and exc.error.retryable:
        return ErrorClassification(
            category=ErrorCategory.PROVIDER_UNAVAILABLE,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="backoff",
        )
    return ErrorClassification(
        category=ErrorCategory.UNKNOWN,
        safe_code="agent_execution_failed",
        retryable=False,
        retry_hint="none",
    )


def _classify_llm_all_failed(exc: LLMAllProvidersFailedError) -> ErrorClassification:
    """Classify a multi-provider LLM failure strictly from per-attempt evidence.

    Empty attempt collections always classify conservatively as non-retryable
    UNKNOWN regardless of http_status. When attempts are present, individual
    attempt error types take precedence over the combined HTTP status (for
    example, primary Gemini rate_limit/timeout + fallback Groq invalid_output
    produces http_status=502, which must preserve the transient classification).
    """
    error_types = [
        str(attempt.get("error_type", ""))
        for attempt in exc.attempts
        if isinstance(attempt, dict) and attempt.get("error_type")
    ]
    if not error_types:
        return ErrorClassification(
            category=ErrorCategory.UNKNOWN,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    if all(et == "timeout" for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.TIMEOUT,
            safe_code="timeout",
            retryable=True,
            retry_hint="backoff",
        )
    if "rate_limit" in error_types:
        return ErrorClassification(
            category=ErrorCategory.RATE_LIMIT,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="rate_limit_backoff",
        )
    if any(et in {"timeout", "unavailable"} for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.PROVIDER_UNAVAILABLE,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="backoff",
        )
    if all(et in {"config_error", "auth_error"} for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.CONFIG_OR_AUTH,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    if all(et in {"invalid_output", "validation_error"} for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.VALIDATION_OR_SCHEMA,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    return ErrorClassification(
        category=ErrorCategory.UNKNOWN,
        safe_code="agent_execution_failed",
        retryable=False,
        retry_hint="none",
    )


def _classify_agent1_search_failed(exc: Agent1SearchFailedError) -> ErrorClassification:
    """Classify a total Agent 1 search failure strictly from query-error evidence.

    Empty error lists always classify conservatively as non-retryable UNKNOWN
    regardless of http_status, and recorded query error types take precedence
    over conflicting HTTP status codes.
    """
    error_types = [
        str(err.error_type)
        for err in exc.errors
        if getattr(err, "error_type", None)
    ]
    if not error_types:
        return ErrorClassification(
            category=ErrorCategory.UNKNOWN,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    if all(et == "timeout" for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.TIMEOUT,
            safe_code="timeout",
            retryable=True,
            retry_hint="backoff",
        )
    if "rate_limit" in error_types:
        return ErrorClassification(
            category=ErrorCategory.RATE_LIMIT,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="rate_limit_backoff",
        )
    if any(et in {"timeout", "unavailable"} for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.PROVIDER_UNAVAILABLE,
            safe_code="agent_execution_failed",
            retryable=True,
            retry_hint="backoff",
        )
    if all(et in {"config_error", "auth_error"} for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.CONFIG_OR_AUTH,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    if all(et == "invalid_response" for et in error_types):
        return ErrorClassification(
            category=ErrorCategory.VALIDATION_OR_SCHEMA,
            safe_code="agent_execution_failed",
            retryable=False,
            retry_hint="none",
        )
    return ErrorClassification(
        category=ErrorCategory.UNKNOWN,
        safe_code="agent_execution_failed",
        retryable=False,
        retry_hint="none",
    )


def is_valid_monotonic(value: object) -> bool:
    """Return True iff value is a finite int or float (rejecting bool, NaN, inf, non-numbers)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def remaining_budget_seconds(
    deadline_monotonic: float,
    *,
    now: float | None = None,
) -> float:
    """Return non-negative finite remaining workflow seconds against a monotonic deadline.

    Invalid or non-finite deadline/clock inputs fail closed by returning 0.0
    and are never interpreted as unlimited remaining budget.
    """
    if not is_valid_monotonic(deadline_monotonic):
        return 0.0
    current = time.monotonic() if now is None else now
    if not is_valid_monotonic(current):
        return 0.0
    remaining = float(deadline_monotonic) - float(current)
    if not math.isfinite(remaining) or remaining <= 0.0:
        return 0.0
    return remaining


def effective_node_timeout(
    configured_timeout_seconds: float,
    deadline_monotonic: float,
    *,
    min_budget_seconds: float,
    now: float | None = None,
) -> float | None:
    """Bound a node timeout by remaining workflow budget, or return None if exhausted."""
    if not is_valid_monotonic(configured_timeout_seconds) or configured_timeout_seconds <= 0.0:
        return None
    if not is_valid_monotonic(min_budget_seconds) or min_budget_seconds < 0.0:
        return None
    remaining = remaining_budget_seconds(deadline_monotonic, now=now)
    if remaining <= 0.0 or remaining < float(min_budget_seconds):
        return None
    return min(float(configured_timeout_seconds), remaining)


def phase2_node_timeout(
    policy: GraphExecutionPolicy,
    agent: str,
    deadline_monotonic: float,
    *,
    now: float | None = None,
) -> float | None:
    """Bound a Phase 2 strategic node's timeout by the remaining workflow deadline."""
    return effective_node_timeout(
        policy.timeout_for_phase2_agent(agent),
        deadline_monotonic,
        min_budget_seconds=policy.min_node_budget_seconds,
        now=now,
    )


@dataclass(frozen=True)
class RetryDecision:
    """Explicit graph-level retry decision with reason and bounded backoff duration."""

    should_retry: bool
    reason: str
    backoff_seconds: float = 0.0


def provider_already_retried(exc: BaseException) -> bool:
    """Return True when retrying at graph level would multiply existing provider retries.

    Disabled paths to avoid multiplying provider-level retries:
    - LLMAllProvidersFailedError: LLMFallbackService already ran Gemini primary
      plus Groq fallback (where Groq SDK defaults to max_retries=2, up to 3 attempts).
    - GroqTimeoutError / GroqRateLimitError / GroqUnavailableError: Groq SDK
      defaults to max_retries=2 (up to 3 HTTP attempts per call).
    - ProviderFailure(provider="tavily"): async TavilyProvider already runs its
      own bounded retry loop (tavily_max_retries, default 1, up to 2) with
      Retry-After backoff.
    """
    if isinstance(exc, LLMAllProvidersFailedError):
        return True
    if isinstance(exc, (GroqTimeoutError, GroqRateLimitError, GroqUnavailableError)):
        return True
    if isinstance(exc, ProviderFailure) and exc.error.provider == "tavily":
        return True
    return False


def compute_backoff_seconds(
    *,
    retry_index: int,
    retry_hint: RetryHint,
    policy: GraphExecutionPolicy,
    jitter_fn: Callable[[], float] | None = None,
) -> float:
    """Compute deterministic/injectable exponential backoff capped by policy maximums.

    Formula:
        base_delay = min(max_delay, initial_delay * (backoff_factor ** retry_index))
        jitter = base_delay * retry_jitter_ratio * clamp(unit, 0.0, 1.0)
        delay = min(max_delay, base_delay + jitter)

    Uses ``rate_limit_initial_backoff_seconds`` / ``rate_limit_max_backoff_seconds``
    for ``rate_limit_backoff`` and ``retry_initial_backoff_seconds`` /
    ``retry_max_backoff_seconds`` for standard ``backoff``.
    """
    if retry_index < 0:
        raise ValueError("retry_index must be non-negative.")

    if retry_hint == "rate_limit_backoff":
        initial_delay = policy.rate_limit_initial_backoff_seconds
        max_delay = policy.rate_limit_max_backoff_seconds
    else:
        initial_delay = policy.retry_initial_backoff_seconds
        max_delay = policy.retry_max_backoff_seconds

    exponent = policy.retry_backoff_factor**retry_index
    raw_delay = initial_delay * exponent
    if not math.isfinite(raw_delay) or raw_delay < 0.0:
        base_delay = max_delay
    else:
        base_delay = min(max_delay, raw_delay)

    if policy.retry_jitter_ratio <= 0.0 or base_delay <= 0.0:
        return base_delay

    raw_unit = random.random() if jitter_fn is None else jitter_fn()
    if not is_valid_monotonic(raw_unit):
        unit = 0.0
    else:
        unit = min(1.0, max(0.0, float(raw_unit)))
    jitter = base_delay * policy.retry_jitter_ratio * unit
    total = base_delay + jitter
    if not math.isfinite(total):
        return max_delay
    return min(max_delay, total)


def evaluate_retry_eligibility(
    exc: BaseException,
    classification: ErrorClassification,
    *,
    is_sync_node: bool,
    sync_worker_may_be_running: bool,
    retries_used: int,
    max_retries: int,
    policy: GraphExecutionPolicy,
    deadline_monotonic: float,
    now: float,
    jitter_fn: Callable[[], float] | None = None,
) -> RetryDecision:
    """Decide whether a failed node attempt may be retried safely within budget."""
    if classification.category == ErrorCategory.CANCELLED:
        return RetryDecision(should_retry=False, reason="cancelled")

    if max_retries <= 0:
        return RetryDecision(should_retry=False, reason="retries_disabled")

    if retries_used >= max_retries:
        return RetryDecision(should_retry=False, reason="max_retries_exhausted")

    # Critical synchronous safety rule: never retry Agent 1 / Agent 2 if a
    # timed-out asyncio.to_thread worker may still be running in the background.
    if is_sync_node and sync_worker_may_be_running:
        return RetryDecision(should_retry=False, reason="sync_worker_timeout_unsafe")

    if not classification.retryable or classification.retry_hint == "none":
        return RetryDecision(
            should_retry=False,
            reason=f"non_retryable_{classification.category.value}",
        )

    if provider_already_retried(exc):
        return RetryDecision(should_retry=False, reason="provider_already_retried")

    remaining = remaining_budget_seconds(deadline_monotonic, now=now)
    if remaining <= 0.0:
        return RetryDecision(should_retry=False, reason="workflow_deadline_exhausted")

    backoff_seconds = compute_backoff_seconds(
        retry_index=retries_used,
        retry_hint=classification.retry_hint,
        policy=policy,
        jitter_fn=jitter_fn,
    )
    if backoff_seconds >= remaining:
        return RetryDecision(should_retry=False, reason="insufficient_budget_for_backoff")

    remaining_after_backoff = remaining - backoff_seconds
    if remaining_after_backoff <= 0.0 or remaining_after_backoff < policy.min_node_budget_seconds:
        return RetryDecision(should_retry=False, reason="insufficient_budget_for_next_attempt")

    return RetryDecision(
        should_retry=True,
        reason=f"{classification.category.value}:{classification.retry_hint}",
        backoff_seconds=backoff_seconds,
    )
