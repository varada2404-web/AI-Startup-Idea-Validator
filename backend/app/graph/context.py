"""Deterministic shared input-context preparation for research-agent decoupling.

Normalization and Attribution Rules
-----------------------------------
`prepare_shared_input_context()` transforms a validated `StartupSubmission` into
a `SharedInputContext` using strictly deterministic, LLM-free normalization:

- `normalized_idea`: user-supplied `submission.idea` with consecutive internal
  whitespace collapsed to single spaces and outer whitespace stripped.
  Source: `"user"`. Original `submission.idea` is preserved separately unchanged.
- `target_geography`: user-supplied `submission.target_geography` with internal
  whitespace collapsed and outer whitespace stripped. No geographic aliasing,
  expansion, or guessing is performed. Source: `"user"`.
- `target_customer`: user-supplied `submission.target_customer` with internal
  whitespace collapsed when present, or `None` when omitted or blank. Missing
  customer input is never an error and never replaced with an assumed persona.
  Source: `"user"` when supplied; unknown (`None`) when omitted.
- `problem_statement`: always `None` (unknown; never sliced or inferred from
  free-form idea text without an explicit user field).
- `industry_hypothesis`: always `None` (unknown; never fabricated).
- `business_model_hypothesis`: always `None` (unknown; never fabricated).
- `context_source`: `"user"`.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Awaitable, Callable

from app.agents.orchestrator.schemas import StartupSubmission
from app.graph.contracts import SharedInputContext
from app.graph.policies import DEFAULT_EXECUTION_POLICY, GraphExecutionPolicy, is_valid_monotonic
from app.graph.state import OrchestrationGraphState

NODE_PREPARE_CONTEXT = "prepare_context"

Clock = Callable[[], float]
GraphNode = Callable[[OrchestrationGraphState], Awaitable[OrchestrationGraphState]]

_WHITESPACE_RE = re.compile(r"\s+")


def _collapse_whitespace(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip()


def _collapse_optional_whitespace(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = _collapse_whitespace(value)
    return cleaned or None


def _safe_elapsed_ms(started: object, ended: object) -> int:
    if not is_valid_monotonic(started) or not is_valid_monotonic(ended):
        return 0
    delta = float(ended) - float(started)
    if not math.isfinite(delta) or delta <= 0.0:
        return 0
    elapsed = delta * 1000.0
    if not math.isfinite(elapsed):
        return 0
    return max(0, round(elapsed))


def prepare_shared_input_context(
    submission: StartupSubmission | dict[str, object],
) -> SharedInputContext:
    """Deterministically build `SharedInputContext` from user submission fields only.

    - Never calls an LLM or external provider.
    - Never mutates or overwrites the original `StartupSubmission`.
    - Leaves unknown fields (`problem_statement`, `industry_hypothesis`,
      `business_model_hypothesis`, and omitted `target_customer`) as `None`.
    """
    original = (
        submission
        if isinstance(submission, StartupSubmission)
        else StartupSubmission.model_validate(submission)
    )
    return SharedInputContext(
        normalized_idea=_collapse_whitespace(original.idea),
        problem_statement=None,
        target_geography=_collapse_whitespace(original.target_geography),
        target_customer=_collapse_optional_whitespace(original.target_customer),
        industry_hypothesis=None,
        business_model_hypothesis=None,
        context_source="user",
    )


def make_prepare_context_node(
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
) -> GraphNode:
    """Create the single-owner context preparation node preceding Phase 1 fan-out.

    Populates `shared_context` deterministically and ensures `submission` and
    the monotonic workflow deadline are initialized once before parallel
    research branches start so sibling branches remain strictly read-only on
    workflow-level fields.
    """
    active_policy = policy or DEFAULT_EXECUTION_POLICY

    async def prepare_context(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        raw_submission = state.get("submission")
        submission_missing = not isinstance(raw_submission, StartupSubmission)
        if isinstance(raw_submission, StartupSubmission):
            submission = raw_submission
        else:
            payload: dict[str, object] = {
                "idea": state["idea"],
                "target_geography": state["target_geography"],
                "target_customer": state.get("target_customer"),
            }
            if "run_id" in state:
                payload["run_id"] = state["run_id"]
            submission = StartupSubmission.model_validate(payload)

        shared_context = prepare_shared_input_context(submission)
        update: OrchestrationGraphState = {
            "shared_context": shared_context,
            "node_timings_ms": {
                NODE_PREPARE_CONTEXT: _safe_elapsed_ms(started, clock()),
            },
        }
        if submission_missing:
            update["submission"] = submission

        # Initialize workflow deadline once before Phase 1 fan-out if caller
        # invoked the graph directly without create_initial_state() or passed
        # an invalid deadline value.
        if not is_valid_monotonic(state.get("workflow_deadline_monotonic")):
            if is_valid_monotonic(started):
                started_val = float(started)
                deadline_val = started_val + active_policy.workflow_timeout_seconds
                if math.isfinite(deadline_val):
                    update["workflow_started_monotonic"] = started_val
                    update["workflow_deadline_monotonic"] = deadline_val

        return update

    return prepare_context


prepare_context_node = make_prepare_context_node()

__all__ = [
    "NODE_PREPARE_CONTEXT",
    "make_prepare_context_node",
    "prepare_context_node",
    "prepare_shared_input_context",
]
