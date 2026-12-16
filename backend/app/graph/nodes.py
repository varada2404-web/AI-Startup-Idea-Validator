"""LangGraph node adapters wrapping the existing Agent 1, Agent 2, and Agent 3 interfaces."""

from __future__ import annotations

import asyncio
import copy
import inspect
import math
import threading
import time
from collections.abc import Awaitable, Callable

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent
from app.agents.market_analysis.agent import MarketAnalysisAgent
from app.agents.market_analysis.schemas import MarketAnalysisRequest, MarketAnalysisStatus
from app.agents.orchestrator.runner import SequentialAgentOrchestrator
from app.agents.orchestrator.schemas import (
    AgentName,
    AgentResult,
    AgentStatus,
    OrchestrationResponse,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.web_search.agent1_runner import Agent1Runner
from app.graph.aggregator import aggregate_research_outputs
from app.graph.context import prepare_shared_input_context
from app.graph.contracts import SharedInputContext
from app.graph.policies import (
    DEFAULT_EXECUTION_POLICY,
    GraphExecutionPolicy,
    classify_exception,
    effective_node_timeout,
    evaluate_retry_eligibility,
    is_valid_monotonic,
    remaining_budget_seconds,
)
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_AGGREGATE,
    NODE_RESEARCH_JOIN,
)
from app.graph.state import (
    Agent3ContextMode,
    OrchestrationGraphState,
)
from app.schemas.agent1 import Agent1RunResponse
from app.schemas.idea import StartupIdeaInput

GraphNode = Callable[[OrchestrationGraphState], Awaitable[OrchestrationGraphState]]
Clock = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]
JitterFn = Callable[[], float]


def _is_valid_monotonic(value: object) -> bool:
    return is_valid_monotonic(value)


def _supports_explicit_kwarg(fn: object, name: str) -> bool:
    """Return True iff callable explicitly declares a named keyword parameter."""
    if not callable(fn):
        return False
    try:
        param = inspect.signature(fn).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _supports_kwarg_or_var_keyword(fn: object, name: str) -> bool:
    """Return True if callable accepts a keyword argument explicitly or via **kwargs."""
    if _supports_explicit_kwarg(fn, name):
        return True
    if not callable(fn):
        return False
    try:
        return any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in inspect.signature(fn).parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _resolve_shared_context(
    state: OrchestrationGraphState,
    submission: StartupSubmission,
) -> SharedInputContext:
    """Return SharedInputContext from state or deterministically prepare it read-only."""
    existing = state.get("shared_context")
    if isinstance(existing, SharedInputContext):
        return existing
    return prepare_shared_input_context(submission)


def _resolve_submission(state: OrchestrationGraphState) -> StartupSubmission:
    """Return the validated StartupSubmission stored in state."""
    submission = state.get("submission")
    if isinstance(submission, StartupSubmission):
        return submission
    payload: dict[str, object] = {
        "idea": state["idea"],
        "target_geography": state["target_geography"],
        "target_customer": state.get("target_customer"),
    }
    if "run_id" in state:
        payload["run_id"] = state["run_id"]
    return StartupSubmission.model_validate(payload)


def _resolve_deadline(
    state: OrchestrationGraphState,
    policy: GraphExecutionPolicy,
    now: float,
) -> tuple[float, float, bool]:
    """Return (workflow_started, workflow_deadline, initialized_now).

    Rejects booleans, non-numeric values, NaN, and +/-infinity. Initializes
    the deadline at most once when a graph is invoked directly without
    create_initial_state() or with an invalid deadline in state. If `now`
    itself is invalid or overflows to infinity, does not persist a non-finite
    deadline so downstream budget checks fail closed.
    """
    raw_deadline = state.get("workflow_deadline_monotonic")
    raw_started = state.get("workflow_started_monotonic")
    if _is_valid_monotonic(raw_deadline):
        started = (
            float(raw_started)
            if _is_valid_monotonic(raw_started)
            else (float(now) if _is_valid_monotonic(now) else 0.0)
        )
        return started, float(raw_deadline), False
    if not _is_valid_monotonic(now):
        return 0.0, float("nan"), False
    started_val = float(now)
    deadline_val = started_val + policy.workflow_timeout_seconds
    if not math.isfinite(deadline_val):
        return 0.0, float("nan"), False
    return started_val, deadline_val, True


def _deadline_update(
    workflow_started: float,
    deadline: float,
    initialized_now: bool,
) -> OrchestrationGraphState:
    if not initialized_now:
        return {}
    return {
        "workflow_started_monotonic": workflow_started,
        "workflow_deadline_monotonic": deadline,
    }


def _elapsed_ms(started: object, ended: object) -> int:
    """Return non-negative finite elapsed milliseconds, or 0 for invalid clock readings."""
    if not _is_valid_monotonic(started) or not _is_valid_monotonic(ended):
        return 0
    delta = float(ended) - float(started)
    if not math.isfinite(delta) or delta <= 0.0:
        return 0
    elapsed = delta * 1000.0
    if not math.isfinite(elapsed):
        return 0
    return max(0, round(elapsed))


def _build_retry_record(
    *,
    attempts: int,
    retries: int,
    retry_reasons: list[str],
    backoff_durations_seconds: list[float],
    retry_stop_reason: str | None,
) -> dict[str, object]:
    return {
        "attempts": attempts,
        "retries": retries,
        "retry_reasons": list(retry_reasons),
        "backoff_durations_seconds": list(backoff_durations_seconds),
        "retry_stop_reason": retry_stop_reason,
    }


def _metadata_delta(
    policy: GraphExecutionPolicy,
    *,
    agent_retry_node: str,
    agent_retry_record: dict[str, object],
    budget_exhausted_at: str | None = None,
) -> dict[str, object]:
    """Build a minimal single-agent delta for `execution_metadata` reducer merging."""
    delta: dict[str, object] = {
        "workflow_timeout_seconds": policy.workflow_timeout_seconds,
        "agent2_failure_policy": policy.agent2_failure_policy,
        "retries_enabled": policy.retries_enabled,
        "agent_retries": {
            agent_retry_node: copy.deepcopy(agent_retry_record),
        },
    }
    if budget_exhausted_at is not None:
        delta["budget_exhausted_at"] = budget_exhausted_at
    return delta


def _node_observability_update(
    node_name: str,
    policy: GraphExecutionPolicy,
    *,
    elapsed_ms: int,
    attempts: int,
    retry_record: dict[str, object],
    budget_exhausted: bool = False,
) -> OrchestrationGraphState:
    """Build parallel-safe delta updates for shared observability metadata channels."""
    update: OrchestrationGraphState = {
        "node_timings_ms": {node_name: elapsed_ms},
        "node_attempts": {node_name: attempts},
        "node_retries": {node_name: copy.deepcopy(retry_record)},
        "execution_metadata": _metadata_delta(
            policy,
            agent_retry_node=node_name,
            agent_retry_record=retry_record,
            budget_exhausted_at=node_name if budget_exhausted else None,
        ),
    }
    if budget_exhausted:
        update["budget_exhausted_nodes"] = [node_name]
    return update


def _failed_result_for_exception(agent: AgentName, exc: BaseException) -> AgentResult:
    classification = classify_exception(exc)
    return AgentResult(
        status=AgentStatus.FAILED,
        errors=[SequentialAgentOrchestrator._safe_error(agent, classification.safe_code)],
    )


def _budget_exhausted_result(agent: AgentName) -> AgentResult:
    return AgentResult(
        status=AgentStatus.FAILED,
        errors=[SequentialAgentOrchestrator._safe_error(agent, "timeout")],
    )


async def _sleep_bounded_by_deadline(
    backoff_seconds: float,
    deadline: float,
    *,
    min_budget_seconds: float,
    clock: Clock,
    sleep: SleepFn,
) -> bool:
    """Sleep for backoff_seconds bounded by (remaining_budget - min_budget_seconds).

    Returns True when sleep finished leaving sufficient budget for the next
    attempt, or False when remaining budget is insufficient before or during
    sleep. Propagates asyncio.CancelledError immediately.
    """
    remaining = remaining_budget_seconds(deadline, now=clock())
    if not is_valid_monotonic(min_budget_seconds) or min_budget_seconds < 0.0:
        return False
    max_sleep_budget = remaining - float(min_budget_seconds)
    if (
        max_sleep_budget <= 0.0
        or backoff_seconds >= remaining
        or backoff_seconds > max_sleep_budget
    ):
        return False
    if backoff_seconds <= 0.0:
        return True
    try:
        async with asyncio.timeout(max_sleep_budget):
            await sleep(backoff_seconds)
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        return False
    return True


def make_agent1_node(
    agent1_runner: Agent1Runner,
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
    sleep: SleepFn = asyncio.sleep,
    jitter_fn: JitterFn | None = None,
) -> GraphNode:
    """Create the async graph node adapter for synchronous Agent 1 execution."""
    active_policy = policy or DEFAULT_EXECUTION_POLICY

    async def agent1_node(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        submission = _resolve_submission(state)
        submission_fields: OrchestrationGraphState = (
            {}
            if isinstance(state.get("submission"), StartupSubmission)
            else {"submission": submission}
        )
        wf_started, deadline, initialized_now = _resolve_deadline(state, active_policy, started)
        deadline_fields = _deadline_update(wf_started, deadline, initialized_now)
        node_timeout = effective_node_timeout(
            active_policy.agent1_timeout_seconds,
            deadline,
            min_budget_seconds=active_policy.min_node_budget_seconds,
            now=started,
        )
        if node_timeout is None:
            failed = _budget_exhausted_result(AgentName.AGENT1)
            return {
                **deadline_fields,
                **submission_fields,
                "agent1_status": failed.status,
                "agent1_output": None,
                "agent1_errors": failed.errors,
                "agent1_attempts": 0,
                **_node_observability_update(
                    NODE_AGENT1,
                    active_policy,
                    elapsed_ms=0,
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="workflow_deadline_exhausted",
                    ),
                    budget_exhausted=True,
                ),
            }

        try:
            a1_input = StartupIdeaInput(
                idea=submission.idea,
                target_geography=submission.target_geography,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed = _failed_result_for_exception(AgentName.AGENT1, exc)
            return {
                **deadline_fields,
                **submission_fields,
                "agent1_status": failed.status,
                "agent1_output": None,
                "agent1_errors": failed.errors,
                "agent1_attempts": 0,
                **_node_observability_update(
                    NODE_AGENT1,
                    active_policy,
                    elapsed_ms=_elapsed_ms(started, clock()),
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="pre_execution_error",
                    ),
                ),
            }

        attempts = 0
        retries = 0
        retry_reasons: list[str] = []
        backoff_durations: list[float] = []

        while True:
            if attempts > 0:
                node_timeout = effective_node_timeout(
                    active_policy.agent1_timeout_seconds,
                    deadline,
                    min_budget_seconds=active_policy.min_node_budget_seconds,
                    now=clock(),
                )
                if node_timeout is None:
                    failed = _budget_exhausted_result(AgentName.AGENT1)
                    return {
                        **deadline_fields,
                        **submission_fields,
                        "agent1_status": failed.status,
                        "agent1_output": None,
                        "agent1_errors": failed.errors,
                        "agent1_attempts": attempts,
                        **_node_observability_update(
                            NODE_AGENT1,
                            active_policy,
                            elapsed_ms=_elapsed_ms(started, clock()),
                            attempts=attempts,
                            retry_record=_build_retry_record(
                                attempts=attempts,
                                retries=retries,
                                retry_reasons=retry_reasons,
                                backoff_durations_seconds=backoff_durations,
                                retry_stop_reason="deadline_exhausted_during_backoff",
                            ),
                            budget_exhausted=True,
                        ),
                    }
                retries += 1

            attempts += 1
            worker_completed = threading.Event()
            stop_event = threading.Event()
            runner_accepts_stop_event = _supports_explicit_kwarg(
                agent1_runner.run, "stop_event"
            )

            def _invoke_agent1() -> Agent1RunResponse:
                try:
                    if runner_accepts_stop_event:
                        return agent1_runner.run(a1_input, stop_event=stop_event)
                    return agent1_runner.run(a1_input)
                finally:
                    worker_completed.set()

            timed_out = False
            try:
                # Note: asyncio.timeout unblocks the awaiting coroutine on expiration,
                # but Python cannot forcibly kill a running synchronous worker thread.
                # Setting stop_event cooperatively prevents queued searches from starting.
                async with asyncio.timeout(node_timeout) as timeout_cm:
                    a1_output = await asyncio.to_thread(_invoke_agent1)
            except asyncio.CancelledError:
                stop_event.set()
                raise
            except TimeoutError as exc:
                timed_out = timeout_cm.expired()
                if timed_out:
                    stop_event.set()
                last_exc: Exception = exc
            except Exception as exc:
                last_exc = exc
            else:
                break

            classification = classify_exception(last_exc)
            sync_worker_may_be_running = timed_out or not worker_completed.is_set()
            decision = evaluate_retry_eligibility(
                last_exc,
                classification,
                is_sync_node=True,
                sync_worker_may_be_running=sync_worker_may_be_running,
                retries_used=retries,
                max_retries=active_policy.agent1_max_retries,
                policy=active_policy,
                deadline_monotonic=deadline,
                now=clock(),
                jitter_fn=jitter_fn,
            )
            if not decision.should_retry:
                failed = _failed_result_for_exception(AgentName.AGENT1, last_exc)
                return {
                    **deadline_fields,
                    **submission_fields,
                    "agent1_status": failed.status,
                    "agent1_output": None,
                    "agent1_errors": failed.errors,
                    "agent1_attempts": attempts,
                    **_node_observability_update(
                        NODE_AGENT1,
                        active_policy,
                        elapsed_ms=_elapsed_ms(started, clock()),
                        attempts=attempts,
                        retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason=decision.reason,
                        ),
                    ),
                }

            retry_reasons.append(decision.reason)
            backoff_durations.append(decision.backoff_seconds)
            slept = await _sleep_bounded_by_deadline(
                decision.backoff_seconds,
                deadline,
                min_budget_seconds=active_policy.min_node_budget_seconds,
                clock=clock,
                sleep=sleep,
            )
            if not slept:
                failed = _budget_exhausted_result(AgentName.AGENT1)
                return {
                    **deadline_fields,
                    **submission_fields,
                    "agent1_status": failed.status,
                    "agent1_output": None,
                    "agent1_errors": failed.errors,
                    "agent1_attempts": attempts,
                    **_node_observability_update(
                        NODE_AGENT1,
                        active_policy,
                        elapsed_ms=_elapsed_ms(started, clock()),
                        attempts=attempts,
                        retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason="deadline_exhausted_during_backoff",
                        ),
                        budget_exhausted=True,
                    ),
                }

        # Partial or zero-source research is still a completed Agent 1 execution;
        # content quality remains in Agent 1's output metadata.
        return {
            **deadline_fields,
            **submission_fields,
            "agent1_status": AgentStatus.SUCCEEDED,
            "agent1_output": a1_output,
            "agent1_errors": [],
            "agent1_attempts": attempts,
            **_node_observability_update(
                NODE_AGENT1,
                active_policy,
                elapsed_ms=_elapsed_ms(started, clock()),
                attempts=attempts,
                retry_record=_build_retry_record(
                    attempts=attempts,
                    retries=retries,
                    retry_reasons=retry_reasons,
                    backoff_durations_seconds=backoff_durations,
                    retry_stop_reason=None,
                ),
            ),
        }

    return agent1_node


def make_agent2_node(
    agent2_agent: MarketAnalysisAgent,
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
    sleep: SleepFn = asyncio.sleep,
    jitter_fn: JitterFn | None = None,
) -> GraphNode:
    """Create the async graph node adapter for synchronous Agent 2 execution."""
    active_policy = policy or DEFAULT_EXECUTION_POLICY

    async def agent2_node(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        submission = _resolve_submission(state)
        a1_output = state.get("agent1_output")
        # Read-only deadline consumption: workflow_deadline_monotonic is initialized once
        # before agent execution and must never be written concurrently by sibling nodes.
        _, deadline, _ = _resolve_deadline(state, active_policy, started)
        node_timeout = effective_node_timeout(
            active_policy.agent2_timeout_seconds,
            deadline,
            min_budget_seconds=active_policy.min_node_budget_seconds,
            now=started,
        )
        if node_timeout is None:
            failed = _budget_exhausted_result(AgentName.AGENT2)
            return {
                "agent2_status": failed.status,
                "agent2_output": None,
                "agent2_errors": failed.errors,
                "agent2_attempts": 0,
                **_node_observability_update(
                    NODE_AGENT2,
                    active_policy,
                    elapsed_ms=0,
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="workflow_deadline_exhausted",
                    ),
                    budget_exhausted=True,
                ),
            }

        try:
            shared_context = _resolve_shared_context(state, submission)
            if a1_output is not None:
                target_customer = SequentialAgentOrchestrator._target_customer(
                    submission, a1_output
                )
                industry_hint = SequentialAgentOrchestrator._clamp_hint(
                    a1_output.idea_brief.industry
                )
                business_model_hint = SequentialAgentOrchestrator._clamp_hint(
                    a1_output.idea_brief.business_model
                )
                target_geography = submission.target_geography
            else:
                # Decoupled mode: construct MarketAnalysisRequest strictly from original
                # submission and SharedInputContext without requiring Agent 1 output
                # or fabricating missing customer, industry, or business-model hints.
                target_customer = shared_context.target_customer
                industry_hint = SequentialAgentOrchestrator._clamp_hint(
                    shared_context.industry_hypothesis
                )
                business_model_hint = SequentialAgentOrchestrator._clamp_hint(
                    shared_context.business_model_hypothesis
                )
                target_geography = shared_context.target_geography
            a2_request = MarketAnalysisRequest(
                idea_id=submission.run_id,
                idea=submission.idea,
                target_geography=target_geography,
                target_customer=target_customer,
                industry_hint=industry_hint,
                business_model_hint=business_model_hint,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed = _failed_result_for_exception(AgentName.AGENT2, exc)
            return {
                "agent2_status": failed.status,
                "agent2_output": None,
                "agent2_errors": failed.errors,
                "agent2_attempts": 0,
                **_node_observability_update(
                    NODE_AGENT2,
                    active_policy,
                    elapsed_ms=_elapsed_ms(started, clock()),
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="pre_execution_error",
                    ),
                ),
            }

        attempts = 0
        retries = 0
        retry_reasons: list[str] = []
        backoff_durations: list[float] = []

        while True:
            if attempts > 0:
                node_timeout = effective_node_timeout(
                    active_policy.agent2_timeout_seconds,
                    deadline,
                    min_budget_seconds=active_policy.min_node_budget_seconds,
                    now=clock(),
                )
                if node_timeout is None:
                    failed = _budget_exhausted_result(AgentName.AGENT2)
                    return {
                        "agent2_status": failed.status,
                        "agent2_output": None,
                        "agent2_errors": failed.errors,
                        "agent2_attempts": attempts,
                        **_node_observability_update(
                            NODE_AGENT2,
                            active_policy,
                            elapsed_ms=_elapsed_ms(started, clock()),
                            attempts=attempts,
                            retry_record=_build_retry_record(
                                attempts=attempts,
                                retries=retries,
                                retry_reasons=retry_reasons,
                                backoff_durations_seconds=backoff_durations,
                                retry_stop_reason="deadline_exhausted_during_backoff",
                            ),
                            budget_exhausted=True,
                        ),
                    }
                retries += 1

            attempts += 1
            worker_completed = threading.Event()

            def _invoke_agent2() -> object:
                try:
                    return agent2_agent.run(a2_request)
                finally:
                    worker_completed.set()

            timed_out = False
            try:
                # Note: asyncio.timeout unblocks the awaiting coroutine on expiration,
                # but Python cannot forcibly kill a running synchronous worker thread.
                async with asyncio.timeout(node_timeout) as timeout_cm:
                    a2_output = await asyncio.to_thread(_invoke_agent2)
            except asyncio.CancelledError:
                raise
            except TimeoutError as exc:
                timed_out = timeout_cm.expired()
                last_exc: Exception = exc
            except Exception as exc:
                last_exc = exc
            else:
                break

            classification = classify_exception(last_exc)
            sync_worker_may_be_running = timed_out or not worker_completed.is_set()
            decision = evaluate_retry_eligibility(
                last_exc,
                classification,
                is_sync_node=True,
                sync_worker_may_be_running=sync_worker_may_be_running,
                retries_used=retries,
                max_retries=active_policy.agent2_max_retries,
                policy=active_policy,
                deadline_monotonic=deadline,
                now=clock(),
                jitter_fn=jitter_fn,
            )
            if not decision.should_retry:
                failed = _failed_result_for_exception(AgentName.AGENT2, last_exc)
                return {
                    "agent2_status": failed.status,
                    "agent2_output": None,
                    "agent2_errors": failed.errors,
                    "agent2_attempts": attempts,
                    **_node_observability_update(
                        NODE_AGENT2,
                        active_policy,
                        elapsed_ms=_elapsed_ms(started, clock()),
                        attempts=attempts,
                        retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason=decision.reason,
                        ),
                    ),
                }

            retry_reasons.append(decision.reason)
            backoff_durations.append(decision.backoff_seconds)
            slept = await _sleep_bounded_by_deadline(
                decision.backoff_seconds,
                deadline,
                min_budget_seconds=active_policy.min_node_budget_seconds,
                clock=clock,
                sleep=sleep,
            )
            if not slept:
                failed = _budget_exhausted_result(AgentName.AGENT2)
                return {
                    "agent2_status": failed.status,
                    "agent2_output": None,
                    "agent2_errors": failed.errors,
                    "agent2_attempts": attempts,
                    **_node_observability_update(
                        NODE_AGENT2,
                        active_policy,
                        elapsed_ms=_elapsed_ms(started, clock()),
                        attempts=attempts,
                        retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason="deadline_exhausted_during_backoff",
                        ),
                        budget_exhausted=True,
                    ),
                }

        elapsed = _elapsed_ms(started, clock())
        if a2_output.status == MarketAnalysisStatus.FAILED:
            return {
                "resolved_target_customer": target_customer,
                "agent2_status": AgentStatus.FAILED,
                "agent2_output": a2_output,
                "agent2_errors": [],
                "agent2_attempts": attempts,
                **_node_observability_update(
                    NODE_AGENT2,
                    active_policy,
                    elapsed_ms=elapsed,
                    attempts=attempts,
                    retry_record=_build_retry_record(
                        attempts=attempts,
                        retries=retries,
                        retry_reasons=retry_reasons,
                        backoff_durations_seconds=backoff_durations,
                        retry_stop_reason="returned_failed_status",
                    ),
                ),
            }

        # Partial market reports remain completed executions usable by Agent 3.
        return {
            "resolved_target_customer": target_customer,
            "agent2_status": AgentStatus.SUCCEEDED,
            "agent2_output": a2_output,
            "agent2_errors": [],
            "agent2_attempts": attempts,
            **_node_observability_update(
                NODE_AGENT2,
                active_policy,
                elapsed_ms=elapsed,
                attempts=attempts,
                retry_record=_build_retry_record(
                    attempts=attempts,
                    retries=retries,
                    retry_reasons=retry_reasons,
                    backoff_durations_seconds=backoff_durations,
                    retry_stop_reason=None,
                ),
            ),
        }

    return agent2_node


def make_agent3_node(
    agent3_agent: CompetitorDiscoveryAgent,
    *,
    policy: GraphExecutionPolicy | None = None,
    clock: Clock = time.monotonic,
    sleep: SleepFn = asyncio.sleep,
    jitter_fn: JitterFn | None = None,
) -> GraphNode:
    """Create the async graph node adapter for asynchronous Agent 3 execution."""
    active_policy = policy or DEFAULT_EXECUTION_POLICY

    async def agent3_node(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        submission = _resolve_submission(state)
        a1_output = state.get("agent1_output")
        a2_output = state.get("agent2_output")
        target_customer = state.get("resolved_target_customer")
        # Read-only deadline consumption: workflow_deadline_monotonic is initialized once
        # before agent execution and must never be written concurrently by sibling nodes.
        _, deadline, _ = _resolve_deadline(state, active_policy, started)
        node_timeout = effective_node_timeout(
            active_policy.agent3_timeout_seconds,
            deadline,
            min_budget_seconds=active_policy.min_node_budget_seconds,
            now=started,
        )
        if node_timeout is None:
            failed = _budget_exhausted_result(AgentName.AGENT3)
            return {
                "agent3_status": failed.status,
                "agent3_output": None,
                "agent3_errors": failed.errors,
                "agent3_attempts": 0,
                "agent3_context_mode": "budget_exhausted",
                **_node_observability_update(
                    NODE_AGENT3,
                    active_policy,
                    elapsed_ms=0,
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="workflow_deadline_exhausted",
                    ),
                    budget_exhausted=True,
                ),
            }

        context_mode: Agent3ContextMode = "pending"
        context = None
        effective_geography: str | None = None
        effective_customer: str | None = None
        try:
            shared_context = _resolve_shared_context(state, submission)
            if a1_output is not None and a2_output is not None:
                context = SequentialAgentOrchestrator._build_agent3_context(
                    submission,
                    a1_output,
                    a2_output,
                    target_customer,
                )
                context_mode = "full"
            else:
                # Decoupled mode: execute Agent 3 directly from original idea and shared
                # normalized geography/customer without requiring upstream outputs or
                # fabricating Agent 1/Agent 2 conclusions.
                effective_geography = shared_context.target_geography
                effective_customer = shared_context.target_customer
                context_mode = "shared_context"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed = _failed_result_for_exception(AgentName.AGENT3, exc)
            return {
                "agent3_status": failed.status,
                "agent3_output": None,
                "agent3_errors": failed.errors,
                "agent3_attempts": 0,
                "agent3_context_mode": context_mode,
                **_node_observability_update(
                    NODE_AGENT3,
                    active_policy,
                    elapsed_ms=_elapsed_ms(started, clock()),
                    attempts=0,
                    retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="pre_execution_error",
                    ),
                ),
            }

        attempts = 0
        retries = 0
        retry_reasons: list[str] = []
        backoff_durations: list[float] = []

        while True:
            if attempts > 0:
                node_timeout = effective_node_timeout(
                    active_policy.agent3_timeout_seconds,
                    deadline,
                    min_budget_seconds=active_policy.min_node_budget_seconds,
                    now=clock(),
                )
                if node_timeout is None:
                    failed = _budget_exhausted_result(AgentName.AGENT3)
                    return {
                        "agent3_status": failed.status,
                        "agent3_output": None,
                        "agent3_errors": failed.errors,
                        "agent3_attempts": attempts,
                        "agent3_context_mode": context_mode,
                        **_node_observability_update(
                            NODE_AGENT3,
                            active_policy,
                            elapsed_ms=_elapsed_ms(started, clock()),
                            attempts=attempts,
                            retry_record=_build_retry_record(
                                attempts=attempts,
                                retries=retries,
                                retry_reasons=retry_reasons,
                                backoff_durations_seconds=backoff_durations,
                                retry_stop_reason="deadline_exhausted_during_backoff",
                            ),
                            budget_exhausted=True,
                        ),
                    }
                retries += 1

            attempts += 1
            try:
                # Awaiting directly inside asyncio.timeout guarantees the previous
                # async attempt fully unwinds before any backoff or retry begins.
                async with asyncio.timeout(node_timeout):
                    if context is not None:
                        a3_output = await agent3_agent.run(submission.idea, context=context)
                    else:
                        run_kwargs: dict[str, object] = {}
                        if _supports_kwarg_or_var_keyword(agent3_agent.run, "context"):
                            run_kwargs["context"] = None
                        if _supports_kwarg_or_var_keyword(
                            agent3_agent.run, "target_geography"
                        ):
                            run_kwargs["target_geography"] = effective_geography
                        if _supports_kwarg_or_var_keyword(
                            agent3_agent.run, "target_customer"
                        ):
                            run_kwargs["target_customer"] = effective_customer
                        a3_output = await agent3_agent.run(submission.idea, **run_kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
            else:
                break

            classification = classify_exception(last_exc)
            decision = evaluate_retry_eligibility(
                last_exc,
                classification,
                is_sync_node=False,
                sync_worker_may_be_running=False,
                retries_used=retries,
                max_retries=active_policy.agent3_max_retries,
                policy=active_policy,
                deadline_monotonic=deadline,
                now=clock(),
                jitter_fn=jitter_fn,
            )
            if not decision.should_retry:
                failed = _failed_result_for_exception(AgentName.AGENT3, last_exc)
                return {
                    "agent3_status": failed.status,
                    "agent3_output": None,
                    "agent3_errors": failed.errors,
                    "agent3_attempts": attempts,
                    "agent3_context_mode": context_mode,
                    **_node_observability_update(
                        NODE_AGENT3,
                        active_policy,
                        elapsed_ms=_elapsed_ms(started, clock()),
                        attempts=attempts,
                        retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason=decision.reason,
                        ),
                    ),
                }

            retry_reasons.append(decision.reason)
            backoff_durations.append(decision.backoff_seconds)
            slept = await _sleep_bounded_by_deadline(
                decision.backoff_seconds,
                deadline,
                min_budget_seconds=active_policy.min_node_budget_seconds,
                clock=clock,
                sleep=sleep,
            )
            if not slept:
                failed = _budget_exhausted_result(AgentName.AGENT3)
                return {
                    "agent3_status": failed.status,
                    "agent3_output": None,
                    "agent3_errors": failed.errors,
                    "agent3_attempts": attempts,
                    "agent3_context_mode": context_mode,
                    **_node_observability_update(
                        NODE_AGENT3,
                        active_policy,
                        elapsed_ms=_elapsed_ms(started, clock()),
                        attempts=attempts,
                        retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason="deadline_exhausted_during_backoff",
                        ),
                        budget_exhausted=True,
                    ),
                }

        # Sanitize raw provider exception strings before persisting into graph state.
        a3_has_errors = bool(a3_output.errors)
        safe_a3_output = a3_output.model_copy(
            update={
                "errors": (
                    ["Some competitor research operations failed; available results are retained."]
                    if a3_has_errors
                    else []
                )
            }
        )
        a3_status = (
            AgentStatus.FAILED
            if not a3_output.search_queries_used and a3_has_errors
            else AgentStatus.SUCCEEDED
        )
        a3_errors = (
            [SequentialAgentOrchestrator._safe_error(AgentName.AGENT3, "execution_failed")]
            if a3_status == AgentStatus.FAILED
            else []
        )
        return {
            "agent3_status": a3_status,
            "agent3_output": safe_a3_output,
            "agent3_errors": a3_errors,
            "agent3_attempts": attempts,
            "agent3_context_mode": context_mode,
            **_node_observability_update(
                NODE_AGENT3,
                active_policy,
                elapsed_ms=_elapsed_ms(started, clock()),
                attempts=attempts,
                retry_record=_build_retry_record(
                    attempts=attempts,
                    retries=retries,
                    retry_reasons=retry_reasons,
                    backoff_durations_seconds=backoff_durations,
                    retry_stop_reason=(
                        "returned_failed_report" if a3_status == AgentStatus.FAILED else None
                    ),
                ),
            ),
        }

    return agent3_node


def make_aggregate_node(*, clock: Clock = time.monotonic) -> GraphNode:
    """Create the aggregation node recording final skip statuses and timings."""

    async def _aggregate(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        submission = _resolve_submission(state)
        agent1_status = state.get("agent1_status", AgentStatus.FAILED)
        agent1_result = AgentResult[Agent1RunResponse](
            status=agent1_status,
            output=state.get("agent1_output"),
            errors=list(state.get("agent1_errors", [])),
        )

        agent2_was_skipped = False
        agent3_was_skipped = False
        if agent1_result.status != AgentStatus.SUCCEEDED:
            agent2_result = SequentialAgentOrchestrator._skipped_result(
                AgentName.AGENT2, AgentName.AGENT1
            )
            agent3_result = SequentialAgentOrchestrator._skipped_result(
                AgentName.AGENT3, AgentName.AGENT1
            )
            agent2_was_skipped = True
            agent3_was_skipped = True
        else:
            agent2_result = AgentResult(
                status=state.get("agent2_status", AgentStatus.FAILED),
                output=state.get("agent2_output"),
                errors=list(state.get("agent2_errors", [])),
            )
            if agent2_result.status != AgentStatus.SUCCEEDED:
                agent3_result = SequentialAgentOrchestrator._skipped_result(
                    AgentName.AGENT3, AgentName.AGENT2
                )
                agent3_was_skipped = True
            else:
                agent3_result = AgentResult(
                    status=state.get("agent3_status", AgentStatus.FAILED),
                    output=state.get("agent3_output"),
                    errors=list(state.get("agent3_errors", [])),
                )

        if agent1_result.status != AgentStatus.SUCCEEDED:
            overall = OrchestrationStatus.FAILED
        elif all(
            result.status == AgentStatus.SUCCEEDED
            for result in (agent1_result, agent2_result, agent3_result)
        ):
            overall = OrchestrationStatus.SUCCEEDED
        else:
            overall = OrchestrationStatus.PARTIAL

        response = OrchestrationResponse(
            run_id=submission.run_id,
            submission=submission,
            agent1=agent1_result,
            agent2=agent2_result,
            agent3=agent3_result,
            overall_status=overall,
        )
        result_update: OrchestrationGraphState = {
            "node_timings_ms": {NODE_AGGREGATE: _elapsed_ms(started, clock())},
            "overall_status": response.overall_status,
            "response": response,
        }
        if agent2_was_skipped:
            result_update["agent2_status"] = agent2_result.status
            result_update["agent2_errors"] = agent2_result.errors
        if agent3_was_skipped:
            result_update["agent3_status"] = agent3_result.status
            result_update["agent3_errors"] = agent3_result.errors
            result_update["agent3_context_mode"] = "skipped"
        return result_update

    return _aggregate


aggregate_node = make_aggregate_node()


def _resolve_parallel_branch_result(
    *,
    agent: AgentName,
    status: AgentStatus,
    output: object,
    errors: list,
) -> AgentResult:
    """Construct a typed AgentResult for an independent Phase 1 branch.

    Never fabricates empty outputs for failed or incomplete branches and keeps
    execution status distinct from evidence quality.
    """
    copied_errors = list(errors)
    if status == AgentStatus.SUCCEEDED and output is None:
        copied_errors.append(
            SequentialAgentOrchestrator._safe_error(agent, "execution_failed")
        )
        return AgentResult(status=AgentStatus.FAILED, output=None, errors=copied_errors)
    return AgentResult(status=status, output=output, errors=copied_errors)


def make_research_join_node(*, clock: Clock = time.monotonic) -> GraphNode:
    """Create the join-barrier node for parallel Phase 1 execution.

    Reads all three independent research branches once they have completed,
    resolves `OrchestrationStatus` without skipping sibling branches on failure,
    and constructs the backward-compatible `OrchestrationResponse`.

    Status matrix:
    - All 3 branches SUCCEEDED -> `OrchestrationStatus.SUCCEEDED`
    - 1 or 2 branches SUCCEEDED -> `OrchestrationStatus.PARTIAL`
    - 0 branches SUCCEEDED -> `OrchestrationStatus.FAILED`
    """

    async def _research_join(state: OrchestrationGraphState) -> OrchestrationGraphState:
        started = clock()
        submission = _resolve_submission(state)

        agent1_result = _resolve_parallel_branch_result(
            agent=AgentName.AGENT1,
            status=state.get("agent1_status", AgentStatus.FAILED),
            output=state.get("agent1_output"),
            errors=list(state.get("agent1_errors", [])),
        )
        agent2_result = _resolve_parallel_branch_result(
            agent=AgentName.AGENT2,
            status=state.get("agent2_status", AgentStatus.FAILED),
            output=state.get("agent2_output"),
            errors=list(state.get("agent2_errors", [])),
        )
        agent3_result = _resolve_parallel_branch_result(
            agent=AgentName.AGENT3,
            status=state.get("agent3_status", AgentStatus.FAILED),
            output=state.get("agent3_output"),
            errors=list(state.get("agent3_errors", [])),
        )

        succeeded_count = sum(
            1
            for result in (agent1_result, agent2_result, agent3_result)
            if result.status == AgentStatus.SUCCEEDED
        )
        if succeeded_count == 3:
            overall = OrchestrationStatus.SUCCEEDED
        elif succeeded_count > 0:
            overall = OrchestrationStatus.PARTIAL
        else:
            overall = OrchestrationStatus.FAILED

        response = OrchestrationResponse(
            run_id=submission.run_id,
            submission=submission,
            agent1=agent1_result,
            agent2=agent2_result,
            agent3=agent3_result,
            overall_status=overall,
        )
        aggregated_bundle = aggregate_research_outputs(
            shared_context=state.get("shared_context"),
            agent1_status=agent1_result.status,
            agent1_output=agent1_result.output,
            agent1_errors=agent1_result.errors,
            agent2_status=agent2_result.status,
            agent2_output=agent2_result.output,
            agent2_errors=agent2_result.errors,
            agent3_status=agent3_result.status,
            agent3_output=agent3_result.output,
            agent3_errors=agent3_result.errors,
        )
        return {
            "aggregated_research": aggregated_bundle,
            "node_timings_ms": {NODE_RESEARCH_JOIN: _elapsed_ms(started, clock())},
            "overall_status": response.overall_status,
            "response": response,
        }

    return _research_join


research_join_node = make_research_join_node()
