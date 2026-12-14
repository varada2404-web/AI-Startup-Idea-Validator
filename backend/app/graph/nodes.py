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
from app.graph.policies import (
    DEFAULT_EXECUTION_POLICY,
    GraphExecutionPolicy,
    classify_exception,
    effective_node_timeout,
    evaluate_retry_eligibility,
    is_valid_monotonic,
    remaining_budget_seconds,
)
from app.graph.routing import NODE_AGENT1, NODE_AGENT2, NODE_AGENT3, NODE_AGGREGATE
from app.graph.state import (
    Agent3ContextMode,
    OrchestrationGraphState,
    default_execution_metadata,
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


def _updated_timings(
    state: OrchestrationGraphState, node_name: str, elapsed_ms: int
) -> dict[str, int]:
    timings = dict(state.get("node_timings_ms") or {})
    timings[node_name] = elapsed_ms
    return timings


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


def _updated_metadata(
    state: OrchestrationGraphState,
    policy: GraphExecutionPolicy,
    *,
    agent_retry_node: str | None = None,
    agent_retry_record: dict[str, object] | None = None,
    **updates: object,
) -> dict[str, object]:
    metadata = default_execution_metadata(policy)
    existing = state.get("execution_metadata")
    if isinstance(existing, dict):
        for key, value in existing.items():
            if key == "agent_retries" and isinstance(value, dict):
                merged_retries = metadata["agent_retries"]
                assert isinstance(merged_retries, dict)
                for agent_key, record in value.items():
                    if isinstance(record, dict):
                        merged_retries[agent_key] = copy.deepcopy(record)
            else:
                metadata[key] = copy.deepcopy(value)
    metadata.update(updates)
    if agent_retry_node is not None and agent_retry_record is not None:
        agent_retries = metadata["agent_retries"]
        assert isinstance(agent_retries, dict)
        agent_retries[agent_retry_node] = copy.deepcopy(agent_retry_record)
    return metadata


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
                "submission": submission,
                "agent1_status": failed.status,
                "agent1_output": None,
                "agent1_errors": failed.errors,
                "agent1_attempts": 0,
                "node_timings_ms": _updated_timings(state, NODE_AGENT1, 0),
                "execution_metadata": _updated_metadata(
                    state,
                    active_policy,
                    agent_retry_node=NODE_AGENT1,
                    agent_retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="workflow_deadline_exhausted",
                    ),
                    budget_exhausted_at=NODE_AGENT1,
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
                "submission": submission,
                "agent1_status": failed.status,
                "agent1_output": None,
                "agent1_errors": failed.errors,
                "agent1_attempts": 0,
                "node_timings_ms": _updated_timings(
                    state, NODE_AGENT1, _elapsed_ms(started, clock())
                ),
                "execution_metadata": _updated_metadata(
                    state,
                    active_policy,
                    agent_retry_node=NODE_AGENT1,
                    agent_retry_record=_build_retry_record(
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
                        "submission": submission,
                        "agent1_status": failed.status,
                        "agent1_output": None,
                        "agent1_errors": failed.errors,
                        "agent1_attempts": attempts,
                        "node_timings_ms": _updated_timings(
                            state, NODE_AGENT1, _elapsed_ms(started, clock())
                        ),
                        "execution_metadata": _updated_metadata(
                            state,
                            active_policy,
                            agent_retry_node=NODE_AGENT1,
                            agent_retry_record=_build_retry_record(
                                attempts=attempts,
                                retries=retries,
                                retry_reasons=retry_reasons,
                                backoff_durations_seconds=backoff_durations,
                                retry_stop_reason="deadline_exhausted_during_backoff",
                            ),
                            budget_exhausted_at=NODE_AGENT1,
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
                    "submission": submission,
                    "agent1_status": failed.status,
                    "agent1_output": None,
                    "agent1_errors": failed.errors,
                    "agent1_attempts": attempts,
                    "node_timings_ms": _updated_timings(
                        state, NODE_AGENT1, _elapsed_ms(started, clock())
                    ),
                    "execution_metadata": _updated_metadata(
                        state,
                        active_policy,
                        agent_retry_node=NODE_AGENT1,
                        agent_retry_record=_build_retry_record(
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
                    "submission": submission,
                    "agent1_status": failed.status,
                    "agent1_output": None,
                    "agent1_errors": failed.errors,
                    "agent1_attempts": attempts,
                    "node_timings_ms": _updated_timings(
                        state, NODE_AGENT1, _elapsed_ms(started, clock())
                    ),
                    "execution_metadata": _updated_metadata(
                        state,
                        active_policy,
                        agent_retry_node=NODE_AGENT1,
                        agent_retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason="deadline_exhausted_during_backoff",
                        ),
                        budget_exhausted_at=NODE_AGENT1,
                    ),
                }

        # Partial or zero-source research is still a completed Agent 1 execution;
        # content quality remains in Agent 1's output metadata.
        return {
            **deadline_fields,
            "submission": submission,
            "agent1_status": AgentStatus.SUCCEEDED,
            "agent1_output": a1_output,
            "agent1_errors": [],
            "agent1_attempts": attempts,
            "node_timings_ms": _updated_timings(
                state, NODE_AGENT1, _elapsed_ms(started, clock())
            ),
            "execution_metadata": _updated_metadata(
                state,
                active_policy,
                agent_retry_node=NODE_AGENT1,
                agent_retry_record=_build_retry_record(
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
        wf_started, deadline, initialized_now = _resolve_deadline(state, active_policy, started)
        deadline_fields = _deadline_update(wf_started, deadline, initialized_now)
        node_timeout = effective_node_timeout(
            active_policy.agent2_timeout_seconds,
            deadline,
            min_budget_seconds=active_policy.min_node_budget_seconds,
            now=started,
        )
        if node_timeout is None:
            failed = _budget_exhausted_result(AgentName.AGENT2)
            return {
                **deadline_fields,
                "agent2_status": failed.status,
                "agent2_output": None,
                "agent2_errors": failed.errors,
                "agent2_attempts": 0,
                "node_timings_ms": _updated_timings(state, NODE_AGENT2, 0),
                "execution_metadata": _updated_metadata(
                    state,
                    active_policy,
                    agent_retry_node=NODE_AGENT2,
                    agent_retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="workflow_deadline_exhausted",
                    ),
                    budget_exhausted_at=NODE_AGENT2,
                ),
            }

        try:
            if a1_output is None:
                raise RuntimeError("Agent 1 output is required before running Agent 2.")
            target_customer = SequentialAgentOrchestrator._target_customer(submission, a1_output)
            a2_request = MarketAnalysisRequest(
                idea_id=submission.run_id,
                idea=submission.idea,
                target_geography=submission.target_geography,
                target_customer=target_customer,
                industry_hint=SequentialAgentOrchestrator._clamp_hint(
                    a1_output.idea_brief.industry
                ),
                business_model_hint=SequentialAgentOrchestrator._clamp_hint(
                    a1_output.idea_brief.business_model
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed = _failed_result_for_exception(AgentName.AGENT2, exc)
            return {
                **deadline_fields,
                "agent2_status": failed.status,
                "agent2_output": None,
                "agent2_errors": failed.errors,
                "agent2_attempts": 0,
                "node_timings_ms": _updated_timings(
                    state, NODE_AGENT2, _elapsed_ms(started, clock())
                ),
                "execution_metadata": _updated_metadata(
                    state,
                    active_policy,
                    agent_retry_node=NODE_AGENT2,
                    agent_retry_record=_build_retry_record(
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
                        **deadline_fields,
                        "agent2_status": failed.status,
                        "agent2_output": None,
                        "agent2_errors": failed.errors,
                        "agent2_attempts": attempts,
                        "node_timings_ms": _updated_timings(
                            state, NODE_AGENT2, _elapsed_ms(started, clock())
                        ),
                        "execution_metadata": _updated_metadata(
                            state,
                            active_policy,
                            agent_retry_node=NODE_AGENT2,
                            agent_retry_record=_build_retry_record(
                                attempts=attempts,
                                retries=retries,
                                retry_reasons=retry_reasons,
                                backoff_durations_seconds=backoff_durations,
                                retry_stop_reason="deadline_exhausted_during_backoff",
                            ),
                            budget_exhausted_at=NODE_AGENT2,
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
                    **deadline_fields,
                    "agent2_status": failed.status,
                    "agent2_output": None,
                    "agent2_errors": failed.errors,
                    "agent2_attempts": attempts,
                    "node_timings_ms": _updated_timings(
                        state, NODE_AGENT2, _elapsed_ms(started, clock())
                    ),
                    "execution_metadata": _updated_metadata(
                        state,
                        active_policy,
                        agent_retry_node=NODE_AGENT2,
                        agent_retry_record=_build_retry_record(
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
                    **deadline_fields,
                    "agent2_status": failed.status,
                    "agent2_output": None,
                    "agent2_errors": failed.errors,
                    "agent2_attempts": attempts,
                    "node_timings_ms": _updated_timings(
                        state, NODE_AGENT2, _elapsed_ms(started, clock())
                    ),
                    "execution_metadata": _updated_metadata(
                        state,
                        active_policy,
                        agent_retry_node=NODE_AGENT2,
                        agent_retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason="deadline_exhausted_during_backoff",
                        ),
                        budget_exhausted_at=NODE_AGENT2,
                    ),
                }

        elapsed = _elapsed_ms(started, clock())
        if a2_output.status == MarketAnalysisStatus.FAILED:
            return {
                **deadline_fields,
                "resolved_target_customer": target_customer,
                "agent2_status": AgentStatus.FAILED,
                "agent2_output": a2_output,
                "agent2_errors": [],
                "agent2_attempts": attempts,
                "node_timings_ms": _updated_timings(state, NODE_AGENT2, elapsed),
                "execution_metadata": _updated_metadata(
                    state,
                    active_policy,
                    agent_retry_node=NODE_AGENT2,
                    agent_retry_record=_build_retry_record(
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
            **deadline_fields,
            "resolved_target_customer": target_customer,
            "agent2_status": AgentStatus.SUCCEEDED,
            "agent2_output": a2_output,
            "agent2_errors": [],
            "agent2_attempts": attempts,
            "node_timings_ms": _updated_timings(state, NODE_AGENT2, elapsed),
            "execution_metadata": _updated_metadata(
                state,
                active_policy,
                agent_retry_node=NODE_AGENT2,
                agent_retry_record=_build_retry_record(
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
        wf_started, deadline, initialized_now = _resolve_deadline(state, active_policy, started)
        deadline_fields = _deadline_update(wf_started, deadline, initialized_now)
        node_timeout = effective_node_timeout(
            active_policy.agent3_timeout_seconds,
            deadline,
            min_budget_seconds=active_policy.min_node_budget_seconds,
            now=started,
        )
        if node_timeout is None:
            failed = _budget_exhausted_result(AgentName.AGENT3)
            return {
                **deadline_fields,
                "agent3_status": failed.status,
                "agent3_output": None,
                "agent3_errors": failed.errors,
                "agent3_attempts": 0,
                "agent3_context_mode": "budget_exhausted",
                "node_timings_ms": _updated_timings(state, NODE_AGENT3, 0),
                "execution_metadata": _updated_metadata(
                    state,
                    active_policy,
                    agent_retry_node=NODE_AGENT3,
                    agent_retry_record=_build_retry_record(
                        attempts=0,
                        retries=0,
                        retry_reasons=[],
                        backoff_durations_seconds=[],
                        retry_stop_reason="workflow_deadline_exhausted",
                    ),
                    budget_exhausted_at=NODE_AGENT3,
                ),
            }

        context_mode: Agent3ContextMode = "pending"
        try:
            if a1_output is None or a2_output is None:
                raise RuntimeError("Upstream Agent 1 and Agent 2 outputs are required for Agent 3.")
            context = SequentialAgentOrchestrator._build_agent3_context(
                submission,
                a1_output,
                a2_output,
                target_customer,
            )
            context_mode = "full"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed = _failed_result_for_exception(AgentName.AGENT3, exc)
            return {
                **deadline_fields,
                "agent3_status": failed.status,
                "agent3_output": None,
                "agent3_errors": failed.errors,
                "agent3_attempts": 0,
                "agent3_context_mode": context_mode,
                "node_timings_ms": _updated_timings(
                    state, NODE_AGENT3, _elapsed_ms(started, clock())
                ),
                "execution_metadata": _updated_metadata(
                    state,
                    active_policy,
                    agent_retry_node=NODE_AGENT3,
                    agent_retry_record=_build_retry_record(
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
                        **deadline_fields,
                        "agent3_status": failed.status,
                        "agent3_output": None,
                        "agent3_errors": failed.errors,
                        "agent3_attempts": attempts,
                        "agent3_context_mode": context_mode,
                        "node_timings_ms": _updated_timings(
                            state, NODE_AGENT3, _elapsed_ms(started, clock())
                        ),
                        "execution_metadata": _updated_metadata(
                            state,
                            active_policy,
                            agent_retry_node=NODE_AGENT3,
                            agent_retry_record=_build_retry_record(
                                attempts=attempts,
                                retries=retries,
                                retry_reasons=retry_reasons,
                                backoff_durations_seconds=backoff_durations,
                                retry_stop_reason="deadline_exhausted_during_backoff",
                            ),
                            budget_exhausted_at=NODE_AGENT3,
                        ),
                    }
                retries += 1

            attempts += 1
            try:
                # Awaiting directly inside asyncio.timeout guarantees the previous
                # async attempt fully unwinds before any backoff or retry begins.
                async with asyncio.timeout(node_timeout):
                    a3_output = await agent3_agent.run(submission.idea, context=context)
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
                    **deadline_fields,
                    "agent3_status": failed.status,
                    "agent3_output": None,
                    "agent3_errors": failed.errors,
                    "agent3_attempts": attempts,
                    "agent3_context_mode": context_mode,
                    "node_timings_ms": _updated_timings(
                        state, NODE_AGENT3, _elapsed_ms(started, clock())
                    ),
                    "execution_metadata": _updated_metadata(
                        state,
                        active_policy,
                        agent_retry_node=NODE_AGENT3,
                        agent_retry_record=_build_retry_record(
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
                    **deadline_fields,
                    "agent3_status": failed.status,
                    "agent3_output": None,
                    "agent3_errors": failed.errors,
                    "agent3_attempts": attempts,
                    "agent3_context_mode": context_mode,
                    "node_timings_ms": _updated_timings(
                        state, NODE_AGENT3, _elapsed_ms(started, clock())
                    ),
                    "execution_metadata": _updated_metadata(
                        state,
                        active_policy,
                        agent_retry_node=NODE_AGENT3,
                        agent_retry_record=_build_retry_record(
                            attempts=attempts,
                            retries=retries,
                            retry_reasons=retry_reasons,
                            backoff_durations_seconds=backoff_durations,
                            retry_stop_reason="deadline_exhausted_during_backoff",
                        ),
                        budget_exhausted_at=NODE_AGENT3,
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
            **deadline_fields,
            "agent3_status": a3_status,
            "agent3_output": safe_a3_output,
            "agent3_errors": a3_errors,
            "agent3_attempts": attempts,
            "agent3_context_mode": context_mode,
            "node_timings_ms": _updated_timings(
                state, NODE_AGENT3, _elapsed_ms(started, clock())
            ),
            "execution_metadata": _updated_metadata(
                state,
                active_policy,
                agent_retry_node=NODE_AGENT3,
                agent_retry_record=_build_retry_record(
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

        context_mode: Agent3ContextMode = state.get("agent3_context_mode", "pending")
        if agent1_result.status != AgentStatus.SUCCEEDED:
            agent2_result = SequentialAgentOrchestrator._skipped_result(
                AgentName.AGENT2, AgentName.AGENT1
            )
            agent3_result = SequentialAgentOrchestrator._skipped_result(
                AgentName.AGENT3, AgentName.AGENT1
            )
            context_mode = "skipped"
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
                context_mode = "skipped"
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
        return {
            "agent2_status": agent2_result.status,
            "agent2_errors": agent2_result.errors,
            "agent3_status": agent3_result.status,
            "agent3_errors": agent3_result.errors,
            "agent3_context_mode": context_mode,
            "node_timings_ms": _updated_timings(
                state, NODE_AGGREGATE, _elapsed_ms(started, clock())
            ),
            "overall_status": response.overall_status,
            "response": response,
        }

    return _aggregate


aggregate_node = make_aggregate_node()
