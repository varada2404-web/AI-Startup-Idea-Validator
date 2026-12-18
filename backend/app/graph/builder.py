"""LangGraph StateGraph factory and shadow orchestrator facade."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal

from langgraph.graph import END, START, StateGraph

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent
from app.agents.market_analysis.agent import MarketAnalysisAgent
from app.agents.orchestrator.schemas import OrchestrationResponse, StartupSubmission
from app.agents.web_search.agent1_runner import Agent1Runner
from app.agents.web_search.search_executor import SearchExecutor
from app.graph.context import NODE_PREPARE_CONTEXT, make_prepare_context_node
from app.graph.nodes import (
    make_agent1_node,
    make_agent2_node,
    make_agent3_node,
    make_aggregate_node,
    make_research_join_node,
)
from app.graph.policies import DEFAULT_EXECUTION_POLICY, GraphExecutionPolicy
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_AGGREGATE,
    NODE_FINAL_EVALUATION,
    NODE_GTM,
    NODE_MVP,
    NODE_RESEARCH_JOIN,
    NODE_STRATEGIC_FANOUT,
    NODE_STRATEGIC_JOIN,
    NODE_SWOT,
    route_after_agent1,
    route_after_agent2,
)
from app.graph.state import OrchestrationGraphState, create_initial_state
from app.providers.tavily import DEFAULT_TAVILY_MAX_RESULTS, TavilyProvider

if TYPE_CHECKING:
    from app.agents.final_evaluation.schemas import FinalEvaluationResponse
    from app.agents.gtm_strategy.agent import GTMStrategyAgent
    from app.agents.mvp_recommendation.agent import MVPRecommendationAgent
    from app.agents.swot_risk.agent import SWOTRiskAgent
    from app.providers.llm_router import LLMFallbackService


class FinalEvaluationMissingError(RuntimeError):
    """Raised when a two-phase graph completes without a composed FinalEvaluationResponse."""


class FinalEvaluationInvalidError(RuntimeError):
    """Raised when a composed final evaluation fails concrete type or run-ID validation."""

GraphTopology = Literal["parallel", "sequential", "two_phase"]
StrategicExecutionMode = Literal["demo", "live"]

# Explicit shadow LangGraph opt-in for Agent 1 bounded internal search concurrency.
# Production FastAPI wiring and standalone Agent 1 routes stay at default 1.
SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES = 3


def build_shadow_agent1_search_executor(
    provider: TavilyProvider | None = None,
    *,
    max_results_per_query: int = DEFAULT_TAVILY_MAX_RESULTS,
    search_depth: str | None = None,
    max_concurrent_searches: int = SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES,
) -> SearchExecutor:
    """Create a SearchExecutor explicitly opting into shadow LangGraph concurrency (default 3)."""
    return SearchExecutor(
        provider=provider,
        max_results_per_query=max_results_per_query,
        search_depth=search_depth,
        max_concurrent_searches=max_concurrent_searches,
    )


def _add_parallel_phase1_subgraph(
    builder: StateGraph[OrchestrationGraphState],
    *,
    agent1_runner: Agent1Runner,
    agent2_agent: MarketAnalysisAgent,
    agent3_agent: CompetitorDiscoveryAgent,
    policy: GraphExecutionPolicy,
    clock: Callable[[], float],
    sleep: Callable[[float], Awaitable[None]],
    jitter_fn: Callable[[], float] | None,
) -> None:
    """Register parallel Phase 1 nodes, fan-out edges, and native join barrier."""
    builder.add_node(
        NODE_PREPARE_CONTEXT,
        make_prepare_context_node(policy=policy, clock=clock),
    )
    builder.add_node(
        NODE_AGENT1,
        make_agent1_node(
            agent1_runner,
            policy=policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        ),
    )
    builder.add_node(
        NODE_AGENT2,
        make_agent2_node(
            agent2_agent,
            policy=policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        ),
    )
    builder.add_node(
        NODE_AGENT3,
        make_agent3_node(
            agent3_agent,
            policy=policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        ),
    )
    builder.add_node(NODE_RESEARCH_JOIN, make_research_join_node(clock=clock))

    builder.add_edge(START, NODE_PREPARE_CONTEXT)
    builder.add_edge(NODE_PREPARE_CONTEXT, NODE_AGENT1)
    builder.add_edge(NODE_PREPARE_CONTEXT, NODE_AGENT2)
    builder.add_edge(NODE_PREPARE_CONTEXT, NODE_AGENT3)
    builder.add_edge([NODE_AGENT1, NODE_AGENT2, NODE_AGENT3], NODE_RESEARCH_JOIN)


def _resolve_strategic_agents(
    *,
    swot_agent: SWOTRiskAgent | Any | None,
    mvp_agent: MVPRecommendationAgent | Any | None,
    gtm_agent: GTMStrategyAgent | Any | None,
    strategic_mode: StrategicExecutionMode,
    strategic_llm_service: LLMFallbackService | None,
) -> tuple[Any, Any, Any]:
    """Return configured strategic agents while preserving shared LLM budget ownership.

    Never constructs fresh Gemini/Groq providers or a second LLMConcurrencyBudget.
    In LIVE mode, callers must supply either pre-configured strategic agents or the
    application-scoped `strategic_llm_service` so all three agents share the same
    bounded provider stack. In DEMO mode, omitted agents run locally with zero
    external provider calls.
    """
    if strategic_mode not in ("demo", "live"):
        raise ValueError(f"Unsupported strategic_mode: {strategic_mode!r}.")

    if swot_agent is not None and mvp_agent is not None and gtm_agent is not None:
        return swot_agent, mvp_agent, gtm_agent

    if strategic_mode == "live" and strategic_llm_service is None:
        raise ValueError(
            "LIVE two_phase graph construction requires an explicit shared "
            "strategic_llm_service (or pre-configured swot_agent, mvp_agent, "
            "and gtm_agent) to preserve application-scoped LLMConcurrencyBudget ownership."
        )

    effective_llm_service = strategic_llm_service if strategic_mode == "live" else None

    resolved_swot = swot_agent
    if resolved_swot is None:
        from app.agents.swot_risk.agent import SWOTRiskAgent

        resolved_swot = SWOTRiskAgent(
            mode=strategic_mode,
            llm_service=effective_llm_service,
        )

    resolved_mvp = mvp_agent
    if resolved_mvp is None:
        from app.agents.mvp_recommendation.agent import MVPRecommendationAgent

        resolved_mvp = MVPRecommendationAgent(
            mode=strategic_mode,
            llm_service=effective_llm_service,
        )

    resolved_gtm = gtm_agent
    if resolved_gtm is None:
        from app.agents.gtm_strategy.agent import GTMStrategyAgent

        resolved_gtm = GTMStrategyAgent(
            mode=strategic_mode,
            llm_service=effective_llm_service,
        )

    return resolved_swot, resolved_mvp, resolved_gtm


def build_parallel_phase1_graph(
    *,
    agent1_runner: Agent1Runner,
    agent2_agent: MarketAnalysisAgent,
    agent3_agent: CompetitorDiscoveryAgent,
    policy: GraphExecutionPolicy | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> Any:
    """Compile the parallel Phase 1 LangGraph StateGraph with an explicit join barrier.

    Topology:
        START -> prepare_context -> [agent1, agent2, agent3] -> research_join -> END

    All three research branches execute independently from `SharedInputContext` in
    the same superstep. `add_edge([agent1, agent2, agent3], research_join)` registers
    a native LangGraph `NamedBarrierValue` join barrier so `research_join` runs
    exactly once after all three branches complete, and a failure in one branch
    never skips its siblings.
    """
    active_policy = policy or DEFAULT_EXECUTION_POLICY
    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)

    _add_parallel_phase1_subgraph(
        builder,
        agent1_runner=agent1_runner,
        agent2_agent=agent2_agent,
        agent3_agent=agent3_agent,
        policy=active_policy,
        clock=clock,
        sleep=sleep,
        jitter_fn=jitter_fn,
    )
    builder.add_edge(NODE_RESEARCH_JOIN, END)

    return builder.compile()


def build_two_phase_graph(
    *,
    agent1_runner: Agent1Runner,
    agent2_agent: MarketAnalysisAgent,
    agent3_agent: CompetitorDiscoveryAgent,
    swot_agent: SWOTRiskAgent | Any | None = None,
    mvp_agent: MVPRecommendationAgent | Any | None = None,
    gtm_agent: GTMStrategyAgent | Any | None = None,
    strategic_mode: StrategicExecutionMode = "demo",
    strategic_llm_service: LLMFallbackService | None = None,
    final_evaluation_composer: Any | None = None,
    policy: GraphExecutionPolicy | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> Any:
    """Compile the opt-in two-phase LangGraph StateGraph (Phase 1 -> Phase 2 -> Final Eval).

    Topology:
        START
          -> prepare_context
          -> [agent1, agent2, agent3]
          -> research_join
          -> strategic_fanout
          -> [swot_risk, mvp_recommendation, gtm_strategy]
          -> strategic_join
          -> final_evaluation_composer
          -> END

    Both fan-in points use native LangGraph `NamedBarrierValue` edges so
    `research_join`, `strategic_fanout`, `strategic_join`, and
    `final_evaluation_composer` each run once per invocation and never drop
    sibling branches on failure. Phase 2 reuses the single workflow deadline
    established before Phase 1 fan-out and never resets it between phases.
    """
    # Lazy import prevents circular imports when strategic agent modules import
    # `app.graph.contracts` -> `app.graph.__init__` -> `app.graph.builder`.
    from app.graph.phase2_nodes import (
        make_final_evaluation_node,
        make_gtm_node,
        make_mvp_node,
        make_strategic_fanout_node,
        make_strategic_join_node,
        make_swot_node,
    )

    active_policy = policy or DEFAULT_EXECUTION_POLICY
    resolved_swot, resolved_mvp, resolved_gtm = _resolve_strategic_agents(
        swot_agent=swot_agent,
        mvp_agent=mvp_agent,
        gtm_agent=gtm_agent,
        strategic_mode=strategic_mode,
        strategic_llm_service=strategic_llm_service,
    )

    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    _add_parallel_phase1_subgraph(
        builder,
        agent1_runner=agent1_runner,
        agent2_agent=agent2_agent,
        agent3_agent=agent3_agent,
        policy=active_policy,
        clock=clock,
        sleep=sleep,
        jitter_fn=jitter_fn,
    )

    builder.add_node(
        NODE_STRATEGIC_FANOUT,
        make_strategic_fanout_node(policy=active_policy, clock=clock),
    )
    builder.add_node(
        NODE_SWOT,
        make_swot_node(resolved_swot, policy=active_policy, clock=clock),
    )
    builder.add_node(
        NODE_MVP,
        make_mvp_node(resolved_mvp, policy=active_policy, clock=clock),
    )
    builder.add_node(
        NODE_GTM,
        make_gtm_node(resolved_gtm, policy=active_policy, clock=clock),
    )
    builder.add_node(
        NODE_STRATEGIC_JOIN,
        make_strategic_join_node(clock=clock),
    )
    builder.add_node(
        NODE_FINAL_EVALUATION,
        make_final_evaluation_node(composer=final_evaluation_composer, clock=clock),
    )

    builder.add_edge(NODE_RESEARCH_JOIN, NODE_STRATEGIC_FANOUT)
    builder.add_edge(NODE_STRATEGIC_FANOUT, NODE_SWOT)
    builder.add_edge(NODE_STRATEGIC_FANOUT, NODE_MVP)
    builder.add_edge(NODE_STRATEGIC_FANOUT, NODE_GTM)
    builder.add_edge([NODE_SWOT, NODE_MVP, NODE_GTM], NODE_STRATEGIC_JOIN)
    builder.add_edge(NODE_STRATEGIC_JOIN, NODE_FINAL_EVALUATION)
    builder.add_edge(NODE_FINAL_EVALUATION, END)

    return builder.compile()


def build_sequential_orchestration_graph(
    *,
    agent1_runner: Agent1Runner,
    agent2_agent: MarketAnalysisAgent,
    agent3_agent: CompetitorDiscoveryAgent,
    policy: GraphExecutionPolicy | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> Any:
    """Compile the legacy sequential LangGraph StateGraph (Agent 1 -> 2 -> 3 -> aggregate).

    Compiled graphs close over the supplied per-request agent instances and must
    not be cached across requests that own request-scoped provider clients.
    """
    active_policy = policy or DEFAULT_EXECUTION_POLICY
    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)

    builder.add_node(
        NODE_AGENT1,
        make_agent1_node(
            agent1_runner,
            policy=active_policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        ),
    )
    builder.add_node(
        NODE_AGENT2,
        make_agent2_node(
            agent2_agent,
            policy=active_policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        ),
    )
    builder.add_node(
        NODE_AGENT3,
        make_agent3_node(
            agent3_agent,
            policy=active_policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        ),
    )
    builder.add_node(NODE_AGGREGATE, make_aggregate_node(clock=clock))

    builder.add_edge(START, NODE_AGENT1)
    builder.add_conditional_edges(
        NODE_AGENT1,
        route_after_agent1,
        {
            NODE_AGENT2: NODE_AGENT2,
            NODE_AGGREGATE: NODE_AGGREGATE,
        },
    )
    builder.add_conditional_edges(
        NODE_AGENT2,
        route_after_agent2,
        {
            NODE_AGENT3: NODE_AGENT3,
            NODE_AGGREGATE: NODE_AGGREGATE,
        },
    )
    builder.add_edge(NODE_AGENT3, NODE_AGGREGATE)
    builder.add_edge(NODE_AGGREGATE, END)

    return builder.compile()


def build_orchestration_graph(
    *,
    agent1_runner: Agent1Runner,
    agent2_agent: MarketAnalysisAgent,
    agent3_agent: CompetitorDiscoveryAgent,
    policy: GraphExecutionPolicy | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
    topology: GraphTopology = "sequential",
    swot_agent: SWOTRiskAgent | Any | None = None,
    mvp_agent: MVPRecommendationAgent | Any | None = None,
    gtm_agent: GTMStrategyAgent | Any | None = None,
    strategic_mode: StrategicExecutionMode = "demo",
    strategic_llm_service: LLMFallbackService | None = None,
    final_evaluation_composer: Any | None = None,
) -> Any:
    """Compile a LangGraph orchestration graph for the requested topology."""
    if topology == "parallel":
        return build_parallel_phase1_graph(
            agent1_runner=agent1_runner,
            agent2_agent=agent2_agent,
            agent3_agent=agent3_agent,
            policy=policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        )
    if topology == "two_phase":
        return build_two_phase_graph(
            agent1_runner=agent1_runner,
            agent2_agent=agent2_agent,
            agent3_agent=agent3_agent,
            swot_agent=swot_agent,
            mvp_agent=mvp_agent,
            gtm_agent=gtm_agent,
            strategic_mode=strategic_mode,
            strategic_llm_service=strategic_llm_service,
            final_evaluation_composer=final_evaluation_composer,
            policy=policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        )
    if topology == "sequential":
        return build_sequential_orchestration_graph(
            agent1_runner=agent1_runner,
            agent2_agent=agent2_agent,
            agent3_agent=agent3_agent,
            policy=policy,
            clock=clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        )
    raise ValueError(f"Unsupported graph topology: {topology!r}.")


class LangGraphAgentOrchestrator:
    """LangGraph orchestrator preserving the public OrchestrationResponse interface."""

    def __init__(
        self,
        *,
        agent1_runner: Agent1Runner,
        agent2_agent: MarketAnalysisAgent,
        agent3_agent: CompetitorDiscoveryAgent,
        policy: GraphExecutionPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[], float] | None = None,
        topology: GraphTopology = "sequential",
        swot_agent: SWOTRiskAgent | Any | None = None,
        mvp_agent: MVPRecommendationAgent | Any | None = None,
        gtm_agent: GTMStrategyAgent | Any | None = None,
        strategic_mode: StrategicExecutionMode = "demo",
        strategic_llm_service: LLMFallbackService | None = None,
        final_evaluation_composer: Any | None = None,
    ) -> None:
        self._policy = policy or DEFAULT_EXECUTION_POLICY
        self._clock = clock
        self._topology: GraphTopology = topology
        self._graph = build_orchestration_graph(
            agent1_runner=agent1_runner,
            agent2_agent=agent2_agent,
            agent3_agent=agent3_agent,
            policy=self._policy,
            clock=self._clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
            topology=topology,
            swot_agent=swot_agent,
            mvp_agent=mvp_agent,
            gtm_agent=gtm_agent,
            strategic_mode=strategic_mode,
            strategic_llm_service=strategic_llm_service,
            final_evaluation_composer=final_evaluation_composer,
        )

    @property
    def topology(self) -> GraphTopology:
        """Active graph topology ('parallel', 'sequential', or 'two_phase')."""
        return self._topology

    @property
    def policy(self) -> GraphExecutionPolicy:
        """Immutable execution policy governing deadlines and timeouts."""
        return self._policy

    @property
    def graph(self) -> Any:
        """Compiled LangGraph runnable exposed for testing and inspection."""
        return self._graph

    async def run(
        self, submission: StartupSubmission | dict[str, object]
    ) -> OrchestrationResponse:
        """Execute the compiled LangGraph asynchronously and return OrchestrationResponse."""
        initial_state = create_initial_state(
            submission,
            policy=self._policy,
            now=self._clock(),
        )
        final_state: OrchestrationGraphState = await self._graph.ainvoke(initial_state)
        response = final_state.get("response")
        if response is None:
            raise RuntimeError("LangGraph orchestration completed without an aggregated response.")
        return response

    async def run_evaluation(
        self, submission: StartupSubmission | dict[str, object]
    ) -> FinalEvaluationResponse:
        """Execute the compiled two-phase graph and return validated `FinalEvaluationResponse`."""
        from app.agents.final_evaluation.schemas import FinalEvaluationResponse

        if self._topology != "two_phase":
            raise RuntimeError(
                f"run_evaluation() requires topology='two_phase', got {self._topology!r}."
            )
        original = (
            submission
            if isinstance(submission, StartupSubmission)
            else StartupSubmission.model_validate(submission)
        )
        initial_state = create_initial_state(
            original,
            policy=self._policy,
            now=self._clock(),
        )
        final_state: OrchestrationGraphState = await self._graph.ainvoke(initial_state)
        final_eval = final_state.get("final_evaluation")
        if final_eval is None:
            raise FinalEvaluationMissingError(
                "Two-phase graph completed without producing a final evaluation."
            )
        if not isinstance(final_eval, FinalEvaluationResponse):
            raise FinalEvaluationInvalidError(
                f"Expected FinalEvaluationResponse, received {type(final_eval).__name__}."
            )
        expected_eval_id = f"eval:{original.run_id}"
        if (
            final_eval.metadata.run_id != original.run_id
            or final_eval.metadata.evaluation_id != expected_eval_id
        ):
            raise FinalEvaluationInvalidError(
                "Final evaluation identifiers did not match the current request."
            )
        return final_eval
