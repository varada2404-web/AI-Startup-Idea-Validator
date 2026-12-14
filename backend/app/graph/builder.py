"""LangGraph StateGraph factory and shadow orchestrator facade."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent
from app.agents.market_analysis.agent import MarketAnalysisAgent
from app.agents.orchestrator.schemas import OrchestrationResponse, StartupSubmission
from app.agents.web_search.agent1_runner import Agent1Runner
from app.agents.web_search.search_executor import SearchExecutor
from app.graph.nodes import (
    make_agent1_node,
    make_agent2_node,
    make_agent3_node,
    make_aggregate_node,
)
from app.graph.policies import DEFAULT_EXECUTION_POLICY, GraphExecutionPolicy
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_AGGREGATE,
    route_after_agent1,
    route_after_agent2,
)
from app.graph.state import OrchestrationGraphState, create_initial_state
from app.providers.tavily import DEFAULT_TAVILY_MAX_RESULTS, TavilyProvider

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


def build_orchestration_graph(
    *,
    agent1_runner: Agent1Runner,
    agent2_agent: MarketAnalysisAgent,
    agent3_agent: CompetitorDiscoveryAgent,
    policy: GraphExecutionPolicy | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[], float] | None = None,
) -> Any:
    """Compile a sequential LangGraph StateGraph using injected existing agent instances.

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


class LangGraphAgentOrchestrator:
    """Shadow LangGraph orchestrator matching SequentialAgentOrchestrator's public interface."""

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
    ) -> None:
        self._policy = policy or DEFAULT_EXECUTION_POLICY
        self._clock = clock
        self._graph = build_orchestration_graph(
            agent1_runner=agent1_runner,
            agent2_agent=agent2_agent,
            agent3_agent=agent3_agent,
            policy=self._policy,
            clock=self._clock,
            sleep=sleep,
            jitter_fn=jitter_fn,
        )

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
