"""Stage 3A offline tests for bounded concurrent search inside Agent 3."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from app.agents.competitor_analysis.agent import (
    DEFAULT_MAX_CONCURRENT_SEARCHES,
    MAX_CONCURRENT_SEARCHES,
    MIN_CONCURRENT_SEARCHES,
    CompetitorDiscoveryAgent,
    _build_queries,
)
from app.agents.competitor_analysis.schemas import SourceExcerpt
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.agents.orchestrator.schemas import (
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.graph.builder import LangGraphAgentOrchestrator
from app.graph.policies import LIVE_EXECUTION_POLICY, GraphExecutionPolicy
from app.graph.state import create_initial_state
from app.providers.llm.competitor_analysis import (
    CompetitorAnalysisOutput,
    CompetitorClaimOutput,
    CompetitorProfileOutput,
)
from app.providers.llm.errors import ProviderFailure
from app.providers.search.base import SearchResult
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.contracts import ProviderError
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief

_FIXED_NOW = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)


def _search_result(
    *,
    url: str,
    title: str,
    text: str,
    query: str,
    category: str,
) -> SearchResult:
    return SearchResult(
        url=url,
        domain="acme.example",
        title=title,
        query=query,
        category=category,  # type: ignore[arg-type]
        text=text,
        snippet=text,
        retrieved_at=_FIXED_NOW,
        simulated=False,
    )


def _agent1_output() -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Independent shops struggle to forecast stock needs.",
            solution="A mobile inventory forecasting application.",
            target_customers=["Independent shop owners"],
            industry="Retail technology",
            business_model="Monthly subscription",
            target_geography="India",
            missing_information=[],
            assumptions=[],
        ),
        evidence_package=EvidencePackage.model_construct(
            total_sources_received=0,
            unique_sources=0,
            duplicate_sources=0,
            total_categories=0,
            categories=[],
        ),
        execution_metadata=type(
            "Agent1Metadata", (), {"overall_status": Agent1OverallStatus.SUCCESS}
        )(),
    )


def _agent2_output() -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=MarketAnalysisStatus.COMPLETED,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retailers"],
        ),
        evidence=[],
    )


def _submission(run_id: str = "stage3a-001") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI inventory forecasting platform for retail shops",
        target_geography="India",
        target_customer="Independent shop owners",
    )


class _SyncStub:
    def __init__(self, output: Any) -> None:
        self.output = output
        self.calls: list[Any] = []

    def run(self, request: Any) -> Any:
        self.calls.append(request)
        return self.output


class _RecordingCompetitorLLM:
    """Deterministic offline LLM stub returning source-grounded claims from input snippets."""

    def __init__(self) -> None:
        self.received_snippets: list[list[dict[str, Any]]] = []

    async def analyse(
        self,
        idea: str,
        snippets: list[dict[str, Any]],
        *,
        context: Any = None,
    ) -> CompetitorAnalysisOutput:
        self.received_snippets.append(snippets)
        official_sources = [
            s for s in snippets if "AcmeStock's official website is" in s["text"]
        ]
        product_sources = [
            s for s in snippets if "AcmeStock provides inventory forecasting" in s["text"]
        ]
        if not official_sources or not product_sources:
            return CompetitorAnalysisOutput(competitors=[], gap_analysis=[], summary="")
        official = official_sources[0]
        product = product_sources[0]
        product_excerpt = SourceExcerpt(
            source_id=product["source_id"],
            excerpt=product["text"],
            source_url=product["url"],
            source_title=product["title"],
        )
        official_excerpt = SourceExcerpt(
            source_id=official["source_id"],
            excerpt=official["text"],
            source_url=official["url"],
            source_title=official["title"],
        )
        claims = [
            CompetitorClaimOutput(
                field="offering",
                text=product["text"],
                claim_type="source_attributed",
                source_ids=[product["source_id"]],
                source_excerpts=[product_excerpt],
            ),
            CompetitorClaimOutput(
                field="official_website",
                text=official["text"],
                claim_type="source_attributed",
                source_ids=[official["source_id"]],
                source_excerpts=[official_excerpt],
            ),
        ]
        return CompetitorAnalysisOutput(
            competitors=[
                CompetitorProfileOutput(
                    name="AcmeStock",
                    url=product["url"],
                    official_url="https://acmestock.example/",
                    competitor_type="direct",
                    classification_basis=(
                        "Analytical inference: AcmeStock directly provides inventory forecasting "
                        "software for retail stores in India."
                    ),
                    claims=claims,
                )
            ],
            gap_analysis=[],
            summary="AcmeStock summary",
        )


def _rich_results_for_query(index: int, query: str, category: str) -> list[SearchResult]:
    """Return realistic per-query results including cross-query duplicates with URL variants."""
    official_text = "AcmeStock's official website is https://acmestock.example/"
    product_text = "AcmeStock provides inventory forecasting software for retail shops."
    if index == 0:
        return [
            _search_result(
                url="https://acmestock.example/",
                title="AcmeStock official website",
                text=official_text,
                query=query,
                category=category,
            ),
            _search_result(
                url="https://acmestock.example/products",
                title="AcmeStock inventory products",
                text=product_text,
                query=query,
                category=category,
            ),
        ]
    if index == 3:
        # Duplicate canonical identity with different trailing slash and category.
        return [
            _search_result(
                url="https://acmestock.example",
                title="AcmeStock official website",
                text=official_text,
                query=query,
                category=category,
            ),
            _search_result(
                url="https://beta.example/alt",
                title="BetaAlt",
                text="BetaAlt offers manual spreadsheet templates for small shop owners.",
                query=query,
                category=category,
            ),
        ]
    if index == 5:
        return [
            _search_result(
                url="https://reviews.example/acmestock",
                title="Retail Reviews",
                text="AcmeStock users report slow onboarding and high setup costs.",
                query=query,
                category=category,
            )
        ]
    return [
        _search_result(
            url=f"https://source{index}.example/page",
            title=f"Source {index}",
            text=f"Market snippet {index} mentioning inventory planning tools in India.",
            query=query,
            category=category,
        )
    ]


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


def test_max_concurrent_searches_defaults_to_1_and_validates_strictly():
    class _DummyProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            return []

    default_agent = CompetitorDiscoveryAgent(search_provider=_DummyProvider())  # type: ignore[arg-type]
    assert DEFAULT_MAX_CONCURRENT_SEARCHES == 1
    assert MIN_CONCURRENT_SEARCHES == 1
    assert MAX_CONCURRENT_SEARCHES == 4
    assert default_agent.max_concurrent_searches == 1

    for valid in (1, 2, 3, 4):
        agent = CompetitorDiscoveryAgent(
            search_provider=_DummyProvider(),  # type: ignore[arg-type]
            max_concurrent_searches=valid,
        )
        assert agent.max_concurrent_searches == valid

    for invalid in (True, False, 0, -1, 5, 10, 1.5, "3", None):
        with pytest.raises(ValueError, match="max_concurrent_searches"):
            CompetitorDiscoveryAgent(
                search_provider=_DummyProvider(),  # type: ignore[arg-type]
                max_concurrent_searches=invalid,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# A. Exact sequential parity (concurrency 1 vs concurrency 3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_exact_sequential_parity_between_concurrency_1_and_3_including_llm_attribution():
    idea = "AI inventory forecasting platform for retail shops"
    planned = _build_queries(idea, "India", "Independent shop owners")
    assert len(planned) == 6
    index_by_query = {q: idx for idx, (q, _cat) in enumerate(planned)}

    class _DeterministicProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            await asyncio.sleep(0)
            return _rich_results_for_query(index_by_query[query], query, category)

    llm_seq = _RecordingCompetitorLLM()
    llm_conc = _RecordingCompetitorLLM()

    agent_seq = CompetitorDiscoveryAgent(
        search_provider=_DeterministicProvider(),  # type: ignore[arg-type]
        llm_provider=llm_seq,  # type: ignore[arg-type]
        max_concurrent_searches=1,
    )
    agent_conc = CompetitorDiscoveryAgent(
        search_provider=_DeterministicProvider(),  # type: ignore[arg-type]
        llm_provider=llm_conc,  # type: ignore[arg-type]
        max_concurrent_searches=3,
    )

    report_seq = await agent_seq.run(
        idea, target_geography="India", target_customer="Independent shop owners"
    )
    report_conc = await agent_conc.run(
        idea, target_geography="India", target_customer="Independent shop owners"
    )

    assert report_conc.model_dump() == report_seq.model_dump()
    assert llm_conc.received_snippets == llm_seq.received_snippets
    assert len(report_conc.competitors) == 1
    assert report_conc.competitors[0].official_url == "https://acmestock.example/"
    assert len(report_conc.sources[0].occurrences) == 2


# ---------------------------------------------------------------------------
# B. Out-of-order completion (query 0 finishes last, query 5 finishes before 0)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_out_of_order_completion_preserves_exact_sequential_report_and_provenance():
    idea = "AI inventory forecasting platform for retail shops"
    planned = _build_queries(idea, "India", "Independent shop owners")
    index_by_query = {q: idx for idx, (q, _cat) in enumerate(planned)}

    # Event-driven completion schedule with concurrency=3:
    # Wave starts with {0, 1, 2}. Query 0 stays blocked until Query 5 completes!
    # Queries 2, 1, 3, 4, 5 complete in reverse/scrambled order before Query 0 finishes last.
    q2_done = asyncio.Event()
    q1_done = asyncio.Event()
    q3_done = asyncio.Event()
    q4_done = asyncio.Event()
    q5_done = asyncio.Event()
    completion_order: list[int] = []

    class _OutOfOrderProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            idx = index_by_query[query]
            if idx == 0:
                await asyncio.wait_for(q5_done.wait(), timeout=2.0)
            elif idx == 1:
                await asyncio.wait_for(q2_done.wait(), timeout=2.0)
            elif idx == 4:
                await asyncio.wait_for(q3_done.wait(), timeout=2.0)
            elif idx == 5:
                await asyncio.wait_for(q4_done.wait(), timeout=2.0)

            completion_order.append(idx)
            if idx == 2:
                q2_done.set()
            elif idx == 1:
                q1_done.set()
            elif idx == 3:
                q3_done.set()
            elif idx == 4:
                q4_done.set()
            elif idx == 5:
                q5_done.set()
            return _rich_results_for_query(idx, query, category)

    class _SequentialProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            return _rich_results_for_query(index_by_query[query], query, category)

    llm_seq = _RecordingCompetitorLLM()
    llm_ooo = _RecordingCompetitorLLM()

    report_seq = await CompetitorDiscoveryAgent(
        search_provider=_SequentialProvider(),  # type: ignore[arg-type]
        llm_provider=llm_seq,  # type: ignore[arg-type]
        max_concurrent_searches=1,
    ).run(idea, target_geography="India", target_customer="Independent shop owners")

    report_ooo = await CompetitorDiscoveryAgent(
        search_provider=_OutOfOrderProvider(),  # type: ignore[arg-type]
        llm_provider=llm_ooo,  # type: ignore[arg-type]
        max_concurrent_searches=3,
    ).run(idea, target_geography="India", target_customer="Independent shop owners")

    # Confirm genuinely out-of-order completion: query 5 finished before query 0, query 0 last.
    assert completion_order[-1] == 0
    assert completion_order.index(5) < completion_order.index(0)

    # Downstream report, source IDs, occurrences, URLs, queries_used, and LLM input match exactly.
    assert report_ooo.model_dump() == report_seq.model_dump()
    assert llm_ooo.received_snippets == llm_seq.received_snippets
    assert report_ooo.sources[0].url == "https://acmestock.example/"
    assert [occ.query for occ in report_ooo.sources[0].occurrences] == [
        planned[0][0],
        planned[3][0],
    ]
    assert report_ooo.search_queries_used == [q for q, _ in planned]


# ---------------------------------------------------------------------------
# C. Concurrency cap enforcement (max 3 simultaneous across 6 queries)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrency_cap_enforces_exact_max_3_simultaneous_across_6_queries():
    active = 0
    max_active = 0
    executed: list[str] = []
    reached_three = asyncio.Event()
    release_first_wave = asyncio.Event()

    class _BarrierProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            executed.append(query)
            try:
                if active == 3 and not reached_three.is_set():
                    reached_three.set()
                    release_first_wave.set()
                if not release_first_wave.is_set():
                    await asyncio.wait_for(release_first_wave.wait(), timeout=2.0)
                await asyncio.sleep(0)
                return []
            finally:
                active -= 1

    agent = CompetitorDiscoveryAgent(
        search_provider=_BarrierProvider(),  # type: ignore[arg-type]
        max_concurrent_searches=3,
    )
    report = await agent.run("AI inventory forecasting platform")

    assert reached_three.is_set() is True
    assert max_active == 3
    assert len(executed) == 6
    assert len(report.search_queries_used) == 6


# ---------------------------------------------------------------------------
# D. Partial query failures & unexpected programming errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_partial_query_failures_preserve_healthy_results_and_original_error_order():
    idea = "AI inventory forecasting platform for retail shops"
    planned = _build_queries(idea, "India", "Independent shop owners")
    index_by_query = {q: idx for idx, (q, _cat) in enumerate(planned)}

    q4_failed = asyncio.Event()

    class _PartialFailProvider:
        def __init__(self, *, scramble: bool) -> None:
            self._scramble = scramble

        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            idx = index_by_query[query]
            if idx == 1:
                if self._scramble:
                    # Ensure query 4 fails BEFORE query 1 fails so error ordering is tested!
                    await asyncio.wait_for(q4_failed.wait(), timeout=2.0)
                raise ProviderFailure(
                    ProviderError(
                        provider="tavily",
                        stage="search",
                        code="provider_unavailable",
                        message="q1 503",
                        retryable=True,
                    )
                )
            if idx == 4:
                q4_failed.set()
                raise httpx.ReadTimeout("q4 timed out")
            return _rich_results_for_query(idx, query, category)

    seq_report = await CompetitorDiscoveryAgent(
        search_provider=_PartialFailProvider(scramble=False),  # type: ignore[arg-type]
        max_concurrent_searches=1,
    ).run(idea, target_geography="India", target_customer="Independent shop owners")

    conc_report = await CompetitorDiscoveryAgent(
        search_provider=_PartialFailProvider(scramble=True),  # type: ignore[arg-type]
        max_concurrent_searches=3,
    ).run(idea, target_geography="India", target_customer="Independent shop owners")

    assert conc_report.model_dump() == seq_report.model_dump()
    assert conc_report.search_queries_used == [
        planned[0][0],
        planned[2][0],
        planned[3][0],
        planned[5][0],
    ]
    assert len(conc_report.errors) == 2
    assert planned[1][0] in conc_report.errors[0]
    assert planned[4][0] in conc_report.errors[1]
    assert len(conc_report.sources) == 5


@pytest.mark.asyncio
async def test_unexpected_programming_error_cancels_sibling_tasks_cleanly():
    started: list[int] = []
    cleaned_up: list[int] = []
    two_waiting = asyncio.Event()
    planned = _build_queries("AI inventory forecasting platform", None, None)
    index_by_query = {q: idx for idx, (q, _cat) in enumerate(planned)}

    class _BuggyProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            idx = index_by_query[query]
            started.append(idx)
            try:
                if idx in (0, 1):
                    if len([i for i in started if i in (0, 1)]) == 2:
                        two_waiting.set()
                    await asyncio.Future()
                await asyncio.wait_for(two_waiting.wait(), timeout=2.0)
                raise KeyError("unexpected programming bug")
            finally:
                cleaned_up.append(idx)

    agent = CompetitorDiscoveryAgent(
        search_provider=_BuggyProvider(),  # type: ignore[arg-type]
        max_concurrent_searches=3,
    )
    with pytest.raises(ExceptionGroup) as exc_info:
        await agent.run("AI inventory forecasting platform")

    assert any(isinstance(exc, KeyError) for exc in exc_info.value.exceptions)
    assert sorted(cleaned_up) == sorted(started)
    assert {0, 1, 2}.issubset(set(cleaned_up))


# ---------------------------------------------------------------------------
# E. Cancellation cleanup while multiple searches are in flight
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_external_cancellation_unwinds_all_in_flight_searches_before_exiting():
    started: list[str] = []
    cleaned_up: list[str] = []
    three_active = asyncio.Event()

    class _HangingProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            started.append(query)
            if len(started) == 3:
                three_active.set()
            try:
                await asyncio.Future()
            finally:
                cleaned_up.append(query)

    agent = CompetitorDiscoveryAgent(
        search_provider=_HangingProvider(),  # type: ignore[arg-type]
        max_concurrent_searches=3,
    )
    task = asyncio.create_task(agent.run("AI inventory forecasting platform"))
    await asyncio.wait_for(three_active.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(started) == 3
    assert cleaned_up == started or sorted(cleaned_up) == sorted(started)


# ---------------------------------------------------------------------------
# F. LangGraph timeout & cancellation regression with concurrent Agent 3
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_langgraph_agent3_timeout_unwinds_in_flight_searches_and_preserves_upstream():
    started: list[str] = []
    cleaned_up: list[str] = []
    three_active = asyncio.Event()

    class _SlowProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            started.append(query)
            if len(started) == 3:
                three_active.set()
            try:
                await asyncio.Future()
            finally:
                cleaned_up.append(query)

    # LIVE_EXECUTION_POLICY keeps agent3_max_retries=0; use tight agent3 timeout.
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=5.0,
        agent2_timeout_seconds=5.0,
        agent3_timeout_seconds=0.06,
        min_node_budget_seconds=0.01,
        agent1_max_retries=LIVE_EXECUTION_POLICY.agent1_max_retries,
        agent2_max_retries=LIVE_EXECUTION_POLICY.agent2_max_retries,
        agent3_max_retries=LIVE_EXECUTION_POLICY.agent3_max_retries,
    )
    a1_out = _agent1_output()
    a2_out = _agent2_output()
    agent3 = CompetitorDiscoveryAgent(
        search_provider=_SlowProvider(),  # type: ignore[arg-type]
        max_concurrent_searches=3,
    )

    orch = LangGraphAgentOrchestrator(
        agent1_runner=_SyncStub(a1_out),  # type: ignore[arg-type]
        agent2_agent=_SyncStub(a2_out),  # type: ignore[arg-type]
        agent3_agent=agent3,
        policy=policy,
    )
    final_state = await orch.graph.ainvoke(
        create_initial_state(_submission("stage3a-timeout"), policy=policy)
    )
    response = final_state["response"]

    # Every started in-flight search unwound cleanly before agent3_node returned.
    assert len(started) >= 1
    assert sorted(cleaned_up) == sorted(started)

    # Stage 2 timeout classification, upstream preservation, and zero retries intact.
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent2.output is a2_out
    assert response.agent3.status == AgentStatus.FAILED
    assert response.agent3.errors[0].code == "timeout"
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert final_state["agent3_attempts"] == 1
    assert final_state["execution_metadata"]["agent_retries"]["agent3"]["retries"] == 0


@pytest.mark.asyncio
async def test_langgraph_agent3_cancellation_propagates_and_unwinds_concurrent_searches():
    started: list[str] = []
    cleaned_up: list[str] = []
    three_active = asyncio.Event()

    class _HangingProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            started.append(query)
            if len(started) == 3:
                three_active.set()
            try:
                await asyncio.Future()
            finally:
                cleaned_up.append(query)

    orch = LangGraphAgentOrchestrator(
        agent1_runner=_SyncStub(_agent1_output()),  # type: ignore[arg-type]
        agent2_agent=_SyncStub(_agent2_output()),  # type: ignore[arg-type]
        agent3_agent=CompetitorDiscoveryAgent(
            search_provider=_HangingProvider(),  # type: ignore[arg-type]
            max_concurrent_searches=3,
        ),
        policy=LIVE_EXECUTION_POLICY,
    )
    task = asyncio.create_task(orch.run(_submission("stage3a-cancel")))
    await asyncio.wait_for(three_active.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(started) == 3
    assert sorted(cleaned_up) == sorted(started)


# ---------------------------------------------------------------------------
# G. Concurrent invocation isolation (same agent, shared graph, separate loops)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_agent3_invocations_and_shared_graph_remain_isolated():
    class _IdeaKeyedProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            await asyncio.sleep(0)
            if "Fintech" in query and category == "alternatives":
                raise RuntimeError("fintech-alt-error")
            tag = "fintech" if "Fintech" in query else ("health" if "Health" in query else "retail")
            return [
                _search_result(
                    url=f"https://{tag}.example/{abs(hash(query)) % 1000}",
                    title=f"{tag.title()} Result",
                    text=f"{tag.title()} snippet for {query}",
                    query=query,
                    category=category,
                )
            ]

    shared_agent = CompetitorDiscoveryAgent(
        search_provider=_IdeaKeyedProvider(),  # type: ignore[arg-type]
        max_concurrent_searches=3,
    )

    rep_fin, rep_health, rep_retail = await asyncio.gather(
        shared_agent.run("Fintech billing tool", target_geography="India"),
        shared_agent.run("Health clinic scheduler", target_geography="Germany"),
        shared_agent.run("Retail inventory helper", target_geography="United States"),
    )

    assert len(rep_fin.errors) == 1
    assert "Fintech billing tool" in rep_fin.errors[0]
    assert "fintech-alt-error" not in rep_fin.errors[0]
    assert all("fintech.example" in src.url for src in rep_fin.sources)

    assert rep_health.errors == []
    assert all("health.example" in src.url for src in rep_health.sources)

    assert rep_retail.errors == []
    assert all("retail.example" in src.url for src in rep_retail.sources)

    # Also verify through a shared compiled LangGraph orchestrator opting into concurrency=3.
    shared_orch = LangGraphAgentOrchestrator(
        agent1_runner=_SyncStub(_agent1_output()),  # type: ignore[arg-type]
        agent2_agent=_SyncStub(_agent2_output()),  # type: ignore[arg-type]
        agent3_agent=shared_agent,
        policy=LIVE_EXECUTION_POLICY,
    )
    sub_a = StartupSubmission(
        run_id="conc-a",
        idea="Fintech billing tool for small businesses",
        target_geography="India",
    )
    sub_b = StartupSubmission(
        run_id="conc-b",
        idea="Health clinic scheduler for independent doctors",
        target_geography="Germany",
    )
    res_a, res_b = await asyncio.gather(shared_orch.run(sub_a), shared_orch.run(sub_b))
    assert res_a.run_id == "conc-a"
    assert res_b.run_id == "conc-b"
    assert res_a.overall_status == OrchestrationStatus.SUCCEEDED
    assert res_b.overall_status == OrchestrationStatus.SUCCEEDED
    assert all("fintech.example" in src.url for src in res_a.agent3.output.sources)
    assert all("health.example" in src.url for src in res_b.agent3.output.sources)


def test_per_run_semaphore_does_not_leak_across_separate_event_loops():
    class _MinimalProvider:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            await asyncio.sleep(0)
            return []

    agent = CompetitorDiscoveryAgent(
        search_provider=_MinimalProvider(),  # type: ignore[arg-type]
        max_concurrent_searches=3,
    )
    # Run the same agent instance across two completely separate event loops.
    rep1 = asyncio.run(agent.run("AI tool loop one"))
    rep2 = asyncio.run(agent.run("AI tool loop two"))
    assert len(rep1.search_queries_used) == 6
    assert len(rep2.search_queries_used) == 6


# ---------------------------------------------------------------------------
# 6. Deterministic overlap & controlled-delay timing comparison
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_controlled_delay_overlap_comparison_concurrency_1_vs_3():
    """Demonstrate bounded overlap (2 waves vs 6 sequential calls) using fake delays."""
    delay_seconds = 0.04

    class _TimedFakeProvider:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.calls = 0

        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                await asyncio.sleep(delay_seconds)
                return []
            finally:
                self.active -= 1

    seq_provider = _TimedFakeProvider()
    t0 = time.monotonic()
    await CompetitorDiscoveryAgent(
        search_provider=seq_provider,  # type: ignore[arg-type]
        max_concurrent_searches=1,
    ).run("AI inventory forecasting platform")
    seq_elapsed = time.monotonic() - t0

    conc_provider = _TimedFakeProvider()
    t1 = time.monotonic()
    await CompetitorDiscoveryAgent(
        search_provider=conc_provider,  # type: ignore[arg-type]
        max_concurrent_searches=3,
    ).run("AI inventory forecasting platform")
    conc_elapsed = time.monotonic() - t1

    # Deterministic overlap invariant (independent of host jitter):
    assert seq_provider.calls == 6
    assert conc_provider.calls == 6
    assert seq_provider.max_active == 1
    assert conc_provider.max_active == 3

    # Controlled-delay comparison: 2 overlapped waves (~0.08s) complete strictly faster
    # than 6 sequential delays (~0.24s).
    assert conc_elapsed < seq_elapsed
