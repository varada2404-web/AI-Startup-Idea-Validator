"""Stage 3B offline tests for bounded concurrent search inside Agent 1's SearchExecutor."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import pytest

from app.agents.competitor_analysis.schemas import CompetitorReport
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
from app.agents.web_search.agent1_runner import Agent1Runner
from app.agents.web_search.idea_analyzer import IdeaAnalyzer
from app.agents.web_search.query_planner import QueryPlanner
from app.agents.web_search.search_executor import (
    DEFAULT_MAX_CONCURRENT_SEARCHES,
    MAX_CONCURRENT_SEARCHES,
    MIN_CONCURRENT_SEARCHES,
    SearchExecutor,
)
from app.graph.builder import (
    SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES,
    LangGraphAgentOrchestrator,
    build_shadow_agent1_search_executor,
)
from app.graph.policies import LIVE_EXECUTION_POLICY, GraphExecutionPolicy
from app.graph.state import create_initial_state
from app.providers.llm_router import LLMFallbackService
from app.providers.tavily import (
    TavilyAuthError,
    TavilyConfigError,
    TavilyProvider,
    TavilyRateLimitError,
    TavilySearchItem,
    TavilyTimeoutError,
    TavilyUnavailableError,
)
from app.schemas.agent1 import Agent1OverallStatus
from app.schemas.idea import StartupIdeaInput
from app.schemas.research import ResearchCategory, ResearchQuery, ResearchQueryPlan

_SENTINEL_KEY = "tvly-stage3b-test-sentinel"

_VALID_IDEA_BRIEF_JSON = json.dumps(
    {
        "problem": "Independent retail shops struggle with manual inventory forecasting.",
        "solution": "AI-powered demand forecasting and reorder alerts for small retail shops.",
        "target_customers": ["Independent retail shop owners"],
        "industry": "Retail Tech",
        "business_model": "B2B SaaS",
        "target_geography": "India",
        "missing_information": ["Willingness to pay"],
        "assumptions": ["Shops track daily POS sales"],
    }
)


def _sample_plan(prefix: str = "retail") -> ResearchQueryPlan:
    categories = list(ResearchCategory)
    queries: list[ResearchQuery] = []
    for cat in categories:
        for slot in (1, 2):
            queries.append(
                ResearchQuery(
                    category=cat,
                    query=f"{prefix} {cat.value} query {slot} India",
                    rationale=f"Collect {cat.value} evidence slot {slot}.",
                )
            )
    return ResearchQueryPlan(
        target_geography="India",
        industry="Retail Tech",
        queries=queries,
        research_gaps=["Unit economics"],
        assumptions_to_validate=["Monthly SaaS adoption"],
    )


class _StubLLMProvider:
    provider_name = "gemini"

    def __init__(self, plan: ResearchQueryPlan) -> None:
        self._plan_json = plan.model_dump_json()

    def get_model(self) -> str:
        return "fake-gemini-stage3b"

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[Any] | None = None,
        temperature: float = 0.2,
    ) -> str:
        if response_schema is not None and response_schema.__name__ == "IdeaBrief":
            return _VALID_IDEA_BRIEF_JSON
        return self._plan_json


def _build_agent1_runner(
    plan: ResearchQueryPlan,
    provider: TavilyProvider,
    *,
    max_concurrent_searches: int = DEFAULT_MAX_CONCURRENT_SEARCHES,
) -> Agent1Runner:
    llm_service = LLMFallbackService(
        primary_provider=_StubLLMProvider(plan),
        enable_fallback=False,
    )
    executor = SearchExecutor(
        provider=provider,
        max_concurrent_searches=max_concurrent_searches,
    )
    return Agent1Runner(
        idea_analyzer=IdeaAnalyzer(llm_service=llm_service),
        query_planner=QueryPlanner(llm_service=llm_service),
        search_executor=executor,
    )


def _sample_submission(run_id: str = "run-stage3b") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI inventory forecasting platform for independent retail shops in India",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )


def _agent2_output() -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=MarketAnalysisStatus.COMPLETED,
        market_overview=MarketOverview(
            industry="Retail Tech",
            sub_industry="Inventory SaaS",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retail shop owners"],
        ),
        evidence=[],
    )


def _agent3_output() -> CompetitorReport:
    return CompetitorReport(
        idea="AI inventory forecasting platform for independent retail shops in India",
        summary="Offline stub competitor report",
        search_queries_used=["query 1"],
        evidence_status="insufficient",
    )


class _SyncAgentStub:
    def __init__(self, output: Any) -> None:
        self.output = output
        self.calls: list[Any] = []

    def run(self, request: Any) -> Any:
        self.calls.append(request)
        return self.output


class _AsyncAgentStub:
    def __init__(self, output: Any) -> None:
        self.output = output
        self.calls: list[Any] = []

    async def run(self, idea: str, **kwargs: Any) -> Any:
        self.calls.append((idea, kwargs))
        return self.output


def _rich_items_for_index(idx: int) -> list[TavilySearchItem]:
    """Deterministic dataset exercising URL canonicalization and merge edge cases."""
    if idx == 0:
        return [
            TavilySearchItem(
                title="First-Seen Shared Report Title",
                url="http://www.shared.example.in/report/?utm_source=ads&ref=top",
                content="Original shared report content length fifty chars!",
                relevance_score=0.65,
                published_date=None,
                domain="shared.example.in",
            ),
            TavilySearchItem(
                title="Equal-Length First Winner",
                url="https://equal.example.in/article",
                content="ALPHA content with exact identical length of 50 ch",
                relevance_score=0.70,
                published_date="2025-01-10",
                domain="equal.example.in",
            ),
        ]
    if idx == 3:
        # Duplicate of idx=0 shared URL: longer content, higher score, later pub date, new cat.
        return [
            TavilySearchItem(
                title="Later Shared Title Must Not Overwrite",
                url="https://shared.example.in/report",
                content=(
                    "Much longer shared report content describing Indian retail inventory "
                    "forecasting adoption and margins across independent shops."
                ),
                relevance_score=0.92,
                published_date="2025-06-15",
                domain="shared.example.in",
            ),
            # Duplicate of idx=0 equal-length URL: exact same length (50) -> first-seen wins!
            TavilySearchItem(
                title="Equal-Length Second Loser",
                url="https://www.equal.example.in/article/",
                content="OMEGA content with exact identical length of 50 ch",
                relevance_score=0.60,
                published_date="2025-09-20",
                domain="equal.example.in",
            ),
        ]
    if idx == 7:
        # Third occurrence of shared URL with another date (2025-06-15 from idx=3 must win!).
        return [
            TavilySearchItem(
                title="Third Shared Occurrence",
                url="https://shared.example.in/report/?fbclid=xyz",
                content="Short duplicate text that is still above min length threshold.",
                relevance_score=0.50,
                published_date="2026-01-01",
                domain="shared.example.in",
            )
        ]
    return [
        TavilySearchItem(
            title=f"Unique Source {idx}",
            url=f"https://source{idx}.example.in/page",
            content=(
                f"Detailed retail forecasting research snippet number {idx} for India."
            ),
            relevance_score=round(0.4 + idx * 0.05, 2),
            published_date=f"2025-0{(idx % 9) + 1}-01",
            domain=f"source{idx}.example.in",
        )
    ]


# ---------------------------------------------------------------------------
# A. Configuration validation
# ---------------------------------------------------------------------------


def test_max_concurrent_searches_defaults_and_strict_validation():
    class _DummyProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

    default_exec = SearchExecutor(provider=_DummyProvider())
    assert DEFAULT_MAX_CONCURRENT_SEARCHES == 1
    assert MIN_CONCURRENT_SEARCHES == 1
    assert MAX_CONCURRENT_SEARCHES == 4
    assert SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES == 3
    assert default_exec.max_concurrent_searches == 1

    shadow_exec = build_shadow_agent1_search_executor(provider=_DummyProvider())
    assert shadow_exec.max_concurrent_searches == 3

    # Read-only property check
    with pytest.raises(AttributeError):
        shadow_exec.max_concurrent_searches = 2  # type: ignore[misc]

    for valid in (1, 2, 3, 4):
        ex = SearchExecutor(provider=_DummyProvider(), max_concurrent_searches=valid)
        assert ex.max_concurrent_searches == valid

    for invalid in (True, False, 0, -1, 5, 10, 1.5, "3", None):
        with pytest.raises(ValueError, match="max_concurrent_searches"):
            SearchExecutor(
                provider=_DummyProvider(),
                max_concurrent_searches=invalid,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# B. Exact sequential parity (concurrency 1 vs 3)
# ---------------------------------------------------------------------------


def test_exact_sequential_parity_search_report_evidence_and_agent1_response():
    plan = _sample_plan("parity")
    index_by_query = {q.query: idx for idx, q in enumerate(plan.queries)}

    class _ParityProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(
            self,
            query: str,
            *,
            max_results: int | None = None,
            search_depth: str | None = None,
        ) -> list[TavilySearchItem]:
            return _rich_items_for_index(index_by_query[query])

    startup_input = StartupIdeaInput(
        idea="AI inventory forecasting platform for independent retail shops in India",
        target_geography="India",
    )

    resp_seq = _build_agent1_runner(plan, _ParityProvider(), max_concurrent_searches=1).run(
        startup_input
    )
    resp_conc = _build_agent1_runner(plan, _ParityProvider(), max_concurrent_searches=3).run(
        startup_input
    )

    assert resp_conc.search_report.model_dump() == resp_seq.search_report.model_dump()
    assert resp_conc.evidence_package.model_dump() == resp_seq.evidence_package.model_dump()
    assert resp_conc.model_dump() == resp_seq.model_dump()

    # Verify first-seen merge invariants directly.
    shared = resp_conc.search_report.sources[0]
    assert shared.title == "First-Seen Shared Report Title"
    assert shared.url == "http://www.shared.example.in/report/?utm_source=ads&ref=top"
    assert shared.query == plan.queries[0].query
    assert shared.category == plan.queries[0].category
    assert shared.matched_queries == [
        plan.queries[0].query,
        plan.queries[3].query,
        plan.queries[7].query,
    ]
    assert shared.matched_categories == [
        plan.queries[0].category,
        plan.queries[3].category,
        plan.queries[7].category,
    ]
    assert shared.relevance_score == pytest.approx(0.92)
    assert shared.published_date == "2025-06-15"
    assert "Much longer shared report content" in shared.content

    equal = resp_conc.search_report.sources[1]
    assert equal.title == "Equal-Length First Winner"
    assert equal.content.startswith("ALPHA")
    assert equal.published_date == "2025-01-10"


# ---------------------------------------------------------------------------
# C. Out-of-order completion (later query finishes before query 0; query 0 last)
# ---------------------------------------------------------------------------


def test_out_of_order_completion_preserves_exact_sequential_provenance_and_errors():
    plan = _sample_plan("ooo")
    index_by_query = {q.query: idx for idx, q in enumerate(plan.queries)}
    later_queries_finished = threading.Event()
    completion_lock = threading.Lock()
    completion_order: list[int] = []

    class _OutOfOrderProvider(TavilyProvider):
        def __init__(self, *, scramble: bool) -> None:
            super().__init__(api_key=_SENTINEL_KEY)
            self._scramble = scramble

        def validate_config(self) -> None:
            return None

        def search(
            self,
            query: str,
            *,
            max_results: int | None = None,
            search_depth: str | None = None,
        ) -> list[TavilySearchItem]:
            idx = index_by_query[query]
            if self._scramble and idx == 0:
                # Hold query 0 until queries 1..9 have all completed (workers 2 and 3 drain them).
                assert later_queries_finished.wait(timeout=3.0)
            if idx in (2, 6):
                with completion_lock:
                    completion_order.append(idx)
                    if self._scramble and len(completion_order) >= len(plan.queries) - 1:
                        later_queries_finished.set()
                raise TavilyTimeoutError(f"timeout {idx}")

            result = _rich_items_for_index(idx)
            with completion_lock:
                completion_order.append(idx)
                if self._scramble and len(completion_order) >= len(plan.queries) - 1:
                    later_queries_finished.set()
            return result

    startup_input = StartupIdeaInput(
        idea="AI inventory forecasting platform for independent retail shops in India",
        target_geography="India",
    )

    resp_seq = _build_agent1_runner(
        plan, _OutOfOrderProvider(scramble=False), max_concurrent_searches=1
    ).run(startup_input)
    completion_order.clear()
    resp_ooo = _build_agent1_runner(
        plan, _OutOfOrderProvider(scramble=True), max_concurrent_searches=3
    ).run(startup_input)

    # Confirm genuinely out-of-order completion: query 9 finished before query 0, query 0 last.
    assert completion_order[-1] == 0
    assert completion_order.index(9) < completion_order.index(0)

    assert resp_ooo.search_report.model_dump() == resp_seq.search_report.model_dump()
    assert resp_ooo.evidence_package.model_dump() == resp_seq.evidence_package.model_dump()
    assert resp_ooo.model_dump() == resp_seq.model_dump()
    assert [err.query for err in resp_ooo.search_report.errors] == [
        plan.queries[2].query,
        plan.queries[6].query,
    ]


# ---------------------------------------------------------------------------
# D. Concurrency cap enforcement (exact max 3 active across 10 queries)
# ---------------------------------------------------------------------------


def test_concurrency_cap_enforces_exact_max_3_active_threads():
    plan = _sample_plan("cap")
    lock = threading.Lock()
    active = 0
    max_active = 0
    executed: list[str] = []
    barrier = threading.Barrier(3, timeout=3.0)
    barrier_passed = threading.Event()

    class _BarrierProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(
            self,
            query: str,
            *,
            max_results: int | None = None,
            search_depth: str | None = None,
        ) -> list[TavilySearchItem]:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                executed.append(query)
                should_barrier = not barrier_passed.is_set()
            try:
                if should_barrier:
                    try:
                        barrier.wait()
                    except threading.BrokenBarrierError:
                        pass
                    barrier_passed.set()
                return []
            finally:
                with lock:
                    active -= 1

    report = build_shadow_agent1_search_executor(provider=_BarrierProvider()).execute(plan)

    assert barrier_passed.is_set() is True
    assert max_active == 3
    assert active == 0
    assert len(executed) == len(plan.queries) == 10
    assert report.successful_queries == 10


# ---------------------------------------------------------------------------
# E. Partial failures (queries 1, 4, 8 fail out of order; healthy retained)
# ---------------------------------------------------------------------------


def test_partial_failures_preserve_healthy_results_and_original_error_order():
    plan = _sample_plan("partial")
    index_by_query = {q.query: idx for idx, q in enumerate(plan.queries)}
    q8_failed = threading.Event()

    class _PartialFailProvider(TavilyProvider):
        def __init__(self, *, scramble: bool) -> None:
            super().__init__(api_key=_SENTINEL_KEY)
            self._scramble = scramble

        def validate_config(self) -> None:
            return None

        def search(
            self,
            query: str,
            *,
            max_results: int | None = None,
            search_depth: str | None = None,
        ) -> list[TavilySearchItem]:
            idx = index_by_query[query]
            if idx == 1:
                if self._scramble:
                    assert q8_failed.wait(timeout=3.0)
                raise TavilyTimeoutError("q1 timeout")
            if idx == 4:
                raise TavilyRateLimitError("q4 429")
            if idx == 8:
                q8_failed.set()
                raise TavilyUnavailableError("q8 503")
            return _rich_items_for_index(idx)

    startup_input = StartupIdeaInput(
        idea="AI inventory forecasting platform for independent retail shops in India",
        target_geography="India",
    )

    resp_seq = _build_agent1_runner(
        plan, _PartialFailProvider(scramble=False), max_concurrent_searches=1
    ).run(startup_input)
    resp_conc = _build_agent1_runner(
        plan, _PartialFailProvider(scramble=True), max_concurrent_searches=3
    ).run(startup_input)

    assert resp_conc.model_dump() == resp_seq.model_dump()
    assert resp_conc.execution_metadata.overall_status == Agent1OverallStatus.PARTIAL_SUCCESS
    assert resp_conc.search_report.successful_queries == 7
    assert resp_conc.search_report.failed_queries == 3
    assert [(e.query, e.error_type) for e in resp_conc.search_report.errors] == [
        (plan.queries[1].query, "timeout"),
        (plan.queries[4].query, "rate_limit"),
        (plan.queries[8].query, "unavailable"),
    ]


# ---------------------------------------------------------------------------
# F. Total search failure + Stage 2B retry (zero worker overlap between attempts)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_total_search_failure_joins_workers_before_live_policy_retry_succeeds():
    plan = _sample_plan("retry")
    lock = threading.Lock()
    active_attempt1 = 0
    attempt1_calls = 0
    attempt2_calls = 0
    overlap_detected = False
    current_attempt = 1

    class _FailFirstAttemptProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(
            self,
            query: str,
            *,
            max_results: int | None = None,
            search_depth: str | None = None,
        ) -> list[TavilySearchItem]:
            nonlocal active_attempt1, attempt1_calls, attempt2_calls
            nonlocal overlap_detected, current_attempt
            with lock:
                attempt = current_attempt
                if attempt == 1:
                    active_attempt1 += 1
                    attempt1_calls += 1
                else:
                    if active_attempt1 > 0:
                        overlap_detected = True
                    attempt2_calls += 1

            try:
                if attempt == 1:
                    time.sleep(0.01)
                    raise TavilyUnavailableError("all attempt-1 queries failed")
                return [
                    TavilySearchItem(
                        title="Recovered source",
                        url=f"https://recovered.example.in/{abs(hash(query)) % 10000}",
                        content=(
                            "Recovered India retail demand forecasting evidence after retry."
                        ),
                        relevance_score=0.85,
                        domain="recovered.example.in",
                    )
                ]
            finally:
                if attempt == 1:
                    with lock:
                        active_attempt1 -= 1
                        if attempt1_calls == len(plan.queries) and active_attempt1 == 0:
                            current_attempt = 2

    provider = _FailFirstAttemptProvider()
    runner = _build_agent1_runner(
        plan,
        provider,
        max_concurrent_searches=SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES,
    )
    slept_delays: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        slept_delays.append(seconds)

    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=runner,
        agent2_agent=_SyncAgentStub(_agent2_output()),  # type: ignore[arg-type]
        agent3_agent=_AsyncAgentStub(_agent3_output()),  # type: ignore[arg-type]
        policy=LIVE_EXECUTION_POLICY,
        sleep=_fake_sleep,
    )

    state = create_initial_state(_sample_submission("run-retry"), policy=LIVE_EXECUTION_POLICY)
    final_state = await orchestrator.graph.ainvoke(state)
    response = final_state["response"]

    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent3.status == AgentStatus.SUCCEEDED
    assert overlap_detected is False
    assert active_attempt1 == 0
    assert attempt1_calls == len(plan.queries)
    assert attempt2_calls == len(plan.queries)

    retry_meta = final_state["execution_metadata"]["agent_retries"]["agent1"]
    assert retry_meta["attempts"] == 2
    assert retry_meta["retries"] == 1
    assert retry_meta["retry_reasons"] == ["provider_unavailable:backoff"]
    assert retry_meta["backoff_durations_seconds"] == slept_delays == [1.0]
    assert retry_meta["retry_stop_reason"] is None


# ---------------------------------------------------------------------------
# G. Auth & config failures (0 calls on config; stop_event halts queued on auth)
# ---------------------------------------------------------------------------


def test_config_failure_makes_zero_provider_calls():
    plan = _sample_plan("cfg")
    search_calls = 0

    class _MissingConfigProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key="")

        def validate_config(self) -> None:
            raise TavilyConfigError("TAVILY_API_KEY missing")

        def search(self, query: str, **kwargs: Any) -> list[TavilySearchItem]:
            nonlocal search_calls
            search_calls += 1
            return []

    with pytest.raises(TavilyConfigError):
        build_shadow_agent1_search_executor(provider=_MissingConfigProvider()).execute(plan)

    assert search_calls == 0


def test_auth_failure_sets_stop_event_blocks_queued_queries_and_joins_in_flight():
    plan = _sample_plan("auth")
    index_by_query = {q.query: idx for idx, q in enumerate(plan.queries)}
    stop_event = threading.Event()
    lock = threading.Lock()
    started: list[int] = []
    finished: list[int] = []
    active = 0
    three_started = threading.Event()
    release_siblings = threading.Event()

    class _AuthFailProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(
            self,
            query: str,
            *,
            max_results: int | None = None,
            search_depth: str | None = None,
        ) -> list[TavilySearchItem]:
            nonlocal active
            idx = index_by_query[query]
            with lock:
                started.append(idx)
                active += 1
                if len(started) == 3:
                    three_started.set()
            try:
                if idx == 0:
                    assert three_started.wait(timeout=3.0)
                    raise TavilyAuthError("401 unauthorized")
                assert release_siblings.wait(timeout=3.0)
                return []
            finally:
                with lock:
                    active -= 1
                    finished.append(idx)

    # Release in-flight siblings as soon as query 0 triggers stop_event.
    def _watcher() -> None:
        assert stop_event.wait(timeout=3.0)
        release_siblings.set()

    watcher = threading.Thread(target=_watcher, daemon=True)
    watcher.start()

    with pytest.raises(TavilyAuthError):
        build_shadow_agent1_search_executor(provider=_AuthFailProvider()).execute(
            plan, stop_event=stop_event
        )
    watcher.join(timeout=2.0)

    assert stop_event.is_set() is True
    assert active == 0
    assert sorted(started) == [0, 1, 2]
    assert sorted(finished) == [0, 1, 2]


def test_multiple_fatal_errors_select_lowest_query_index_deterministically():
    plan = _sample_plan("fatal-order")
    index_by_query = {q.query: idx for idx, q in enumerate(plan.queries)}
    q2_failed = threading.Event()

    class _DualFatalProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(self, query: str, **kwargs: Any) -> list[TavilySearchItem]:
            idx = index_by_query[query]
            if idx == 2:
                q2_failed.set()
                raise TavilyConfigError("idx 2 config")
            if idx == 0:
                assert q2_failed.wait(timeout=3.0)
                raise TavilyAuthError("idx 0 auth")
            return []

    # Even though query 2 failed first, query 0's TavilyAuthError must win deterministically.
    with pytest.raises(TavilyAuthError, match="idx 0 auth"):
        build_shadow_agent1_search_executor(provider=_DualFatalProvider()).execute(plan)


# ---------------------------------------------------------------------------
# H. Unexpected programming errors (KeyError / TypeError)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error_cls", [KeyError, TypeError])
def test_unexpected_programming_error_stops_queued_joins_workers_and_propagates(
    error_cls: type[Exception],
):
    plan = _sample_plan(f"bug-{error_cls.__name__}")
    index_by_query = {q.query: idx for idx, q in enumerate(plan.queries)}
    stop_event = threading.Event()
    lock = threading.Lock()
    started: list[int] = []
    finished: list[int] = []
    active = 0
    three_started = threading.Event()
    release_siblings = threading.Event()

    class _BugProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(self, query: str, **kwargs: Any) -> list[TavilySearchItem]:
            nonlocal active
            idx = index_by_query[query]
            with lock:
                started.append(idx)
                active += 1
                if len(started) == 3:
                    three_started.set()
            try:
                if idx == 1:
                    assert three_started.wait(timeout=3.0)
                    raise error_cls("simulated bug")
                assert release_siblings.wait(timeout=3.0)
                return []
            finally:
                with lock:
                    active -= 1
                    finished.append(idx)

    def _watcher() -> None:
        assert stop_event.wait(timeout=3.0)
        release_siblings.set()

    watcher = threading.Thread(target=_watcher, daemon=True)
    watcher.start()

    with pytest.raises(error_cls):
        build_shadow_agent1_search_executor(provider=_BugProvider()).execute(
            plan, stop_event=stop_event
        )
    watcher.join(timeout=2.0)

    assert stop_event.is_set() is True
    assert active == 0
    assert sorted(started) == [0, 1, 2]
    assert sorted(finished) == [0, 1, 2]


# ---------------------------------------------------------------------------
# I. Graph timeout (actual shadow LangGraph agent1_node + stop_event)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_langgraph_agent1_timeout_sets_stop_event_blocks_queued_and_skips_downstream():
    plan = _sample_plan("graph-timeout")
    lock = threading.Lock()
    started: list[str] = []
    finished: list[str] = []
    active = 0
    three_active = threading.Event()
    release_blocked = threading.Event()
    all_finished = threading.Event()

    class _BlockedProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(self, query: str, **kwargs: Any) -> list[TavilySearchItem]:
            nonlocal active
            with lock:
                started.append(query)
                active += 1
                if len(started) == 3:
                    three_active.set()
            try:
                assert release_blocked.wait(timeout=5.0)
                return []
            finally:
                with lock:
                    active -= 1
                    finished.append(query)
                    if active == 0 and len(finished) >= 3:
                        all_finished.set()

    runner = _build_agent1_runner(
        plan,
        _BlockedProvider(),
        max_concurrent_searches=SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES,
    )
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=0.08,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=0.01,
        agent1_max_retries=LIVE_EXECUTION_POLICY.agent1_max_retries,
        agent2_max_retries=LIVE_EXECUTION_POLICY.agent2_max_retries,
        agent3_max_retries=LIVE_EXECUTION_POLICY.agent3_max_retries,
    )
    a2_stub = _SyncAgentStub(_agent2_output())
    a3_stub = _AsyncAgentStub(_agent3_output())
    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=runner,
        agent2_agent=a2_stub,  # type: ignore[arg-type]
        agent3_agent=a3_stub,  # type: ignore[arg-type]
        policy=policy,
    )

    state = create_initial_state(_sample_submission("run-a1-timeout"), policy=policy)
    try:
        final_state = await orchestrator.graph.ainvoke(state)
    finally:
        # Always release blocked worker threads so no background threads leak.
        release_blocked.set()

    assert three_active.is_set() is True
    assert all_finished.wait(timeout=3.0) is True
    assert active == 0
    # Queued queries 3..9 must never have started because agent1_node set stop_event on timeout.
    assert len(started) == 3
    assert len(finished) == 3

    response = final_state["response"]
    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.errors[0].code == "timeout"
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.FAILED
    assert a2_stub.calls == []
    assert a3_stub.calls == []

    retry_meta = final_state["execution_metadata"]["agent_retries"]["agent1"]
    assert retry_meta["attempts"] == 1
    assert retry_meta["retries"] == 0
    assert retry_meta["retry_stop_reason"] == "sync_worker_timeout_unsafe"


# ---------------------------------------------------------------------------
# J. External cancellation of shadow LangGraph agent1_node
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_langgraph_agent1_external_cancellation_propagates_and_halts_queued_queries():
    plan = _sample_plan("graph-cancel")
    lock = threading.Lock()
    started: list[str] = []
    finished: list[str] = []
    active = 0
    loop = asyncio.get_running_loop()
    three_active_async = asyncio.Event()
    release_blocked = threading.Event()
    all_finished = threading.Event()

    class _CancelProvider(TavilyProvider):
        def __init__(self) -> None:
            super().__init__(api_key=_SENTINEL_KEY)

        def validate_config(self) -> None:
            return None

        def search(self, query: str, **kwargs: Any) -> list[TavilySearchItem]:
            nonlocal active
            with lock:
                started.append(query)
                active += 1
                if len(started) == 3:
                    loop.call_soon_threadsafe(three_active_async.set)
            try:
                assert release_blocked.wait(timeout=5.0)
                return []
            finally:
                with lock:
                    active -= 1
                    finished.append(query)
                    if active == 0 and len(finished) >= 3:
                        all_finished.set()

    runner = _build_agent1_runner(
        plan,
        _CancelProvider(),
        max_concurrent_searches=SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES,
    )
    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=runner,
        agent2_agent=_SyncAgentStub(_agent2_output()),  # type: ignore[arg-type]
        agent3_agent=_AsyncAgentStub(_agent3_output()),  # type: ignore[arg-type]
        policy=LIVE_EXECUTION_POLICY,
    )

    state = create_initial_state(_sample_submission("run-a1-cancel"), policy=LIVE_EXECUTION_POLICY)
    task = asyncio.create_task(orchestrator.graph.ainvoke(state))
    try:
        await asyncio.wait_for(three_active_async.wait(), timeout=3.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release_blocked.set()

    assert all_finished.wait(timeout=3.0) is True
    assert active == 0
    assert len(started) == 3
    assert len(finished) == 3


# ---------------------------------------------------------------------------
# K. Concurrent invocation isolation (separate stop events, results, metadata)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_agent1_invocations_isolate_results_errors_and_stop_events():
    def _make_orchestrator(tag: str, *, fail_auth: bool = False) -> tuple[
        LangGraphAgentOrchestrator, dict[str, int]
    ]:
        plan = _sample_plan(tag)
        lock = threading.Lock()
        stats = {"active": 0, "max_active": 0, "calls": 0}

        class _ScopedProvider(TavilyProvider):
            def __init__(self) -> None:
                super().__init__(api_key=_SENTINEL_KEY)

            def validate_config(self) -> None:
                return None

            def search(self, query: str, **kwargs: Any) -> list[TavilySearchItem]:
                with lock:
                    stats["calls"] += 1
                    stats["active"] += 1
                    stats["max_active"] = max(stats["max_active"], stats["active"])
                try:
                    time.sleep(0.01)
                    if fail_auth:
                        raise TavilyAuthError(f"{tag} auth failed")
                    if "query 2" in query and tag == "alpha":
                        raise TavilyTimeoutError("alpha q2 timeout")
                    return [
                        TavilySearchItem(
                            title=f"{tag} source for {query}",
                            url=f"https://{tag}.example.in/{abs(hash(query)) % 10000}",
                            content=(
                                f"Isolated research content exclusively for {tag} query {query}."
                            ),
                            relevance_score=0.8,
                            domain=f"{tag}.example.in",
                        )
                    ]
                finally:
                    with lock:
                        stats["active"] -= 1

        runner = _build_agent1_runner(
            plan,
            _ScopedProvider(),
            max_concurrent_searches=SHADOW_AGENT1_MAX_CONCURRENT_SEARCHES,
        )
        orch = LangGraphAgentOrchestrator(
            agent1_runner=runner,
            agent2_agent=_SyncAgentStub(_agent2_output()),  # type: ignore[arg-type]
            agent3_agent=_AsyncAgentStub(_agent3_output()),  # type: ignore[arg-type]
            policy=LIVE_EXECUTION_POLICY,
        )
        return orch, stats

    orch_alpha, stats_alpha = _make_orchestrator("alpha")
    orch_beta, stats_beta = _make_orchestrator("beta")
    orch_gamma, stats_gamma = _make_orchestrator("gamma", fail_auth=True)

    res_alpha, res_beta, res_gamma = await asyncio.gather(
        orch_alpha.run(_sample_submission("iso-alpha")),
        orch_beta.run(_sample_submission("iso-beta")),
        orch_gamma.run(_sample_submission("iso-gamma")),
    )

    assert res_alpha.run_id == "iso-alpha"
    assert res_beta.run_id == "iso-beta"
    assert res_gamma.run_id == "iso-gamma"

    # Alpha: partial search success -> Agent 1 succeeded, all sources belong to alpha.
    assert res_alpha.overall_status == OrchestrationStatus.SUCCEEDED
    assert res_alpha.agent1.output is not None
    assert res_alpha.agent1.output.execution_metadata.overall_status == (
        Agent1OverallStatus.PARTIAL_SUCCESS
    )
    assert res_alpha.agent1.output.search_report.failed_queries == 5
    assert all("alpha.example.in" in s.url for s in res_alpha.agent1.output.search_report.sources)
    assert 1 <= stats_alpha["max_active"] <= 3

    # Beta: clean success, zero contamination from alpha's errors or gamma's auth stop_event.
    assert res_beta.overall_status == OrchestrationStatus.SUCCEEDED
    assert res_beta.agent1.output is not None
    assert res_beta.agent1.output.execution_metadata.overall_status == Agent1OverallStatus.SUCCESS
    assert res_beta.agent1.output.search_report.failed_queries == 0
    assert all("beta.example.in" in s.url for s in res_beta.agent1.output.search_report.sources)
    assert 1 <= stats_beta["max_active"] <= 3

    # Gamma: auth failure halted queued work without affecting alpha or beta.
    assert res_gamma.overall_status == OrchestrationStatus.FAILED
    assert res_gamma.agent1.status == AgentStatus.FAILED
    assert res_gamma.agent2.status == AgentStatus.SKIPPED
    assert res_gamma.agent3.status == AgentStatus.SKIPPED
    assert stats_gamma["calls"] <= 3


# ---------------------------------------------------------------------------
# L. Controlled-delay overlap test (concurrency 1 vs 3)
# ---------------------------------------------------------------------------


def test_controlled_delay_overlap_comparison_concurrency_1_vs_3():
    plan = _sample_plan("perf")
    delay_seconds = 0.03

    def _run_with_cap(cap: int) -> tuple[float, int, int]:
        lock = threading.Lock()
        active = 0
        max_active = 0
        calls = 0

        class _DelayedProvider(TavilyProvider):
            def __init__(self) -> None:
                super().__init__(api_key=_SENTINEL_KEY)

            def validate_config(self) -> None:
                return None

            def search(self, query: str, **kwargs: Any) -> list[TavilySearchItem]:
                nonlocal active, max_active, calls
                with lock:
                    calls += 1
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(delay_seconds)
                    return []
                finally:
                    with lock:
                        active -= 1

        started = time.perf_counter()
        SearchExecutor(
            provider=_DelayedProvider(),
            max_concurrent_searches=cap,
        ).execute(plan)
        elapsed = time.perf_counter() - started
        return elapsed, max_active, calls

    seq_elapsed, seq_max_active, seq_calls = _run_with_cap(1)
    conc_elapsed, conc_max_active, conc_calls = _run_with_cap(3)

    assert seq_calls == conc_calls == 10
    assert seq_max_active == 1
    assert conc_max_active == 3
    assert conc_elapsed < seq_elapsed
