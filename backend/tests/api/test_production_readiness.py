"""Production-readiness & stabilization tests for hybrid LangGraph cutover and reliability."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.config.settings import ApplicationConfig
from app.graph.builder import LangGraphAgentOrchestrator
from app.graph.policies import (
    DEMO_EXECUTION_POLICY,
    LIVE_EXECUTION_POLICY,
    ErrorCategory,
    classify_exception,
)
from app.main import (
    create_app,
    get_agent1_runner,
    get_market_analysis_agent,
    get_sequential_agent_orchestrator,
)
from app.providers.gemini import GeminiAuthError, GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.llm_router import LLMAllProvidersFailedError, LLMFallbackService
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief

IDEA = "A mobile inventory forecasting app for independent retail shops in India."


def _stub_agent1_output() -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Manual inventory tracking causes stockouts.",
            solution="Mobile demand forecasting app.",
            target_customers=["Independent retail shop owners"],
            industry="Retail technology",
            business_model="Monthly SaaS subscription",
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


def _stub_agent2_output(
    status_value: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
) -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=status_value,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retailers"],
        ),
        evidence=[],
    )


def test_orchestrator_endpoint_uses_hybrid_langgraph_in_demo_and_live(
    tmp_path, monkeypatch
) -> None:
    observed: list[dict[str, Any]] = []
    original_init = LangGraphAgentOrchestrator.__init__

    def spy_init(self, *, agent1_runner, agent2_agent, agent3_agent, policy=None, **kwargs):
        observed.append(
            {
                "policy": policy,
                "agent1_concurrency": getattr(
                    getattr(agent1_runner, "_search_executor", None),
                    "max_concurrent_searches",
                    None,
                ),
                "agent3_concurrency": getattr(agent3_agent, "max_concurrent_searches", None),
            }
        )
        original_init(
            self,
            agent1_runner=agent1_runner,
            agent2_agent=agent2_agent,
            agent3_agent=agent3_agent,
            policy=policy,
            **kwargs,
        )

    monkeypatch.setattr(LangGraphAgentOrchestrator, "__init__", spy_init)

    # 1. DEMO mode -> DEMO_EXECUTION_POLICY (0/0/0) and bounded internal concurrency 3.
    demo_app = create_app(
        tmp_path / "demo-cutover.sqlite3",
        config=ApplicationConfig(mode="demo", max_concurrent_provider_calls=4),
    )
    with TestClient(demo_app) as client:
        resp = client.post(
            "/api/v1/orchestrator/run",
            json={"idea": IDEA, "target_geography": "India"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["overall_status"] == "succeeded"
    assert len(observed) == 1
    assert observed[0]["policy"] == DEMO_EXECUTION_POLICY
    assert observed[0]["agent1_concurrency"] == 3
    assert observed[0]["agent3_concurrency"] == 3

    # 2. LIVE mode -> LIVE_EXECUTION_POLICY (1/0/0) and concurrency clamped to config limit (2).
    class _FakeSharedSearch:
        async def search(self, query, category, round_number):
            del query, category, round_number
            return []

        async def aclose(self):
            return None

    class _FakeGeminiComp:
        def __init__(self, _config):
            self.closed = False

        async def analyse(self, idea, snippets, *, context=None):
            del idea, snippets, context
            from app.providers.llm.competitor_analysis import CompetitorAnalysisOutput

            return CompetitorAnalysisOutput()

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(
        "app.providers.llm.competitor_analysis.GeminiCompetitorAnalysisProvider",
        _FakeGeminiComp,
    )
    monkeypatch.setattr(
        "app.staging_main.create_search_provider",
        lambda _cfg: _FakeSharedSearch(),
    )
    monkeypatch.setattr(
        "app.staging_main.create_idea_understanding_provider",
        lambda _cfg: object(),
    )
    live_config = ApplicationConfig(
        mode="live",
        gemini_api_key="test-key",
        tavily_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        max_concurrent_provider_calls=2,
    )
    live_app = create_app(tmp_path / "live-cutover.sqlite3", config=live_config)
    live_app.dependency_overrides[get_agent1_runner] = lambda: type(
        "FakeA1", (), {"run": lambda self, _req: _stub_agent1_output()}
    )()
    live_app.dependency_overrides[get_market_analysis_agent] = lambda: type(
        "FakeA2", (), {"run": lambda self, _req: _stub_agent2_output()}
    )()

    with TestClient(live_app) as client:
        live_resp = client.post(
            "/api/v1/orchestrator/run",
            json={"idea": IDEA, "target_geography": "India"},
        )
    assert live_resp.status_code == 200
    assert len(observed) == 2
    assert observed[1]["policy"] == LIVE_EXECUTION_POLICY
    assert observed[1]["agent3_concurrency"] == 2


@pytest.mark.asyncio
async def test_live_orchestrator_enforces_max_active_live_runs_and_releases_slot(
    tmp_path, monkeypatch
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class _SlowOrchestrator:
        async def run(self, submission):
            started.set()
            await release.wait()
            from app.agents.orchestrator.schemas import (
                AgentResult,
                AgentStatus,
                OrchestrationResponse,
                OrchestrationStatus,
            )

            return OrchestrationResponse(
                run_id=submission.run_id,
                submission=submission,
                agent1=AgentResult(status=AgentStatus.SUCCEEDED, output=_stub_agent1_output()),
                agent2=AgentResult(status=AgentStatus.SUCCEEDED, output=_stub_agent2_output()),
                agent3=AgentResult(
                    status=AgentStatus.SUCCEEDED,
                    output=CompetitorReport(
                        idea=submission.idea,
                        search_queries_used=["q"],
                        evidence_status="insufficient",
                    ),
                ),
                overall_status=OrchestrationStatus.SUCCEEDED,
            )

    monkeypatch.setattr("app.staging_main.create_search_provider", lambda _cfg: object())
    monkeypatch.setattr(
        "app.staging_main.create_idea_understanding_provider", lambda _cfg: object()
    )
    live_config = ApplicationConfig(
        mode="live",
        gemini_api_key="test-key",
        tavily_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        max_active_live_runs=1,
    )
    live_app = create_app(tmp_path / "live-limit-orch.sqlite3", config=live_config)
    live_app.dependency_overrides[get_sequential_agent_orchestrator] = lambda: _SlowOrchestrator()

    transport = httpx.ASGITransport(app=live_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        first_task = asyncio.create_task(
            client.post(
                "/api/v1/orchestrator/run",
                json={"run_id": "live-1", "idea": IDEA, "target_geography": "India"},
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Second concurrent LIVE orchestration must be rejected with HTTP 429.
        second_resp = await client.post(
            "/api/v1/orchestrator/run",
            json={"run_id": "live-2", "idea": IDEA, "target_geography": "India"},
        )
        assert second_resp.status_code == 429
        assert second_resp.json()["error"]["code"] == "live_run_limit"

        # Cross-endpoint admission control: /api/v1/validations must also respect the active slot.
        validation_resp = await client.post(
            "/api/v1/validations",
            json={"idea": IDEA},
        )
        assert validation_resp.status_code == 429
        assert validation_resp.json()["error"]["code"] == "live_run_limit"

        release.set()
        first_resp = await first_task
        assert first_resp.status_code == 200
        assert live_app.state.active_live_orchestrations == 0

        # Once released, a subsequent LIVE request succeeds cleanly.
        third_resp = await client.post(
            "/api/v1/orchestrator/run",
            json={"run_id": "live-3", "idea": IDEA, "target_geography": "India"},
        )
        assert third_resp.status_code == 200


@pytest.mark.asyncio
async def test_concurrent_demo_orchestrations_remain_isolated(tmp_path) -> None:
    demo_app = create_app(tmp_path / "demo-concurrent.sqlite3", config=ApplicationConfig())
    transport = httpx.ASGITransport(app=demo_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp_a, resp_b = await asyncio.gather(
            client.post(
                "/api/v1/orchestrator/run",
                json={"run_id": "run-alpha", "idea": IDEA, "target_geography": "India"},
            ),
            client.post(
                "/api/v1/orchestrator/run",
                json={
                    "run_id": "run-beta",
                    "idea": "A scheduling platform for dental clinics across Germany.",
                    "target_geography": "Germany",
                },
            ),
        )

    assert resp_a.status_code == 200
    assert resp_b.status_code == 200
    body_a = resp_a.json()
    body_b = resp_b.json()
    assert body_a["run_id"] == "run-alpha"
    assert body_b["run_id"] == "run-beta"
    assert body_a["submission"]["target_geography"] == "India"
    assert body_b["submission"]["target_geography"] == "Germany"
    assert body_a["overall_status"] == "succeeded"
    assert body_b["overall_status"] == "succeeded"


def test_competitors_endpoint_closes_llm_provider_and_sanitizes_503(
    tmp_path, monkeypatch
) -> None:
    closed_providers: list[object] = []
    shared_search_closed = 0

    class _FakeSharedSearch:
        def __init__(self, *, should_raise: bool = False):
            self.should_raise = should_raise

        async def search(self, query, category, round_number):
            del query, category, round_number
            if self.should_raise:
                raise KeyError("secret-provider-token-12345")
            return []

        async def aclose(self):
            nonlocal shared_search_closed
            shared_search_closed += 1

    class _FakeGeminiComp:
        def __init__(self, _config):
            self.closed = False

        async def analyse(self, idea, snippets, *, context=None):
            del idea, snippets, context
            from app.providers.llm.competitor_analysis import CompetitorAnalysisOutput

            return CompetitorAnalysisOutput()

        async def aclose(self):
            self.closed = True
            closed_providers.append(self)

    fake_search = _FakeSharedSearch(should_raise=False)
    monkeypatch.setattr(
        "app.providers.llm.competitor_analysis.GeminiCompetitorAnalysisProvider",
        _FakeGeminiComp,
    )
    monkeypatch.setattr("app.staging_main.create_search_provider", lambda _cfg: fake_search)
    monkeypatch.setattr(
        "app.staging_main.create_idea_understanding_provider", lambda _cfg: object()
    )

    live_config = ApplicationConfig(
        mode="live",
        gemini_api_key="test-key",
        tavily_api_key="test-key",
        gemini_model="gemini-2.5-flash",
    )
    live_app = create_app(tmp_path / "competitors-lifecycle.sqlite3", config=live_config)

    with TestClient(live_app) as client:
        ok_resp = client.post("/api/v1/competitors", json={"idea": IDEA})
        assert ok_resp.status_code == 200
        assert len(closed_providers) == 1
        assert closed_providers[0].closed is True
        assert shared_search_closed == 0

        # Unexpected exception must return sanitized 503 AND still close per-request llm_provider.
        fake_search.should_raise = True
        err_resp = client.post("/api/v1/competitors", json={"idea": IDEA})
        assert err_resp.status_code == 503
        assert err_resp.json()["error"]["code"] == "competitor_search_failed"
        assert "secret-provider-token-12345" not in err_resp.text
        assert len(closed_providers) == 2
        assert closed_providers[1].closed is True
        assert shared_search_closed == 0

    assert shared_search_closed == 1


def test_gemini_auth_error_classified_non_retryable_and_sync_clients_closed() -> None:
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.side_effect = genai_errors.ClientError(
        401, {"error": {"message": "API_KEY_INVALID"}}
    )

    with patch("app.providers.gemini.genai.Client", return_value=mock_gemini_client):
        provider = GeminiProvider(api_key="bad-key", model="gemini-2.5-flash")
        with pytest.raises(GeminiAuthError) as raised:
            provider.generate_json("test prompt")

    mock_gemini_client.close.assert_called_once()
    classification = classify_exception(raised.value)
    assert classification.category == ErrorCategory.CONFIG_OR_AUTH
    assert classification.retryable is False
    assert classification.retry_hint == "none"

    # When both Gemini (401 auth error) and Groq (config error) fail, router records auth_error.
    class _BrokenGemini:
        provider_name = "gemini"

        def get_model(self) -> str:
            return "gemini-2.5-flash"

        def generate_json(self, **_kwargs: Any) -> str:
            raise GeminiAuthError("Gemini API authentication failed.")

    class _MissingGroq(GroqProvider):
        def __init__(self) -> None:
            super().__init__(api_key="")

    router = LLMFallbackService(
        primary_provider=_BrokenGemini(),
        fallback_provider=_MissingGroq(),
        enable_fallback=True,
    )
    with pytest.raises(LLMAllProvidersFailedError) as all_failed:
        router.generate_structured(
            prompt="hello",
            system_instruction="return json",
            response_schema=IdeaBrief,
        )
    assert all_failed.value.attempts == [
        {"provider": "gemini", "error_type": "auth_error"},
        {"provider": "groq", "error_type": "config_error"},
    ]
    batch_classification = classify_exception(all_failed.value)
    assert batch_classification.category == ErrorCategory.CONFIG_OR_AUTH
    assert batch_classification.retryable is False

    # Verify GroqProvider also closes its per-call sync client cleanly.
    mock_groq_client = MagicMock()
    mock_groq_client.chat.completions.create.return_value = type(
        "Completion",
        (),
        {
            "choices": [
                type("Choice", (), {"message": type("Msg", (), {"content": '{"ok": true}'})()})()
            ]
        },
    )()
    with patch("app.providers.groq.Groq", return_value=mock_groq_client):
        groq_provider = GroqProvider(api_key="test-groq-key")
        assert groq_provider.generate_json("hello") == '{"ok": true}'
    mock_groq_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_live_admission_slot_releases_on_cancellation_and_429_skips_provider_init(
    tmp_path, monkeypatch
) -> None:
    started = asyncio.Event()
    provider_inits = 0

    class _CountingGeminiComp:
        def __init__(self, _config):
            nonlocal provider_inits
            provider_inits += 1

        async def analyse(self, idea, snippets, *, context=None):
            del idea, snippets, context
            from app.providers.llm.competitor_analysis import CompetitorAnalysisOutput

            return CompetitorAnalysisOutput()

        async def aclose(self):
            return None

    class _HangingAgent3Search:
        async def search(self, query, category, round_number):
            del query, category, round_number
            started.set()
            await asyncio.sleep(30.0)
            return []

        async def aclose(self):
            return None

    monkeypatch.setattr(
        "app.providers.llm.competitor_analysis.GeminiCompetitorAnalysisProvider",
        _CountingGeminiComp,
    )
    monkeypatch.setattr(
        "app.staging_main.create_search_provider",
        lambda _cfg: _HangingAgent3Search(),
    )
    monkeypatch.setattr(
        "app.staging_main.create_idea_understanding_provider", lambda _cfg: object()
    )
    live_config = ApplicationConfig(
        mode="live",
        gemini_api_key="test-key",
        tavily_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        max_active_live_runs=1,
    )
    live_app = create_app(tmp_path / "live-cancel-slot.sqlite3", config=live_config)
    live_app.dependency_overrides[get_agent1_runner] = lambda: type(
        "FakeA1", (), {"run": lambda self, _req: _stub_agent1_output()}
    )()
    live_app.dependency_overrides[get_market_analysis_agent] = lambda: type(
        "FakeA2", (), {"run": lambda self, _req: _stub_agent2_output()}
    )()

    transport = httpx.ASGITransport(app=live_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        in_flight = asyncio.create_task(
            client.post(
                "/api/v1/orchestrator/run",
                json={"run_id": "cancel-me", "idea": IDEA, "target_geography": "India"},
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert provider_inits == 1

        # Second request must fail with 429 BEFORE constructing GeminiCompetitorAnalysisProvider.
        rejected = await client.post(
            "/api/v1/orchestrator/run",
            json={"run_id": "rejected-429", "idea": IDEA, "target_geography": "India"},
        )
        assert rejected.status_code == 429
        assert rejected.json()["error"]["code"] == "live_run_limit"
        assert provider_inits == 1

        # Cancel the in-flight request and verify the admission slot is released cleanly.
        in_flight.cancel()
        with pytest.raises(asyncio.CancelledError):
            await in_flight
        await asyncio.sleep(0.05)
        assert live_app.state.active_live_orchestrations == 0


def test_sync_tavily_provider_enforces_process_wide_concurrency_semaphore(
    tmp_path, monkeypatch
) -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from app.main import get_tavily_provider
    from app.providers.tavily import BoundedSyncSearchProvider, TavilySearchItem

    monkeypatch.setattr("app.staging_main.create_search_provider", lambda _cfg: object())
    monkeypatch.setattr(
        "app.staging_main.create_idea_understanding_provider", lambda _cfg: object()
    )
    live_config = ApplicationConfig(
        mode="live",
        gemini_api_key="test-key",
        tavily_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        max_concurrent_provider_calls=2,
    )
    live_app = create_app(tmp_path / "sync-sem.sqlite3", config=live_config)

    active = 0
    peak = 0
    lock = threading.Lock()

    class _SlowSyncTavily:
        def validate_config(self) -> None:
            return None

        def search(self, query: str, *, max_results=None, search_depth=None):
            del query, max_results, search_depth
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.08)
            finally:
                with lock:
                    active -= 1
            return [
                TavilySearchItem(
                    title="Result",
                    url="https://example.com/r",
                    content="A valid search snippet with sufficient length for testing.",
                )
            ]

    monkeypatch.setattr("app.main.TavilyProvider", _SlowSyncTavily)
    fake_request = SimpleNamespace(app=live_app)
    bounded_provider = get_tavily_provider(fake_request)
    assert isinstance(bounded_provider, BoundedSyncSearchProvider)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(bounded_provider.search, f"query-{i}") for i in range(6)]
        for fut in futures:
            assert len(fut.result()) == 1

    assert peak <= 2


def test_legacy_search_endpoints_disabled_in_demo_and_deprecated_in_openapi(
    tmp_path, monkeypatch
) -> None:
    from app.agents.web_search.legacy_tavily_agent import SearchError, TavilySearchAgent

    constructed = False

    def _forbid_init(*_args, **_kwargs):
        nonlocal constructed
        constructed = True
        raise AssertionError("TavilySearchAgent must not be instantiated in DEMO mode")

    monkeypatch.setattr("app.api.legacy_search.TavilySearchAgent", _forbid_init)
    demo_app = create_app(tmp_path / "legacy-demo-gate.sqlite3", config=ApplicationConfig())

    with TestClient(demo_app) as client:
        resp_multi = client.post("/api/search", json={"idea": "AI resume screener"})
        resp_single = client.post("/api/search/single", json={"query": "AI market size"})
        openapi = client.get("/openapi.json").json()["paths"]

    assert resp_multi.status_code == 503
    assert "DEMO mode" in resp_multi.json()["detail"]
    assert resp_single.status_code == 503
    assert "DEMO mode" in resp_single.json()["detail"]
    assert constructed is False
    assert openapi["/api/search"]["post"].get("deprecated") is True
    assert openapi["/api/search/single"]["post"].get("deprecated") is True

    # Verify TavilySearchAgent does not leak raw provider exception text into SearchError.
    agent = TavilySearchAgent(api_key="tvly-test-key")
    fake_client = MagicMock()
    fake_client.search.side_effect = RuntimeError("secret-token=tvly-leak-999")
    agent._client = fake_client
    with pytest.raises(SearchError) as exc_info:
        agent.search_single("test query", max_results=1)
    assert "tvly-leak-999" not in str(exc_info.value)


def test_gemini_wire_schemas_omit_additional_properties_and_enforce_local_strictness() -> None:
    from types import SimpleNamespace

    from google.genai import _transformers as genai_transformers

    from app.providers.llm.competitor_analysis import (
        CompetitorAnalysisOutput,
        GeminiCompetitorAnalysisProvider,
    )
    from app.providers.llm.errors import ProviderFailure
    from app.providers.llm.gemini import (
        GeminiIdeaBriefOutput,
        GeminiIdeaUnderstandingProvider,
    )

    comp_schema = genai_transformers.t_schema(None, CompetitorAnalysisOutput).model_dump(
        exclude_none=True
    )
    brief_schema = genai_transformers.t_schema(None, GeminiIdeaBriefOutput).model_dump(
        exclude_none=True
    )
    assert "additional_properties" not in str(comp_schema)
    assert "additional_properties" not in str(brief_schema)

    live_cfg = ApplicationConfig(
        mode="live",
        gemini_api_key="test-key",
        tavily_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
    )
    assert live_cfg.competitor_analysis_max_output_tokens == 8192

    # Local parsers must still strictly reject unexpected keys.
    comp_provider = GeminiCompetitorAnalysisProvider(live_cfg, client=object())
    with pytest.raises(ProviderFailure) as comp_extra:
        comp_provider._parse(
            SimpleNamespace(
                parsed=None,
                text='{"competitors": [], "gap_analysis": [], "summary": "", "unexpected": 1}',
            )
        )
    assert comp_extra.value.error.code == "malformed_response"

    # Truncated MAX_TOKENS response must be detected cleanly as incomplete_response.
    truncated = SimpleNamespace(
        parsed=None,
        text='{"competitors": [',
        candidates=[SimpleNamespace(finish_reason="FinishReason.MAX_TOKENS")],
    )
    assert comp_provider._response_is_incomplete(truncated) is True

    brief_provider = GeminiIdeaUnderstandingProvider(live_cfg, client=object())
    with pytest.raises(ProviderFailure) as brief_extra:
        brief_provider._parse_response(
            SimpleNamespace(
                parsed=None,
                text='{"original_text": "x", "unexpected_extra": true}',
            )
        )
    assert brief_extra.value.error.code == "schema_validation_failed"
