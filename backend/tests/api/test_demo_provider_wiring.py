"""Regression coverage for deterministic DEMO and explicit LIVE provider wiring."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.config.settings import ApplicationConfig
from app.main import (
    create_app,
    get_gemini_provider,
    get_groq_provider,
    get_idea_analyzer,
    get_llm_service,
    get_market_analysis_agent,
    get_query_planner,
    get_tavily_provider,
)

IDEA = "A scheduling platform that helps independent clinics reduce missed appointments."


def _demo_app(tmp_path):
    return create_app(tmp_path / "demo-provider-wiring.sqlite3", config=ApplicationConfig())


def _request_for_mode(mode: str):
    return SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(config=SimpleNamespace(mode=mode)),
        )
    )


def test_demo_agent1_agent2_and_orchestration_use_local_providers(
    tmp_path, monkeypatch
) -> None:
    import app.main as main_module
    external_constructors: list[str] = []

    def forbidden(name):
        def construct(*_args, **_kwargs):
            external_constructors.append(name)
            raise AssertionError(f"External provider constructed in DEMO: {name}")

        return construct

    monkeypatch.setattr(main_module, "GeminiProvider", forbidden("legacy Gemini"))
    monkeypatch.setattr(main_module, "GroqProvider", forbidden("legacy Groq"))
    monkeypatch.setattr(main_module, "TavilyProvider", forbidden("legacy Tavily"))
    monkeypatch.setattr(
        "app.providers.llm.gemini.GeminiIdeaUnderstandingProvider",
        forbidden("pipeline Gemini"),
    )
    monkeypatch.setattr(
        "app.providers.llm.competitor_analysis.GeminiCompetitorAnalysisProvider",
        forbidden("competitor Gemini"),
    )
    monkeypatch.setattr(
        "app.providers.search.tavily.TavilyProvider",
        forbidden("pipeline Tavily"),
    )

    local_search_calls = {"agent1_agent2": 0, "agent3": 0}
    from app.providers.legacy_demo import DemoLegacySearchProvider
    from app.providers.search.mock import MockSearchProvider

    original_legacy_search = DemoLegacySearchProvider.search
    original_competitor_search = MockSearchProvider.search

    def counted_legacy_search(self, *args, **kwargs):
        local_search_calls["agent1_agent2"] += 1
        return original_legacy_search(self, *args, **kwargs)

    async def counted_competitor_search(self, *args, **kwargs):
        local_search_calls["agent3"] += 1
        return await original_competitor_search(self, *args, **kwargs)

    monkeypatch.setattr(DemoLegacySearchProvider, "search", counted_legacy_search)
    monkeypatch.setattr(MockSearchProvider, "search", counted_competitor_search)

    app = _demo_app(tmp_path)
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["mode"] == "DEMO"
        assert health.json()["live_research"] is False
        assert health.json()["live_providers_enabled"] is False

        agent1_response = client.post(
            "/api/v1/agent1/run",
            json={"idea": IDEA, "target_geography": "India"},
        )
        assert agent1_response.status_code == 200, agent1_response.text
        agent1 = agent1_response.json()
        assert agent1["idea_brief"]["target_geography"] == "India"
        assert agent1["execution_metadata"]["idea_analysis_provider"] == "demo"
        assert agent1["search_report"]["sources"]
        assert all(
            source["url"].startswith("mock://demo.invalid/legacy/")
            and source["title"].startswith("SIMULATED DEMO SOURCE")
            for source in agent1["search_report"]["sources"]
        )

        agent2_response = client.post(
            "/api/v1/agent2/market-analysis",
            json={"idea": IDEA, "target_geography": "India"},
        )
        assert agent2_response.status_code == 200, agent2_response.text
        agent2 = agent2_response.json()
        assert agent2["agent"] == "market_analysis"
        assert agent2["evidence"]
        assert any("DEMO MODE" in item for item in agent2["limitations"])
        assert all(
            item["url"].startswith("mock://demo.invalid/legacy/")
            for item in agent2["evidence"]
        )
        assert agent2["market_size"]["tam"]["value"] is None
        assert agent2["market_size"]["sam"]["value"] is None
        assert agent2["market_size"]["som"]["value"] is None
        assert all(not item["numeric_facts"] for item in agent2["evidence"])

        orchestration_response = client.post(
            "/api/v1/orchestrator/run",
            json={"idea": IDEA, "target_geography": "India"},
        )
        assert orchestration_response.status_code == 200, orchestration_response.text
        orchestration = orchestration_response.json()
        assert orchestration["agent1"]["status"] == "succeeded"
        assert orchestration["agent1"]["output"] is not None
        assert orchestration["agent2"]["status"] == "succeeded"
        assert orchestration["agent2"]["output"] is not None
        assert orchestration["agent3"]["status"] == "succeeded"
        assert orchestration["agent3"]["output"] is not None
        assert orchestration["overall_status"] == "succeeded"
        agent3_output = orchestration["agent3"]["output"]
        assert agent3_output["competitors"] == []
        assert agent3_output["evidence_status"] == "degraded"
        assert agent3_output["unavailable_information"] == [
            "competitor_profiles",
            "market_gaps",
        ]
        assert agent3_output["search_queries_used"]
        assert agent3_output["sources"]
        assert all(
            source["url"].startswith("mock://demo.invalid/")
            and "SIMULATED PLACEHOLDER" in source["title"]
            and "SIMULATED PLACEHOLDER" in source["text"]
            for source in agent3_output["sources"]
        )

    assert external_constructors == []
    assert local_search_calls["agent1_agent2"] > 0
    assert local_search_calls["agent3"] > 0


def test_live_provider_dependencies_keep_existing_provider_selection(monkeypatch) -> None:
    import app.main as main_module

    sentinels = {
        "gemini": object(),
        "groq": object(),
        "tavily": object(),
    }
    monkeypatch.setattr(main_module, "GeminiProvider", lambda: sentinels["gemini"])
    monkeypatch.setattr(main_module, "GroqProvider", lambda: sentinels["groq"])
    monkeypatch.setattr(main_module, "TavilyProvider", lambda: sentinels["tavily"])
    request = _request_for_mode("live")

    gemini = get_gemini_provider(request)
    groq = get_groq_provider(request)
    tavily = get_tavily_provider(request)
    service = get_llm_service(gemini, groq)

    assert gemini is sentinels["gemini"]
    assert groq is sentinels["groq"]
    assert tavily is sentinels["tavily"]
    assert service is not None
    assert service._primary is sentinels["gemini"]
    assert service._fallback is sentinels["groq"]
    assert get_idea_analyzer(request, service).__class__.__name__ == "IdeaAnalyzer"
    assert get_query_planner(request, service).__class__.__name__ == "QueryPlanner"
    from app.agents.market_analysis import MarketAnalysisAgent

    assert isinstance(get_market_analysis_agent(service, tavily), MarketAnalysisAgent)
