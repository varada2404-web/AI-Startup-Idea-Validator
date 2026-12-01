"""Tests verifying FastAPI serves the PitchCheck frontend alongside Agent 1 & Agent 2 APIs."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_content_negotiation_serves_html_for_browser_and_json_for_api():
    api_resp = client.get("/", headers={"Accept": "application/json"})
    assert api_resp.status_code == 200
    assert api_resp.json() == {"message": "AI Startup Idea Validator API is running"}

    default_resp = client.get("/")
    assert default_resp.status_code == 200
    assert default_resp.json() == {"message": "AI Startup Idea Validator API is running"}

    browser_resp = client.get(
        "/", headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}
    )
    assert browser_resp.status_code == 200
    assert "text/html" in browser_resp.headers["content-type"]
    assert "PitchCheck" in browser_resp.text
    assert 'id="target-geography"' in browser_resp.text
    assert 'id="target-customer"' in browser_resp.text
    assert 'id="run-agent2-button"' in browser_resp.text
    assert 'id="agent2-results"' in browser_resp.text
    assert 'id="combined-summary"' in browser_resp.text


def test_api_health_and_frontend_static_assets_load():
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["agent1_endpoint"] == "/api/v1/agent1/run"

    js_assets = (
        "/js/config.js",
        "/js/dom.js",
        "/js/state.js",
        "/js/api.js",
        "/js/render.js",
        "/js/render_market.js",
        "/js/app.js",
    )
    for asset_path in ("/css/styles.css", *js_assets):
        resp = client.get(asset_path)
        assert resp.status_code == 200, f"Failed to load {asset_path}"
        assert len(resp.text) > 50

    config_js = client.get("/js/config.js").text
    api_js = client.get("/js/api.js").text
    assert "/api/v1/agent1/run" in config_js
    assert "/api/v1/agent2/market-analysis" in config_js
    assert "/api/v1/validations" not in config_js
    assert "/api/v1/validations" not in api_js

    # Security & maintainability invariants across all frontend JS modules:
    # 1. No raw innerHTML injection anywhere.
    # 2. No hardcoded localhost URLs in JS modules.
    for js_path in js_assets:
        source = client.get(js_path).text
        assert ".innerHTML" not in source, f"Unsafe innerHTML found in {js_path}"
        assert "http://localhost" not in source, f"Hardcoded localhost URL found in {js_path}"
        assert "http://127.0.0.1" not in source, f"Hardcoded loopback URL found in {js_path}"
