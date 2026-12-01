"""Tests verifying FastAPI serves the PitchCheck frontend alongside the Agent 1 API."""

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
    assert 'name="target_customer"' not in browser_resp.text


def test_api_health_and_frontend_static_assets_load():
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["agent1_endpoint"] == "/api/v1/agent1/run"

    for asset_path in (
        "/css/styles.css",
        "/js/config.js",
        "/js/dom.js",
        "/js/api.js",
        "/js/render.js",
        "/js/app.js",
    ):
        resp = client.get(asset_path)
        assert resp.status_code == 200, f"Failed to load {asset_path}"
        assert len(resp.text) > 50

    config_js = client.get("/js/config.js").text
    api_js = client.get("/js/api.js").text
    assert "/api/v1/agent1/run" in config_js
    assert "/api/v1/validations" not in config_js
    assert "/api/v1/validations" not in api_js
