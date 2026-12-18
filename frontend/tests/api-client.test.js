import test from "node:test";
import assert from "node:assert/strict";

import {
  ApiError,
  NetworkError,
  RequestTimeoutError,
  checkHealth,
  extractApiError,
  healthModeLabel,
  runOrchestrator,
  runTwoPhaseEvaluation,
} from "../js/api.js";

function jsonResponse(body, { status = 200 } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  };
}

test("healthModeLabel validates mode, live_research, and live_providers_enabled consistency", () => {
  assert.equal(healthModeLabel({ mode: "DEMO", live_research: false, live_providers_enabled: false }), "DEMO MODE");
  assert.equal(healthModeLabel({ mode: "LIVE", live_research: true, live_providers_enabled: true }), "LIVE RESEARCH");
  assert.equal(healthModeLabel({ mode: "DEMO", live_research: false, live_providers_enabled: true }), "API MODE UNKNOWN");
  assert.equal(healthModeLabel({ mode: "LIVE", live_research: true, live_providers_enabled: false }), "API MODE UNKNOWN");
  assert.equal(healthModeLabel(null), "API MODE UNKNOWN");
});

test("extractApiError handles FastAPI 422, detail objects, error envelopes, and HTTP 429", () => {
  const validation = extractApiError(
    { detail: [{ loc: ["body", "idea"], msg: "String should have at least 20 characters" }] },
    422,
  );
  assert.equal(validation.status, 422);
  assert.equal(validation.code, "validation_error");
  assert.match(validation.message, /idea: String should have at least 20 characters/);

  const detailObj = extractApiError(
    {
      detail: {
        error: "live_run_limit",
        message: "Too many live validation runs are already in progress.",
        stage: "admission",
      },
    },
    429,
  );
  assert.equal(detailObj.status, 429);
  assert.equal(detailObj.code, "live_run_limit");
  assert.equal(detailObj.stage, "admission");
  assert.match(detailObj.message, /Too many live validation runs/);

  const errorEnvelope = extractApiError(
    {
      error: {
        code: "provider_unavailable",
        message: "External search provider unavailable.",
        stage: "agent3",
      },
    },
    503,
  );
  assert.equal(errorEnvelope.status, 503);
  assert.equal(errorEnvelope.code, "provider_unavailable");
  assert.equal(errorEnvelope.stage, "agent3");
  assert.equal(errorEnvelope.message, "External search provider unavailable.");

  const bare429 = extractApiError(null, 429);
  assert.equal(bare429.code, "live_run_limit");
  assert.match(bare429.message, /Too many live validation runs/);

  const bare500 = extractApiError(null, 500);
  assert.equal(bare500.code, "server_error");
});

test("checkHealth returns parsed payload and rejects missing configuration URL", async () => {
  const payload = { status: "ok", mode: "DEMO", live_research: false, live_providers_enabled: false };
  const result = await checkHealth({
    url: "https://api.example.test/api/v1/health",
    fetchImpl: async () => jsonResponse(payload),
  });
  assert.deepEqual(result, payload);

  await assert.rejects(
    () => checkHealth({ url: null }),
    (err) => err instanceof ApiError && err.code === "api_configuration_missing",
  );
});

test("runOrchestrator sends trimmed payload and validates aggregate response contract", async () => {
  let capturedRequest = null;
  const validResponse = {
    run_id: "pitch-test-001",
    submission: {
      run_id: "pitch-test-001",
      idea: "AI-assisted GST invoicing for clinics in India",
      target_geography: "India",
      target_customer: "Independent clinics",
    },
    overall_status: "succeeded",
    agent1: { status: "succeeded", output: {}, errors: [] },
    agent2: { status: "succeeded", output: {}, errors: [] },
    agent3: { status: "succeeded", output: {}, errors: [] },
  };

  const result = await runOrchestrator(
    {
      run_id: "pitch-test-001",
      idea: "AI-assisted GST invoicing for clinics in India",
      target_geography: "India",
      target_customer: "  Independent clinics  ",
    },
    {
      url: "https://api.example.test/api/v1/orchestrator/run",
      fetchImpl: async (url, options) => {
        capturedRequest = { url, method: options.method, body: JSON.parse(options.body) };
        return jsonResponse(validResponse);
      },
    },
  );

  assert.equal(result.run_id, "pitch-test-001");
  assert.equal(capturedRequest.method, "POST");
  assert.deepEqual(capturedRequest.body, {
    run_id: "pitch-test-001",
    idea: "AI-assisted GST invoicing for clinics in India",
    target_geography: "India",
    target_customer: "Independent clinics",
  });

  // Empty target_customer must be omitted rather than sent as blank string
  await runOrchestrator(
    {
      idea: "AI-assisted GST invoicing for clinics in India",
      target_geography: "India",
      target_customer: "   ",
    },
    {
      url: "https://api.example.test/api/v1/orchestrator/run",
      fetchImpl: async (_url, options) => {
        capturedRequest = JSON.parse(options.body);
        return jsonResponse(validResponse);
      },
    },
  );
  assert.equal("target_customer" in capturedRequest, false);

  // Incomplete orchestration payload is rejected cleanly
  await assert.rejects(
    () =>
      runOrchestrator(
        { idea: "AI-assisted GST invoicing for clinics in India", target_geography: "India" },
        {
          url: "https://api.example.test/api/v1/orchestrator/run",
          fetchImpl: async () => jsonResponse({ run_id: "broken" }),
        },
      ),
    (err) => err instanceof ApiError && err.code === "invalid_orchestration_response",
  );
});

test("runTwoPhaseEvaluation sends only the v2 request fields and preserves the full report", async () => {
  const report = Object.fromEntries([
    "metadata", "executive_summary", "idea_research", "market_assessment",
    "competitive_assessment", "swot_risk_assessment", "mvp_recommendation",
    "gtm_strategy", "cross_agent_consistency", "evidence_and_confidence",
    "execution_and_limitations",
  ].map((key) => [key, {}]));
  report.metadata.overall_workflow_status = "partial";
  let captured;
  const result = await runTwoPhaseEvaluation({
    run_id: "run-123",
    idea: "An inventory platform for independent neighborhood retailers.",
    target_geography: "India",
    target_customer: "Small retailers",
    ignored_field: "must not be sent",
  }, {
    url: "https://api.example.test/api/v2/evaluations",
    fetchImpl: async (url, options) => {
      captured = { url, options, body: JSON.parse(options.body) };
      return jsonResponse(report);
    },
  });
  assert.equal(captured.url, "https://api.example.test/api/v2/evaluations");
  assert.deepEqual(captured.body, {
    run_id: "run-123",
    idea: "An inventory platform for independent neighborhood retailers.",
    target_geography: "India",
    target_customer: "Small retailers",
  });
  assert.equal(result, report);
  assert.equal(result.metadata.overall_workflow_status, "partial");
});

test("fetch layer distinguishes invalid JSON, NetworkError, timeout, and user cancellation", async () => {
  // Invalid JSON on HTTP 200
  await assert.rejects(
    () =>
      checkHealth({
        url: "https://api.example.test/api/v1/health",
        fetchImpl: async () => ({
          ok: true,
          status: 200,
          json: async () => {
            throw new SyntaxError("Unexpected token <");
          },
        }),
      }),
    (err) => err instanceof ApiError && err.code === "invalid_json",
  );

  // Network error (TypeError from fetch)
  await assert.rejects(
    () =>
      checkHealth({
        url: "https://api.example.test/api/v1/health",
        fetchImpl: async () => {
          throw new TypeError("Failed to fetch");
        },
      }),
    (err) => err instanceof NetworkError,
  );

  // Client timeout
  await assert.rejects(
    () =>
      checkHealth({
        url: "https://api.example.test/api/v1/health",
        timeoutMs: 15,
        fetchImpl: (_url, { signal }) =>
          new Promise((_resolve, reject) => {
            signal.addEventListener("abort", () => {
              reject(new DOMException("Aborted", "AbortError"));
            });
          }),
      }),
    (err) => err instanceof RequestTimeoutError,
  );

  // User abort preserves AbortError
  const external = new AbortController();
  external.abort();
  await assert.rejects(
    () =>
      runOrchestrator(
        { idea: "AI-assisted GST invoicing for clinics in India", target_geography: "India" },
        {
          url: "https://api.example.test/api/v1/orchestrator/run",
          signal: external.signal,
          fetchImpl: async () => jsonResponse({}),
        },
      ),
    (err) => err?.name === "AbortError",
  );
});
