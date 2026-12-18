/**
 * API service layer for PitchCheck backend endpoints.
 * Communicates with:
 *   - GET  /api/v1/health
 *   - POST /api/v2/evaluations
 *   - POST /api/v1/orchestrator/run
 *   - POST /api/v1/agent1/run
 *   - POST /api/v1/agent2/market-analysis
 */

import {
  AGENT2_TIMEOUT_MS,
  API_CONFIGURATION_ERROR,
  ENDPOINTS,
  EVALUATION_TIMEOUT_MS,
  ORCHESTRATOR_TIMEOUT_MS,
  REQUEST_TIMEOUT_MS,
} from "./config.js";

export class ApiError extends Error {
  constructor(
    message,
    { status = 0, code = "api_error", stage = null, details = null } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.stage = stage;
    this.details = details;
  }
}

export function healthModeLabel(health) {
  if (health?.mode === "DEMO" && health?.live_research === false) {
    if (health.live_providers_enabled === true) return "API MODE UNKNOWN";
    return "DEMO MODE";
  }
  if (health?.mode === "LIVE" && health?.live_research === true) {
    if (health.live_providers_enabled === false) return "API MODE UNKNOWN";
    return "LIVE RESEARCH";
  }
  return "API MODE UNKNOWN";
}

export class NetworkError extends Error {
  constructor(message = "Unable to reach the PitchCheck backend server.") {
    super(message);
    this.name = "NetworkError";
  }
}

export class RequestTimeoutError extends Error {
  constructor(
    message = "The request exceeded the client timeout. External research providers may be slow—please try again.",
  ) {
    super(message);
    this.name = "RequestTimeoutError";
  }
}

export function extractApiError(body, status) {
  const detail = body?.detail ?? body?.error;

  // FastAPI 422 validation error list
  if (Array.isArray(detail) && detail.length > 0) {
    const messages = detail
      .map((item) => {
        const loc = Array.isArray(item.loc)
          ? item.loc.filter((part) => part !== "body").join(".")
          : "";
        return loc ? `${loc}: ${item.msg}` : item.msg;
      })
      .filter(Boolean);
    return new ApiError(messages.join("; ") || "Invalid submission.", {
      status,
      code: "validation_error",
      details: detail,
    });
  }

  // Structured backend HTTPException detail or error envelope object
  if (detail && typeof detail === "object") {
    const code = detail.error || detail.code || (status === 429 ? "live_run_limit" : "server_error");
    const stage = typeof detail.stage === "string" && detail.stage.trim() ? detail.stage.trim() : null;
    const defaultMsg =
      status === 429 || code === "live_run_limit"
        ? "Too many live validation runs are already in progress. Please wait a moment and retry."
        : `Request failed with HTTP ${status}.`;
    return new ApiError(detail.message || defaultMsg, {
      status,
      code,
      stage,
      details: detail,
    });
  }

  if (typeof detail === "string" && detail.trim()) {
    return new ApiError(detail.trim(), {
      status,
      code: status === 429 ? "live_run_limit" : "http_error",
    });
  }

  if (status === 429) {
    return new ApiError(
      "Too many live validation runs are already in progress. Please wait a moment and retry.",
      { status, code: "live_run_limit" },
    );
  }

  if (status >= 500) {
    return new ApiError(
      "The PitchCheck backend encountered an internal error. Please try again in a moment.",
      { status, code: "server_error" },
    );
  }

  return new ApiError(`Request failed with HTTP ${status}.`, {
    status,
    code: "http_error",
  });
}

async function fetchJson(
  url,
  {
    method = "GET",
    body = null,
    signal = null,
    timeoutMs = 15_000,
    timeoutMessage = null,
    fetchImpl = globalThis.fetch,
  } = {},
) {
  if (!url) {
    throw new ApiError(
      API_CONFIGURATION_ERROR || "Backend URL is not configured. Set PITCHCHECK_API_BASE.",
      { code: "api_configuration_missing" },
    );
  }
  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      throw new DOMException("Request cancelled by user.", "AbortError");
    }
    signal.addEventListener("abort", onExternalAbort, { once: true });
  }

  const timerId = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  try {
    const headers = { Accept: "application/json" };
    const fetchOptions = {
      method,
      headers,
      signal: controller.signal,
    };
    if (body !== null) {
      headers["Content-Type"] = "application/json";
      fetchOptions.body = JSON.stringify(body);
    }

    const response = await fetchImpl(url, fetchOptions);
    const parsed = await response.json().catch(() => null);

    if (!response.ok) {
      throw extractApiError(parsed, response.status);
    }
    if (parsed === null || typeof parsed !== "object") {
      throw new ApiError("The server returned an unreadable JSON response.", {
        status: response.status,
        code: "invalid_json",
      });
    }
    return parsed;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error?.name === "AbortError") {
      if (timedOut) {
        throw new RequestTimeoutError(timeoutMessage || undefined);
      }
      throw error;
    }
    if (error instanceof TypeError) {
      throw new NetworkError();
    }
    throw error;
  } finally {
    globalThis.clearTimeout(timerId);
    if (signal) signal.removeEventListener("abort", onExternalAbort);
  }
}

export async function checkHealth({
  url = ENDPOINTS.health,
  timeoutMs = 8_000,
  fetchImpl = globalThis.fetch,
} = {}) {
  return fetchJson(url, { method: "GET", timeoutMs, fetchImpl });
}

export async function runAgent1(
  { idea, target_geography },
  {
    signal = null,
    url = ENDPOINTS.agent1Run,
    timeoutMs = REQUEST_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
  } = {},
) {
  return fetchJson(url, {
    method: "POST",
    body: { idea, target_geography },
    signal,
    timeoutMs,
    fetchImpl,
    timeoutMessage:
      "The Agent 1 research run exceeded the client timeout. External providers may be slow—please retry.",
  });
}

export async function runAgent2(
  payload,
  {
    signal = null,
    url = ENDPOINTS.agent2MarketAnalysis,
    timeoutMs = AGENT2_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
  } = {},
) {
  return fetchJson(url, {
    method: "POST",
    body: payload,
    signal,
    timeoutMs,
    fetchImpl,
    timeoutMessage:
      "The Agent 2 market analysis run exceeded the client timeout. External search or LLM providers may be slow—please retry.",
  });
}

export async function runOrchestrator(
  { run_id, idea, target_geography, target_customer },
  {
    signal = null,
    url = ENDPOINTS.orchestratorRun,
    timeoutMs = ORCHESTRATOR_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
  } = {},
) {
  const body = { idea, target_geography };
  if (run_id) body.run_id = run_id;
  if (typeof target_customer === "string" && target_customer.trim()) {
    body.target_customer = target_customer.trim();
  }
  const response = await fetchJson(url, {
    method: "POST",
    body,
    signal,
    timeoutMs,
    fetchImpl,
    timeoutMessage:
      "The complete research workflow is taking longer than expected. The server may still be working; check the connection and try again later.",
  });
  if (
    !response ||
    typeof response !== "object" ||
    typeof response.run_id !== "string" ||
    !response.submission ||
    !response.agent1 ||
    !response.agent2 ||
    !response.agent3 ||
    typeof response.overall_status !== "string" ||
    [response.agent1, response.agent2, response.agent3].some(
      (agent) => typeof agent.status !== "string",
    )
  ) {
    throw new ApiError("The server returned an incomplete orchestration response.", {
      code: "invalid_orchestration_response",
    });
  }
  // Return the original aggregate object intact; UI state keeps every typed output,
  // status and safe error exactly as supplied by the API.
  return response;
}

const REQUIRED_EVALUATION_SECTIONS = Object.freeze([
  "metadata",
  "executive_summary",
  "idea_research",
  "market_assessment",
  "competitive_assessment",
  "swot_risk_assessment",
  "mvp_recommendation",
  "gtm_strategy",
  "cross_agent_consistency",
  "evidence_and_confidence",
  "execution_and_limitations",
]);

export async function runTwoPhaseEvaluation(
  { run_id, idea, target_geography, target_customer },
  {
    signal = null,
    url = ENDPOINTS.evaluations,
    timeoutMs = EVALUATION_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
  } = {},
) {
  const body = { idea, target_geography };
  if (typeof run_id === "string" && run_id.trim()) body.run_id = run_id.trim();
  if (typeof target_customer === "string" && target_customer.trim()) {
    body.target_customer = target_customer.trim();
  }

  const response = await fetchJson(url, {
    method: "POST",
    body,
    signal,
    timeoutMs,
    fetchImpl,
    timeoutMessage:
      "The two-phase six-agent evaluation exceeded the client timeout. External research providers or LLM synthesis may still be running—please try again.",
  });

  if (
    !response ||
    typeof response !== "object" ||
    REQUIRED_EVALUATION_SECTIONS.some((key) => !response[key] || typeof response[key] !== "object") ||
    typeof response.metadata.overall_workflow_status !== "string"
  ) {
    throw new ApiError("The server returned an incomplete FinalEvaluationResponse payload.", {
      code: "invalid_evaluation_response",
    });
  }

  return response;
}
