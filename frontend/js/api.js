/**
 * API service layer for PitchCheck Agent 1 and Agent 2 backend endpoints.
 * Communicates with:
 *   - GET  /api/v1/health
 *   - POST /api/v1/agent1/run
 *   - POST /api/v1/agent2/market-analysis
 */

import {
  AGENT2_TIMEOUT_MS,
  API_CONFIGURATION_ERROR,
  ENDPOINTS,
  ORCHESTRATOR_TIMEOUT_MS,
  REQUEST_TIMEOUT_MS,
} from "./config.js";

export class ApiError extends Error {
  constructor(message, { status = 0, code = "api_error", details = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export function healthModeLabel(health) {
  if (health?.mode === "DEMO" && health?.live_research === false) return "DEMO MODE";
  if (health?.mode === "LIVE" && health?.live_research === true) return "LIVE RESEARCH";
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

function extractApiError(body, status) {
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

  // Structured backend HTTPException detail object
  if (detail && typeof detail === "object") {
    return new ApiError(
      detail.message || `Request failed with HTTP ${status}.`,
      {
        status,
        code: detail.error || detail.code || "server_error",
        details: detail,
      },
    );
  }

  if (typeof detail === "string" && detail.trim()) {
    return new ApiError(detail.trim(), { status, code: "http_error" });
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
  { method = "GET", body = null, signal = null, timeoutMs = 15_000, timeoutMessage = null } = {},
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

  const timerId = window.setTimeout(() => {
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

    const response = await fetch(url, fetchOptions);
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
    window.clearTimeout(timerId);
    if (signal) signal.removeEventListener("abort", onExternalAbort);
  }
}

export async function checkHealth() {
  return fetchJson(ENDPOINTS.health, { method: "GET", timeoutMs: 8_000 });
}

export async function runAgent1({ idea, target_geography }, { signal = null } = {}) {
  return fetchJson(ENDPOINTS.agent1Run, {
    method: "POST",
    body: { idea, target_geography },
    signal,
    timeoutMs: REQUEST_TIMEOUT_MS,
    timeoutMessage:
      "The Agent 1 research run exceeded the client timeout. External providers may be slow—please retry.",
  });
}

export async function runAgent2(payload, { signal = null } = {}) {
  return fetchJson(ENDPOINTS.agent2MarketAnalysis, {
    method: "POST",
    body: payload,
    signal,
    timeoutMs: AGENT2_TIMEOUT_MS,
    timeoutMessage:
      "The Agent 2 market analysis run exceeded the client timeout. External search or LLM providers may be slow—please retry.",
  });
}

export async function runOrchestrator(
  { run_id, idea, target_geography, target_customer },
  { signal = null } = {},
) {
  const body = { idea, target_geography };
  if (run_id) body.run_id = run_id;
  if (typeof target_customer === "string" && target_customer.trim()) {
    body.target_customer = target_customer.trim();
  }
  const response = await fetchJson(ENDPOINTS.orchestratorRun, {
    method: "POST",
    body,
    signal,
    timeoutMs: ORCHESTRATOR_TIMEOUT_MS,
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
