/**
 * Shared client-side state manager for PitchCheck's unified Agent 1 + Agent 2 workflow.
 * Preserves submitted startup context and ensures Agent 2 failures never erase Agent 1 results.
 */

import {
  MAX_HINT_LENGTH, MAX_IDEA_LENGTH, MAX_GEOGRAPHY_LENGTH,
  MAX_TARGET_CUSTOMER_LENGTH, MIN_GEOGRAPHY_LENGTH, MIN_IDEA_LENGTH,
} from "./config.js";

const AGENT_STATUSES = new Set(["idle", "waiting", "running", "succeeded", "failed", "skipped", "partial", "insufficient_evidence", "completed"]);

function characterLength(value) {
  return Array.from(value).length;
}

export function validateSubmissionFields({ idea = "", target_geography = "", target_customer = "" } = {}) {
  const fields = {
    idea: typeof idea === "string" ? idea.trim() : "",
    target_geography: typeof target_geography === "string" ? target_geography.trim() : "",
    target_customer: typeof target_customer === "string" ? target_customer.trim() : "",
  };
  const lengths = Object.fromEntries(Object.entries(fields).map(([key, value]) => [key, characterLength(value)]));
  const errors = { idea: "", target_geography: "", target_customer: "" };
  if (lengths.idea < MIN_IDEA_LENGTH) errors.idea = `Enter at least ${MIN_IDEA_LENGTH} characters for your startup idea.`;
  else if (lengths.idea > MAX_IDEA_LENGTH) errors.idea = `Startup idea must be at most ${MAX_IDEA_LENGTH.toLocaleString()} characters.`;
  if (lengths.target_geography < MIN_GEOGRAPHY_LENGTH) errors.target_geography = `Enter a target geography of at least ${MIN_GEOGRAPHY_LENGTH} characters.`;
  else if (lengths.target_geography > MAX_GEOGRAPHY_LENGTH) errors.target_geography = `Target geography must be at most ${MAX_GEOGRAPHY_LENGTH} characters.`;
  if (lengths.target_customer > MAX_TARGET_CUSTOMER_LENGTH) errors.target_customer = `Target customer must be at most ${MAX_TARGET_CUSTOMER_LENGTH} characters.`;
  return { valid: Object.values(errors).every((message) => !message), fields, errors };
}

export function normalizeAgentStatus(status, fallback = "waiting") {
  return AGENT_STATUSES.has(status) ? status : fallback;
}

function generateIdeaId() {
  const randomPart = Math.random().toString(36).slice(2, 8);
  return `pitch-${Date.now().toString(36)}-${randomPart}`;
}

function clampText(value, maxLength) {
  if (typeof value !== "string") return null;
  const cleaned = value.trim();
  if (!cleaned) return null;
  return cleaned.length > maxLength ? cleaned.slice(0, maxLength).trim() : cleaned;
}

export function createValidationState() {
  return {
    health: {
      status: "connecting", // connecting | online | offline
      mode: null, // DEMO | LIVE | null
      liveResearch: null,
      label: "CONNECTING",
      error: null,
    },
    submission: null,
    agent1: {
      status: "not_started", // not_started | running | completed | partial | failed
      isRunning: false,
      controller: null,
      result: null,
      error: null,
    },
    agent2: {
      status: "not_started", // not_started | running | completed | partial | failed
      isRunning: false,
      controller: null,
      result: null,
      error: null,
      standalone: false,
    },
    orchestration: {
      isRunning: false,
      status: "not_started",
      cancelled: false,
      cancelMessage: null,
      controller: null,
      response: null,
      error: null,
      agent1: { status: "idle", output: null, errors: [] },
      agent2: { status: "idle", output: null, errors: [] },
      agent3: { status: "idle", output: null, errors: [] },
    },
    evaluation: {
      requestSequence: 0,
      isRunning: false,
      status: "not_started", // not_started | running | succeeded | partial | insufficient_evidence | failed | cancelled
      phase1Status: "waiting",
      phase2Status: "waiting",
      completeness: null,
      composerStatus: "waiting",
      startedAtMs: null,
      elapsedSeconds: 0,
      cancelled: false,
      cancelMessage: null,
      error: null,
      preservedNotice: null,
      controller: null,
      response: null,
      lastSuccessfulResponse: null,
      agents: {
        agent1: "waiting",
        agent2: "waiting",
        agent3: "waiting",
        swot_risk: "waiting",
        mvp_recommendation: "waiting",
        gtm_strategy: "waiting",
      },
    },
  };
}

export function startNewSubmission(state, { idea, target_geography, target_customer = "" }) {
  state.submission = {
    ideaId: generateIdeaId(),
    idea: idea.trim(),
    targetGeography: target_geography.trim(),
    targetCustomer: clampText(target_customer, MAX_TARGET_CUSTOMER_LENGTH),
  };

  // Reset Agent 2 when the user submits a new startup idea.
  state.agent2.status = "not_started";
  state.agent2.result = null;
  state.agent2.error = null;
  state.agent2.standalone = false;
  state.orchestration.isRunning = false;
  state.orchestration.status = "not_started";
  state.orchestration.cancelled = false;
  state.orchestration.cancelMessage = null;
  state.orchestration.controller = null;
  state.orchestration.response = null;
  state.orchestration.error = null;
  for (const name of ["agent1", "agent2", "agent3"]) {
    state.orchestration[name] = { status: "idle", output: null, errors: [] };
  }
  return state.submission;
}

export function buildAgent1Payload(state) {
  if (!state.submission) return null;
  return {
    idea: state.submission.idea,
    target_geography: state.submission.targetGeography,
  };
}

export function buildOrchestratorPayload(state) {
  if (!state.submission) return null;
  const payload = {
    run_id: state.submission.ideaId,
    idea: state.submission.idea,
    target_geography: state.submission.targetGeography,
  };
  if (state.submission.targetCustomer) {
    payload.target_customer = state.submission.targetCustomer;
  }
  return payload;
}

export function storeOrchestrationResponse(state, response) {
  const orchestration = state.orchestration;
  orchestration.response = response;
  orchestration.status = response.overall_status;
  orchestration.cancelled = false;
  orchestration.cancelMessage = null;
  orchestration.error = null;
  for (const name of ["agent1", "agent2", "agent3"]) {
    const result = response[name] || {};
    orchestration[name] = {
      status: normalizeAgentStatus(result.status),
      output: result.output ?? null,
      errors: Array.isArray(result.errors) ? result.errors : [],
    };
  }
}

export function snapshotCompletedUpstream(state) {
  const standaloneA1 =
    (state.agent1.status === "completed" || state.agent1.status === "partial") &&
    state.agent1.result !== null
      ? {
          status: state.agent1.status,
          result: state.agent1.result,
          error: state.agent1.error,
        }
      : null;
  const standaloneA2 =
    (state.agent2.status === "completed" || state.agent2.status === "partial") &&
    state.agent2.result !== null
      ? {
          status: state.agent2.status,
          result: state.agent2.result,
          error: state.agent2.error,
          standalone: state.agent2.standalone,
        }
      : null;
  const orchA1 =
    state.orchestration.agent1?.status === "succeeded" &&
    state.orchestration.agent1?.output !== null
      ? {
          status: state.orchestration.agent1.status,
          output: state.orchestration.agent1.output,
          errors: [...(state.orchestration.agent1.errors || [])],
        }
      : null;
  const orchA2 =
    state.orchestration.agent2?.status === "succeeded" &&
    state.orchestration.agent2?.output !== null
      ? {
          status: state.orchestration.agent2.status,
          output: state.orchestration.agent2.output,
          errors: [...(state.orchestration.agent2.errors || [])],
        }
      : null;
  return {
    agent1: standaloneA1,
    agent2: standaloneA2,
    orchestrationAgent1: orchA1,
    orchestrationAgent2: orchA2,
    orchestrationRunId: state.orchestration.response?.run_id || null,
    orchestrationSubmission: state.orchestration.response?.submission || null,
  };
}

export function applyOrchestrationCancellation(state, snapshot, cancelMessage) {
  state.orchestration.cancelled = true;
  state.orchestration.status = "cancelled";
  state.orchestration.error = null;
  state.orchestration.cancelMessage = cancelMessage;

  if (snapshot?.agent1) {
    state.agent1.status = snapshot.agent1.status;
    state.agent1.result = snapshot.agent1.result;
    state.agent1.error = null;
  }
  if (snapshot?.agent2) {
    state.agent2.status = snapshot.agent2.status;
    state.agent2.result = snapshot.agent2.result;
    state.agent2.error = null;
    state.agent2.standalone = Boolean(snapshot.agent2.standalone);
  }

  const preservedOrchA1 = snapshot?.orchestrationAgent1 || null;
  const preservedOrchA2 = snapshot?.orchestrationAgent2 || null;

  state.orchestration.agent1 = preservedOrchA1
    ? { ...preservedOrchA1 }
    : { status: "idle", output: null, errors: [] };
  state.orchestration.agent2 = preservedOrchA2
    ? { ...preservedOrchA2 }
    : { status: "idle", output: null, errors: [] };
  state.orchestration.agent3 = { status: "idle", output: null, errors: [] };

  if (preservedOrchA1 || preservedOrchA2) {
    state.orchestration.response = {
      run_id: snapshot.orchestrationRunId || state.submission?.ideaId || "",
      submission: snapshot.orchestrationSubmission || null,
      overall_status: "cancelled",
      agent1: { ...state.orchestration.agent1 },
      agent2: { ...state.orchestration.agent2 },
      agent3: { status: "idle", output: null, errors: [] },
    };
  } else {
    state.orchestration.response = null;
  }
}

export function applyOrchestrationFailure(state, errorMessage) {
  state.orchestration.cancelled = false;
  state.orchestration.cancelMessage = null;
  state.orchestration.status = "failed";
  state.orchestration.error = errorMessage;
  state.orchestration.response = null;
  // A request-level failure provides no trustworthy per-agent outcome.
  state.orchestration.agent1 = { status: "failed", output: null, errors: [] };
  state.orchestration.agent2 = { status: "waiting", output: null, errors: [] };
  state.orchestration.agent3 = { status: "waiting", output: null, errors: [] };
}

/**
 * Build the exact MarketAnalysisRequest payload expected by POST /api/v1/agent2/market-analysis.
 * Uses the shared submission and optionally attaches non-fabricated context hints from Agent 1
 * when Agent 1 completed (never fabricating context if Agent 1 failed).
 */
export function buildAgent2Payload(state, { useAgent1Context = true } = {}) {
  if (!state.submission) return null;

  const payload = {
    idea_id: state.submission.ideaId,
    idea: state.submission.idea,
    target_geography: state.submission.targetGeography,
  };

  let targetCustomer = state.submission.targetCustomer;
  const brief = useAgent1Context ? state.agent1.result?.idea_brief : null;

  if (!targetCustomer && brief && Array.isArray(brief.target_customers) && brief.target_customers.length > 0) {
    targetCustomer = clampText(brief.target_customers.slice(0, 3).join(", "), MAX_TARGET_CUSTOMER_LENGTH);
  }
  if (targetCustomer) {
    payload.target_customer = targetCustomer;
  }

  if (brief) {
    const industryHint = clampText(brief.industry, MAX_HINT_LENGTH);
    if (industryHint) payload.industry_hint = industryHint;

    const modelHint = clampText(brief.business_model, MAX_HINT_LENGTH);
    if (modelHint) payload.business_model_hint = modelHint;
  }

  return payload;
}

export function hasCompletedAgent1(state) {
  return (
    (state.agent1.status === "completed" || state.agent1.status === "partial") &&
    state.agent1.result !== null
  );
}

export function hasAnyResults(state) {
  return (
    state.agent1.result !== null ||
    state.agent2.result !== null ||
    state.orchestration.response !== null ||
    state.orchestration.isRunning ||
    state.orchestration.cancelled ||
    state.orchestration.error !== null ||
    state.evaluation.response !== null ||
    state.evaluation.isRunning ||
    state.evaluation.cancelled ||
    state.evaluation.error !== null
  );
}

const VALID_WORKFLOW_STATUSES = new Set([
  "not_started",
  "running",
  "succeeded",
  "partial",
  "insufficient_evidence",
  "failed",
  "cancelled",
]);

function normalizeWorkflowStatus(value, fallback = "waiting") {
  if (VALID_WORKFLOW_STATUSES.has(value) || AGENT_STATUSES.has(value)) return value;
  return fallback;
}

export function startEvaluationSubmission(state, { idea, target_geography, target_customer = "" }) {
  const submission = {
    ideaId: generateIdeaId(),
    idea: idea.trim(),
    targetGeography: target_geography.trim(),
    targetCustomer: clampText(target_customer, MAX_TARGET_CUSTOMER_LENGTH),
  };
  state.submission = submission;

  const evalState = state.evaluation;
  evalState.requestSequence += 1;
  evalState.isRunning = true;
  evalState.status = "running";
  evalState.phase1Status = "running";
  evalState.phase2Status = "waiting";
  evalState.completeness = null;
  evalState.composerStatus = "waiting";
  evalState.startedAtMs = Date.now();
  evalState.elapsedSeconds = 0;
  evalState.cancelled = false;
  evalState.cancelMessage = null;
  evalState.error = null;
  evalState.preservedNotice = null;
  evalState.controller = new AbortController();
  evalState.agents = {
    agent1: "running",
    agent2: "running",
    agent3: "running",
    swot_risk: "waiting",
    mvp_recommendation: "waiting",
    gtm_strategy: "waiting",
  };
  return { sequence: evalState.requestSequence, submission };
}

export function buildEvaluationPayload(state) {
  if (!state.submission) return null;
  const payload = {
    run_id: state.submission.ideaId,
    idea: state.submission.idea,
    target_geography: state.submission.targetGeography,
  };
  if (state.submission.targetCustomer) {
    payload.target_customer = state.submission.targetCustomer;
  }
  return payload;
}

export function applyEvaluationSuccess(state, response, requestSequence) {
  const evalState = state.evaluation;
  if (requestSequence !== evalState.requestSequence) return false;

  const meta = response.metadata || {};
  evalState.isRunning = false;
  evalState.controller = null;
  evalState.cancelled = false;
  evalState.cancelMessage = null;
  evalState.error = null;
  evalState.preservedNotice = null;
  evalState.response = response;
  evalState.lastSuccessfulResponse = response;
  evalState.status = normalizeWorkflowStatus(meta.overall_workflow_status, "failed");
  evalState.phase1Status = normalizeWorkflowStatus(meta.phase1_status, "waiting");
  evalState.phase2Status = normalizeWorkflowStatus(meta.phase2_status, "waiting");
  evalState.completeness = meta.completeness || null;
  evalState.composerStatus = normalizeWorkflowStatus(meta.composer_status, "failed");
  evalState.agents = {
    agent1: normalizeAgentStatus(response.idea_research?.execution_status, "waiting"),
    agent2: normalizeAgentStatus(response.market_assessment?.execution_status, "waiting"),
    agent3: normalizeAgentStatus(response.competitive_assessment?.execution_status, "waiting"),
    swot_risk: normalizeAgentStatus(response.swot_risk_assessment?.execution_status, "waiting"),
    mvp_recommendation: normalizeAgentStatus(response.mvp_recommendation?.execution_status, "waiting"),
    gtm_strategy: normalizeAgentStatus(response.gtm_strategy?.execution_status, "waiting"),
  };
  return true;
}

export function applyEvaluationCancellation(state, requestSequence, message) {
  const evalState = state.evaluation;
  if (requestSequence !== evalState.requestSequence) return false;

  evalState.isRunning = false;
  evalState.controller = null;
  evalState.cancelled = true;
  evalState.cancelMessage = message;
  evalState.error = null;
  evalState.status = "cancelled";
  evalState.phase1Status = "cancelled";
  evalState.phase2Status = "cancelled";
  evalState.composerStatus = "cancelled";

  if (evalState.lastSuccessfulResponse) {
    evalState.response = evalState.lastSuccessfulResponse;
    const prevRunId = evalState.lastSuccessfulResponse.metadata?.run_id || "previous run";
    evalState.preservedNotice =
      `The latest evaluation request was cancelled in the browser. Displaying the last completed evaluation (${prevRunId}) below.`;
  } else {
    evalState.response = null;
    evalState.preservedNotice = null;
  }
  return true;
}

export function applyEvaluationFailure(state, requestSequence, errorMessage) {
  const evalState = state.evaluation;
  if (requestSequence !== evalState.requestSequence) return false;

  evalState.isRunning = false;
  evalState.controller = null;
  evalState.cancelled = false;
  evalState.cancelMessage = null;
  evalState.error = errorMessage;
  evalState.status = "failed";
  evalState.phase1Status = "failed";
  evalState.phase2Status = "waiting";
  evalState.composerStatus = "failed";
  evalState.agents = {
    agent1: "failed",
    agent2: "failed",
    agent3: "failed",
    swot_risk: "waiting",
    mvp_recommendation: "waiting",
    gtm_strategy: "waiting",
  };

  if (evalState.lastSuccessfulResponse) {
    evalState.response = evalState.lastSuccessfulResponse;
    const prevRunId = evalState.lastSuccessfulResponse.metadata?.run_id || "previous run";
    evalState.preservedNotice =
      `The latest evaluation request failed (${errorMessage}). Preserving the last completed evaluation (${prevRunId}) below.`;
  } else {
    evalState.response = null;
    evalState.preservedNotice = null;
  }
  return true;
}
