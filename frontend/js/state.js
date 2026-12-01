/**
 * Shared client-side state manager for PitchCheck's unified Agent 1 + Agent 2 workflow.
 * Preserves submitted startup context and ensures Agent 2 failures never erase Agent 1 results.
 */

import { MAX_HINT_LENGTH, MAX_TARGET_CUSTOMER_LENGTH } from "./config.js";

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
  return state.submission;
}

export function buildAgent1Payload(state) {
  if (!state.submission) return null;
  return {
    idea: state.submission.idea,
    target_geography: state.submission.targetGeography,
  };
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
  return state.agent1.result !== null || state.agent2.result !== null;
}
