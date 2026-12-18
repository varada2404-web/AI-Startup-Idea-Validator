import test from "node:test";
import assert from "node:assert/strict";
import {
  applyEvaluationCancellation,
  applyEvaluationFailure,
  applyEvaluationSuccess,
  createValidationState,
  startEvaluationSubmission,
} from "../js/state.js";

function response(runId, workflowStatus = "succeeded") {
  const section = (execution_status = "succeeded") => ({ execution_status });
  return {
    metadata: {
      run_id: runId,
      overall_workflow_status: workflowStatus,
      phase1_status: "succeeded",
      phase2_status: "succeeded",
      composer_status: "succeeded",
      completeness: workflowStatus === "partial" ? "partial" : "complete",
    },
    idea_research: section(),
    market_assessment: section(),
    competitive_assessment: section(),
    swot_risk_assessment: section(),
    mvp_recommendation: section(),
    gtm_strategy: section(),
  };
}

const submission = {
  idea: "A workflow platform that helps independent clinics manage bookings and billing.",
  target_geography: "India",
  target_customer: "Independent clinics",
};

test("cancelling an evaluation marks only the request cancelled when no completed report exists", () => {
  const state = createValidationState();
  const { sequence } = startEvaluationSubmission(state, submission);
  assert.equal(applyEvaluationCancellation(state, sequence, "Cancelled by user."), true);
  assert.equal(state.evaluation.status, "cancelled");
  assert.equal(state.evaluation.response, null);
});

test("a subsequent request failure preserves the last completed evaluation with its run identity", () => {
  const state = createValidationState();
  const first = startEvaluationSubmission(state, submission);
  const completed = response("first-run");
  assert.equal(applyEvaluationSuccess(state, completed, first.sequence), true);

  const second = startEvaluationSubmission(state, submission);
  assert.equal(applyEvaluationFailure(state, second.sequence, "Service unavailable."), true);
  assert.equal(state.evaluation.status, "failed");
  assert.equal(state.evaluation.response, completed);
  assert.match(state.evaluation.preservedNotice, /first-run/);
});

test("partial six-agent output is preserved as a completed partial report", () => {
  const state = createValidationState();
  const { sequence } = startEvaluationSubmission(state, submission);
  const partial = response("partial-run", "partial");
  partial.competitive_assessment.execution_status = "failed";
  partial.competitive_assessment.availability = "unavailable";
  assert.equal(applyEvaluationSuccess(state, partial, sequence), true);
  assert.equal(state.evaluation.status, "partial");
  assert.equal(state.evaluation.agents.agent3, "failed");
  assert.equal(state.evaluation.response.competitive_assessment.availability, "unavailable");
});

test("a stale response cannot replace the state of a newer evaluation", () => {
  const state = createValidationState();
  const first = startEvaluationSubmission(state, submission);
  const second = startEvaluationSubmission(state, submission);
  assert.equal(applyEvaluationSuccess(state, response("stale-run"), first.sequence), false);
  assert.equal(state.evaluation.isRunning, true);
  assert.equal(state.evaluation.requestSequence, second.sequence);
});

test("cancelling a newer request keeps the previous report visible", () => {
  const state = createValidationState();
  const first = startEvaluationSubmission(state, submission);
  const completed = response("completed-run");
  applyEvaluationSuccess(state, completed, first.sequence);
  const second = startEvaluationSubmission(state, submission);
  applyEvaluationCancellation(state, second.sequence, "Cancelled by user.");
  assert.equal(state.evaluation.response, completed);
  assert.match(state.evaluation.preservedNotice, /completed-run/);
});
