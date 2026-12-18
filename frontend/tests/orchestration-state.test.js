import test from "node:test";
import assert from "node:assert/strict";
globalThis.window = { location: { origin: "http://localhost" } };
const {
  createValidationState,
  normalizeAgentStatus,
  startNewSubmission,
  storeOrchestrationResponse,
} = await import("../js/state.js");

test("new validation resets all orchestration agents", () => {
  const state = createValidationState();
  state.orchestration.agent1.status = "succeeded";
  state.orchestration.agent2.status = "failed";
  state.orchestration.agent3.status = "succeeded";
  startNewSubmission(state, {
    idea: "A useful startup idea for a defined customer",
    target_geography: "India",
  });
  assert.deepEqual(
    ["agent1", "agent2", "agent3"].map((name) => state.orchestration[name].status),
    ["idle", "idle", "idle"],
  );
  assert.equal(state.orchestration.response, null);
});

test("unknown or missing backend statuses never default to success", () => {
  assert.equal(normalizeAgentStatus(undefined), "waiting");
  assert.equal(normalizeAgentStatus(null), "waiting");
  assert.equal(normalizeAgentStatus("unexpected"), "waiting");
  assert.equal(normalizeAgentStatus("succeeded"), "succeeded");
});

test("stored execution states preserve waiting and skipped accurately", () => {
  const state = createValidationState();
  storeOrchestrationResponse(state, {
    overall_status: "partial",
    agent1: { status: "succeeded" },
    agent2: { status: "waiting" },
    agent3: { status: "skipped" },
  });
  assert.deepEqual(
    ["agent1", "agent2", "agent3"].map((name) => state.orchestration[name].status),
    ["succeeded", "waiting", "skipped"],
  );
});

test("a subsequent validation cannot inherit the previous response statuses", () => {
  const state = createValidationState();
  storeOrchestrationResponse(state, {
    overall_status: "succeeded",
    agent1: { status: "succeeded" },
    agent2: { status: "succeeded" },
    agent3: { status: "succeeded" },
  });
  startNewSubmission(state, {
    idea: "A distinct startup idea with its own independent execution",
    target_geography: "India",
  });
  assert.deepEqual(
    ["agent1", "agent2", "agent3"].map((name) => state.orchestration[name].status),
    ["idle", "idle", "idle"],
  );
});
