/** Primary browser controller for the completed six-agent evaluation workflow. */

import {
  ApiError,
  NetworkError,
  RequestTimeoutError,
  checkHealth,
  healthModeLabel,
  runTwoPhaseEvaluation,
} from "./api.js";
import { API_CONFIGURATION_ERROR, MAX_GEOGRAPHY_LENGTH, MAX_IDEA_LENGTH, MAX_TARGET_CUSTOMER_LENGTH } from "./config.js";
import { renderFinalEvaluationReport } from "./render_report.js";
import { renderTwoPhaseWorkspace } from "./render_workspace.js";
import {
  applyEvaluationCancellation,
  applyEvaluationFailure,
  applyEvaluationSuccess,
  buildEvaluationPayload,
  createValidationState,
  startEvaluationSubmission,
  validateSubmissionFields,
} from "./state.js";

const state = createValidationState();
const form = document.querySelector("#idea-form");
const idea = document.querySelector("#idea");
const geography = document.querySelector("#target-geography");
const customer = document.querySelector("#target-customer");
const submitButton = document.querySelector("#submit-button");
const cancelButton = document.querySelector("#cancel-evaluation-button");
const formError = document.querySelector("#form-validation-error");
const runError = document.querySelector("#evaluation-error");
const charCount = document.querySelector("#char-count");
const modeBadge = document.querySelector("#mode-badge");
const cardStatus = document.querySelector("#card-status-text");
const cardStatusDot = document.querySelector("#card-status-dot");
const runStatus = document.querySelector("#evaluation-run-status");
const reportLink = document.querySelector("#nav-report-link");
const workspace = document.querySelector("#evaluation-workspace");
const report = document.querySelector("#evaluation-report");
const reportRoot = document.querySelector("#evaluation-report-root");
const elapsedLabel = document.querySelector("#evaluation-elapsed");
let elapsedTimer = null;

function setFieldError(input, message) {
  const error = document.querySelector(`#${input.id}-error`);
  input.setAttribute("aria-invalid", message ? "true" : "false");
  if (error) error.textContent = message;
}

function validateForm() {
  const result = validateSubmissionFields({
    idea: idea.value,
    target_geography: geography.value,
    target_customer: customer.value,
  });
  setFieldError(idea, result.errors.idea);
  setFieldError(geography, result.errors.target_geography);
  setFieldError(customer, result.errors.target_customer);
  formError.hidden = result.valid;
  formError.textContent = result.valid ? "" : "Please correct the highlighted fields before continuing.";
  if (!result.valid) {
    const firstInvalid = [idea, geography, customer].find((input) => input.getAttribute("aria-invalid") === "true");
    firstInvalid?.focus();
  }
  return result.valid ? result.fields : null;
}

function updateCharacterCount() {
  charCount.textContent = `${Array.from(idea.value).length.toLocaleString()} / ${MAX_IDEA_LENGTH.toLocaleString()} characters`;
}

function showError(message) {
  runError.textContent = message;
  runError.hidden = !message;
  const retryButton = document.querySelector("#retry-evaluation-button");
  if (retryButton) retryButton.hidden = !(message || state.evaluation.status === "failed") || state.evaluation.isRunning;
}

function formatRequestError(error) {
  if (error instanceof RequestTimeoutError) return error.message;
  if (error instanceof NetworkError) {
    return "PitchCheck could not reach the evaluation service. Check your connection and backend configuration, then retry.";
  }
  if (error instanceof ApiError) {
    if (error.status === 422) return "The backend rejected the submission. Review the idea, geography, and customer fields and retry.";
    if (error.status === 429) return "The service is handling its current evaluation capacity. Wait briefly, then retry.";
    if (error.status === 503) return "The evaluation service is temporarily unavailable. Please retry shortly.";
    return error.message;
  }
  if (error?.name === "AbortError") return "The evaluation request was cancelled.";
  return "An unexpected error interrupted this evaluation. Your previous completed report, if any, is preserved below.";
}

function setBusy(busy) {
  submitButton.disabled = busy;
  submitButton.setAttribute("aria-busy", String(busy));
  submitButton.querySelector(".button-label").textContent = busy ? "Evaluating your idea…" : "Run full evaluation";
  cancelButton.hidden = !busy;
  if (cardStatus) cardStatus.textContent = busy ? "EVALUATION RUNNING" : "READY";
  if (cardStatusDot) cardStatusDot.className = `status-dot status-${busy ? "running" : "idle"}`;
  runStatus.textContent = busy ? "Evaluation in progress · phase details arrive with the completed response" : "Ready when you are";
  runStatus.dataset.status = busy ? "running" : state.evaluation.status;
  if (busy && elapsedTimer === null) {
    state.evaluation.elapsedSeconds = 0;
    elapsedLabel.hidden = false;
    elapsedLabel.textContent = "Elapsed: 0s";
    elapsedTimer = window.setInterval(() => {
      state.evaluation.elapsedSeconds += 1;
      elapsedLabel.textContent = `Elapsed: ${state.evaluation.elapsedSeconds}s`;
    }, 1000);
  } else {
    if (elapsedTimer !== null) window.clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function render() {
  const evaluation = state.evaluation;
  renderTwoPhaseWorkspace(workspace, evaluation);
  const visibleReport = evaluation.response || evaluation.lastSuccessfulResponse;
  report.hidden = !visibleReport;
  if (reportLink) reportLink.hidden = !visibleReport;
  renderFinalEvaluationReport(visibleReport, {
    mode: state.health.mode,
    preservedNotice: evaluation.preservedNotice,
    root: reportRoot,
  });
  setBusy(evaluation.isRunning);
  if (evaluation.error) showError(evaluation.error);
  else showError("");
  if (!evaluation.isRunning) {
    runStatus.textContent = evaluation.preservedNotice || (evaluation.status === "failed" ? "Latest evaluation failed" : evaluation.status === "partial" ? "Evaluation completed with partial results" : evaluation.status === "insufficient_evidence" ? "Evaluation completed · evidence is insufficient" : visibleReport ? "Evaluation complete" : "Ready when you are");
    runStatus.dataset.status = evaluation.status;
    if (cardStatus) cardStatus.textContent = evaluation.status === "failed" ? "ACTION NEEDED" : visibleReport ? "REPORT READY" : "READY";
    if (cardStatusDot) cardStatusDot.className = `status-dot status-${evaluation.status === "failed" ? "failed" : visibleReport ? "completed" : "idle"}`;
  }
}

async function submitEvaluation(event) {
  event.preventDefault();
  if (state.evaluation.isRunning) return;
  const fields = validateForm();
  if (!fields) return;

  const { sequence } = startEvaluationSubmission(state, fields);
  state.evaluation.requestSequence = sequence;
  showError("");
  report.hidden = !state.evaluation.lastSuccessfulResponse;
  render();
  const payload = buildEvaluationPayload(state);
  try {
    if (API_CONFIGURATION_ERROR) throw new ApiError(API_CONFIGURATION_ERROR, { code: "api_configuration_missing" });
    const response = await runTwoPhaseEvaluation(payload, { signal: state.evaluation.controller.signal });
    applyEvaluationSuccess(state, response, sequence);
  } catch (error) {
    const message = formatRequestError(error);
    if (error?.name === "AbortError") applyEvaluationCancellation(state, sequence, message);
    else applyEvaluationFailure(state, sequence, message);
  }
  render();
  if (state.evaluation.response && !state.evaluation.error) {
    report.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  }
}

async function initializeHealth() {
  if (API_CONFIGURATION_ERROR) {
    modeBadge.textContent = "BACKEND NOT CONFIGURED";
    modeBadge.classList.add("badge-offline");
    modeBadge.title = API_CONFIGURATION_ERROR;
    return;
  }
  try {
    const health = await checkHealth();
    const label = healthModeLabel(health);
    state.health.mode = health?.mode === "DEMO" || health?.mode === "LIVE" ? health.mode : null;
    state.health.liveResearch = typeof health?.live_research === "boolean" ? health.live_research : null;
    modeBadge.textContent = label;
    modeBadge.classList.toggle("badge-online", label === "LIVE RESEARCH");
    modeBadge.classList.toggle("badge-offline", label === "API MODE UNKNOWN");
  } catch {
    state.health.status = "offline";
    modeBadge.textContent = "API UNREACHABLE";
    modeBadge.classList.add("badge-offline");
  }
}

form?.addEventListener("submit", submitEvaluation);
idea?.addEventListener("input", () => {
  updateCharacterCount();
  if (idea.getAttribute("aria-invalid") === "true") validateForm();
});
geography?.addEventListener("input", () => {
  if (geography.getAttribute("aria-invalid") === "true") validateForm();
});
customer?.addEventListener("input", () => {
  if (customer.getAttribute("aria-invalid") === "true") validateForm();
});
cancelButton?.addEventListener("click", () => state.evaluation.controller?.abort());
document.querySelector("#retry-evaluation-button")?.addEventListener("click", () => form.requestSubmit());

for (const [input, maxLength] of [[idea, MAX_IDEA_LENGTH], [geography, MAX_GEOGRAPHY_LENGTH], [customer, MAX_TARGET_CUSTOMER_LENGTH]]) {
  input.maxLength = maxLength;
  input.addEventListener("blur", () => {
    if (input.value.trim()) validateForm();
  });
}

updateCharacterCount();
render();
initializeHealth();
