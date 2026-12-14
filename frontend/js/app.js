/**
 * PitchCheck — Unified Agent 1 + Agent 2 frontend controller.
 * Manages shared startup submission context, independent agent execution lifecycles,
 * duplicate-submission guards, cancel/retry UX, non-destructive error handling, and rendering.
 */

import {
  ApiError,
  NetworkError,
  RequestTimeoutError,
  checkHealth,
  healthModeLabel,
  runAgent1,
  runAgent2,
  runOrchestrator,
} from "./api.js";
import {
  AGENT_STATUS_LABELS,
} from "./config.js";
import { clearChildren, createBadge, el, formatLabel } from "./dom.js";
import { renderAgent1Results, renderPipelineSteps } from "./render.js";
import { renderOrchestrationResults } from "./render_orchestration.js";
import {
  renderAgent2PipelineSteps,
  renderCombinedSummary,
  renderMarketAnalysisResults,
} from "./render_market.js";
import {
  buildAgent1Payload,
  buildAgent2Payload,
  buildOrchestratorPayload,
  createValidationState,
  hasAnyResults,
  hasCompletedAgent1,
  startNewSubmission,
  storeOrchestrationResponse,
  validateSubmissionFields,
} from "./state.js";

// Form elements
const form = document.querySelector("#idea-form");
const ideaInput = document.querySelector("#idea");
const geographyInput = document.querySelector("#target-geography");
const customerInput = document.querySelector("#target-customer");
const charCount = document.querySelector("#char-count");
const formValidationError = document.querySelector("#form-validation-error");
const fieldErrors = {
  idea: document.querySelector("#idea-error"),
  target_geography: document.querySelector("#geography-error"),
  target_customer: document.querySelector("#customer-error"),
};
const submitButton = document.querySelector("#submit-button");
const runOrchestratorButton = document.querySelector("#run-orchestrator-button");

// Header & Hero status elements
const modeBadge = document.querySelector("#mode-badge");
const cardStatusText = document.querySelector("#card-status-text");
const cardStatusDot = document.querySelector("#card-status-dot");

// Shared submission context banner
const sharedBanner = document.querySelector("#shared-idea-banner");
const sharedIdeaId = document.querySelector("#shared-idea-id");
const sharedIdeaText = document.querySelector("#shared-idea-text");
const sharedIdeaTags = document.querySelector("#shared-idea-tags");

// Agent 1 hub controls
const a1StatusChip = document.querySelector("#run-status");
const a1StatusDot = document.querySelector("#agent1-status-dot");
const a1ProgressMessage = document.querySelector("#progress-message");
const a1ElapsedLabel = document.querySelector("#elapsed-timer");
const a1CancelButton = document.querySelector("#cancel-button");
const a1RetryButton = document.querySelector("#retry-button");
const a1ErrorBox = document.querySelector("#run-error");
const a1ErrorText = document.querySelector("#run-error-text");
const a1StageList = document.querySelector("#stage-list");

// Agent 2 hub controls
const a2StatusChip = document.querySelector("#agent2-run-status");
const a2StatusDot = document.querySelector("#agent2-status-dot");
const a2ProgressMessage = document.querySelector("#agent2-progress-message");
const a2RunButton = document.querySelector("#run-agent2-button");
const a2StandaloneButton = document.querySelector("#run-agent2-standalone-button");
const a2ElapsedLabel = document.querySelector("#agent2-elapsed-timer");
const a2CancelButton = document.querySelector("#agent2-cancel-button");
const a2RetryButton = document.querySelector("#agent2-retry-button");
const a2ErrorBox = document.querySelector("#agent2-run-error");
const a2ErrorText = document.querySelector("#agent2-run-error-text");
const a2StageList = document.querySelector("#agent2-stage-list");

// Unified results & navigation elements
const resultsSection = document.querySelector("#results");
const navResultsLink = document.querySelector("#nav-results-link");
const navMarketLink = document.querySelector("#nav-market-link");
const navReportLink = document.querySelector("#nav-report-link");
const railResultsLink = document.querySelector("#rail-results-link");
const contextIdea = document.querySelector("#context-idea");
const contextProviderSummary = document.querySelector("#context-provider-summary");
const a1ResultsStatusBadge = document.querySelector("#results-status-badge");
const a2ResultsStatusBadge = document.querySelector("#agent2-results-status-badge");
const resultsNotice = document.querySelector("#results-notice");
const combinedSummaryGrid = document.querySelector("#combined-summary-grid");
const orchestrationReport = document.querySelector("#orchestration-report");
const orchestrationStatusBadge = document.querySelector("#orchestration-overall-status");
const orchestrationTab = document.querySelector("#tab-orchestration-link");
const agent1Dossier = document.querySelector("#agent1-dossier");
const agent2ResultsSection = document.querySelector("#agent2-results");
const agent1DossierTab = document.querySelector("#tab-agent1-link");
const agent2DossierTab = document.querySelector("#tab-agent2-link");

// Dossier section wrappers & secondary CTAs
const a1SectionsWrap = document.querySelector("#agent1-sections-wrap");
const a1UnavailableNote = document.querySelector("#agent1-unavailable-note");
const a2Placeholder = document.querySelector("#agent2-placeholder");
const a2PlaceholderTitle = document.querySelector("#agent2-placeholder-title");
const a2PlaceholderBody = document.querySelector("#agent2-placeholder-body");
const a2PlaceholderRunButton = document.querySelector("#placeholder-run-agent2-button");
const dossierRunAgent2Button = document.querySelector("#dossier-run-agent2-button");
const a2Dashboard = document.querySelector("#agent2-dashboard");

const state = createValidationState();
const timers = { agent1: null, agent2: null };

function scrollBehavior() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
}

function updateCharCount() {
  const len = Array.from(ideaInput.value).length;
  charCount.textContent = `${len.toLocaleString()} characters`;
}

function setFormError(message) {
  if (!message) {
    formValidationError.textContent = "";
    formValidationError.hidden = true;
    return;
  }
  formValidationError.textContent = message;
  formValidationError.hidden = false;
}

function startTimer(key, labelNode) {
  stopTimer(key);
  const startedAt = Date.now();
  if (labelNode) {
    labelNode.textContent = "Elapsed: 0s";
    labelNode.hidden = false;
  }
  timers[key] = window.setInterval(() => {
    const seconds = Math.floor((Date.now() - startedAt) / 1000);
    if (labelNode) labelNode.textContent = `Elapsed: ${seconds}s`;
  }, 1000);
}

function stopTimer(key) {
  if (timers[key] !== null) {
    window.clearInterval(timers[key]);
    timers[key] = null;
  }
}

function setChipState(chipEl, dotEl, status, customText = null) {
  const label = customText || AGENT_STATUS_LABELS[status] || formatLabel(status);
  if (chipEl) {
    chipEl.textContent = label;
    chipEl.className = `run-state-chip state-${status}`;
  }
  if (dotEl) {
    const dotStatus = status === "not_started" ? "idle" : status;
    dotEl.className = `status-dot status-${dotStatus}`;
  }
}

function setPanelError(boxEl, textEl, message) {
  if (!boxEl || !textEl) return;
  if (!message) {
    textEl.textContent = "";
    boxEl.hidden = true;
    return;
  }
  textEl.textContent = message;
  boxEl.hidden = false;
}

function formatErrorMessage(error, agentLabel) {
  if (error?.name === "AbortError") {
    return `${agentLabel} request was cancelled before completion.`;
  }
  if (error instanceof RequestTimeoutError) {
    return error.message;
  }
  if (error instanceof NetworkError) {
    return `Unable to reach the PitchCheck backend API while running ${agentLabel}. Verify the server is running and retry.`;
  }
  if (error instanceof ApiError) {
    return error.message;
  }
  return `An unexpected error occurred while running ${agentLabel}. Please retry.`;
}

function renderSharedContextBanner() {
  if (!sharedBanner || !state.submission) return;
  sharedBanner.hidden = false;
  if (sharedIdeaId) sharedIdeaId.textContent = state.submission.ideaId;
  if (sharedIdeaText) sharedIdeaText.textContent = state.submission.idea;
  if (sharedIdeaTags) {
    clearChildren(sharedIdeaTags);
    sharedIdeaTags.append(createBadge(`Geo: ${state.submission.targetGeography}`, "user"));
    if (state.submission.targetCustomer) {
      sharedIdeaTags.append(createBadge(`Customer: ${state.submission.targetCustomer}`, "model"));
    }
    if (state.agent1.result?.idea_brief?.industry) {
      sharedIdeaTags.append(
        createBadge(`Agent 1 Context: ${state.agent1.result.idea_brief.industry}`, "accent"),
      );
    }
  }
}

function updateHeroCardStatus() {
  const anyRunning = state.agent1.isRunning || state.agent2.isRunning || state.orchestration.isRunning;
  const bothDone =
    (state.agent1.status === "completed" || state.agent1.status === "partial") &&
    (state.agent2.status === "completed" || state.agent2.status === "partial");

  let dotState = "idle";
  let text = "READY";
  if (state.orchestration.isRunning) {
    dotState = "running";
    text = "THREE-AGENT WORKFLOW RUNNING";
  } else if (state.orchestration.response?.overall_status) {
    dotState = state.orchestration.status === "failed" ? "failed" : "completed";
    text = `WORKFLOW ${formatLabel(state.orchestration.status).toUpperCase()}`;
  } else if (state.orchestration.error) {
    dotState = "failed";
    text = "WORKFLOW REQUEST FAILED";
  } else if (state.agent1.isRunning) {
    dotState = "running";
    text = "IDEA RESEARCH RUNNING";
  } else if (state.agent2.isRunning) {
    dotState = "running";
    text = "MARKET ANALYSIS RUNNING";
  } else if (bothDone) {
    dotState = "completed";
    text = "VALIDATION REPORT READY";
  } else if (hasCompletedAgent1(state)) {
    dotState = "completed";
    text = "IDEA RESEARCH COMPLETE";
  } else if (state.agent1.status === "failed" || state.agent2.status === "failed") {
    dotState = "failed";
    text = "ACTION NEEDED";
  }

  if (cardStatusDot) cardStatusDot.className = `status-dot status-${dotState}`;
  if (cardStatusText) cardStatusText.textContent = text;

  // Lock form inputs while any request is actively running to prevent conflicting state mutations.
  submitButton.disabled = anyRunning;
  if (runOrchestratorButton) runOrchestratorButton.disabled = anyRunning;
  ideaInput.disabled = anyRunning;
  geographyInput.disabled = anyRunning;
  if (customerInput) customerInput.disabled = anyRunning;
  submitButton.firstElementChild.textContent = state.orchestration.isRunning
    ? "Complete workflow running…"
    : state.agent1.isRunning
    ? "Running Startup Idea Research…"
    : state.agent2.isRunning
      ? "Running Market Analysis…"
      : "Start Validation";
  submitButton.setAttribute("aria-busy", String(anyRunning));
}

function updateAgent2ActionControls() {
  const a1Ready = hasCompletedAgent1(state);
  const a1Failed = state.agent1.status === "failed";
  const a2Busy = state.agent2.isRunning || state.orchestration.isRunning;
  const a1Busy = state.agent1.isRunning || state.orchestration.isRunning;
  const hasSub = state.submission !== null;

  const canRunWithContext = hasSub && a1Ready && !a1Busy && !a2Busy;
  const canRunStandalone = hasSub && a1Failed && !a1Busy && !a2Busy;

  if (a2RunButton) {
    a2RunButton.disabled = !canRunWithContext;
    a2RunButton.setAttribute("aria-busy", String(a2Busy));
    const labelSpan = a2RunButton.firstElementChild;
    if (labelSpan) {
      if (a2Busy) {
        labelSpan.textContent = "Running Market Analysis…";
      } else if (state.agent2.result) {
        labelSpan.textContent = "Re-run Market Analysis";
      } else {
        labelSpan.textContent = "Run Market Analysis";
      }
    }
  }

  if (a2StandaloneButton) {
    a2StandaloneButton.hidden = !canRunStandalone;
    a2StandaloneButton.disabled = a2Busy || a1Busy;
  }

  if (a2CancelButton) a2CancelButton.hidden = !a2Busy;
  if (a2RetryButton) {
    a2RetryButton.hidden = !(
      state.agent2.status === "failed" &&
      !a2Busy &&
      hasSub &&
      (a1Ready || state.agent2.standalone)
    );
  }

  if (dossierRunAgent2Button) {
    dossierRunAgent2Button.hidden = !(canRunWithContext && !state.agent2.result);
    dossierRunAgent2Button.disabled = a2Busy;
  }

  if (a2PlaceholderRunButton) {
    a2PlaceholderRunButton.disabled = !(canRunWithContext || canRunStandalone) || a2Busy;
    const span = a2PlaceholderRunButton.firstElementChild;
    if (span) {
      span.textContent = a2Busy
        ? "Running Market Analysis…"
        : state.agent2.status === "failed"
          ? "Retry Market Analysis"
          : "Run Market Analysis";
    }
  }
}

function syncUnifiedDossier() {
  const showResults = hasAnyResults(state);
  resultsSection.hidden = !showResults;
  navResultsLink.hidden = !showResults;
  if (navReportLink) navReportLink.hidden = !showResults;
  if (railResultsLink) railResultsLink.hidden = !showResults;
  if (navMarketLink) navMarketLink.hidden = !state.agent2.result;

  if (orchestrationReport) {
    orchestrationReport.hidden = !(
      state.orchestration.isRunning || state.orchestration.response || state.orchestration.error
    );
  }
  const orchestrationViewActive = Boolean(
    state.orchestration.isRunning || state.orchestration.response || state.orchestration.error,
  );
  if (orchestrationTab) orchestrationTab.hidden = !orchestrationViewActive;
  if (agent1DossierTab) agent1DossierTab.hidden = orchestrationViewActive;
  if (agent2DossierTab) agent2DossierTab.hidden = orchestrationViewActive;
  if (agent1Dossier) agent1Dossier.hidden = orchestrationViewActive;
  if (agent2ResultsSection) agent2ResultsSection.hidden = orchestrationViewActive;
  renderOrchestrationResults(state.orchestration.response, {
    loading: state.orchestration.isRunning,
    requestError: state.orchestration.error,
    currentRunId: state.submission?.ideaId || "",
  });

  if (!showResults) return;

  if (contextIdea && state.submission) {
    contextIdea.textContent = state.submission.idea;
  }

  // Dual-agent status pills in sticky context bar
  const orchestrationActive = state.orchestration.isRunning || Boolean(state.orchestration.response);
  const shownAgent1Status = orchestrationActive
    ? state.orchestration.agent1.status
    : state.agent1.status;
  const shownAgent2Status = orchestrationActive
    ? state.orchestration.agent2.status
    : state.agent2.status;
  if (a1ResultsStatusBadge) {
    const label = AGENT_STATUS_LABELS[shownAgent1Status] || formatLabel(shownAgent1Status);
    a1ResultsStatusBadge.textContent = `IDEA RESEARCH: ${label.toUpperCase()}`;
    a1ResultsStatusBadge.className = `status-pill status-pill-${shownAgent1Status}`;
  }
  if (a2ResultsStatusBadge) {
    const label = AGENT_STATUS_LABELS[shownAgent2Status] || formatLabel(shownAgent2Status);
    a2ResultsStatusBadge.textContent = `MARKET ANALYSIS: ${label.toUpperCase()}`;
    a2ResultsStatusBadge.className = `status-pill status-pill-${shownAgent2Status}`;
  }
  if (orchestrationStatusBadge && orchestrationActive) {
    const agent3Status = state.orchestration.agent3.status;
    orchestrationStatusBadge.textContent = `WORKFLOW: ${formatLabel(state.orchestration.status).toUpperCase()}`;
    orchestrationStatusBadge.className = `status-pill status-pill-${state.orchestration.status}`;
    const agent3Badge = document.querySelector("#agent3-results-status-badge");
    if (agent3Badge) {
      agent3Badge.textContent = `COMPETITOR ANALYSIS: ${formatLabel(agent3Status).toUpperCase()}`;
      agent3Badge.className = `status-pill status-pill-${agent3Status}`;
    }
  }

  // Source counts summary in sticky bar
  if (contextProviderSummary) {
    const parts = [];
    if (state.submission?.ideaId) parts.push(`Run ${state.submission.ideaId}`);
    if (state.agent1.result?.execution_metadata) {
      const m1 = state.agent1.result.execution_metadata;
      parts.push(`Idea Research: ${m1.unique_sources_count ?? 0} sources`);
    }
    if (state.agent2.result?.execution_metadata) {
      const m2 = state.agent2.result.execution_metadata;
      parts.push(`Market Analysis: ${m2.evidence_items_count ?? 0} sources`);
    }
    contextProviderSummary.textContent = parts.join(" · ");
  }

  if (resultsNotice) {
    if (orchestrationActive && state.orchestration.response) {
      resultsNotice.textContent =
        `Three-agent workflow ${formatLabel(state.orchestration.status).toLowerCase()}. Each agent's status and available output are shown in the sequential workflow report below.`;
    } else if (state.orchestration.isRunning) {
      resultsNotice.textContent = "The complete three-agent workflow is running. The submitted idea remains in the context bar while results are prepared.";
    } else if (state.orchestration.error) {
      resultsNotice.textContent = "The workflow request did not return an aggregate result. Individual agent outcomes are unavailable.";
    } else if (state.agent1.result && state.agent2.result) {
      resultsNotice.textContent =
        "Both active research agents have completed. Review Startup Idea Research, Market Opportunity Analysis, and your consolidated Startup Validation Report below.";
    } else if (state.agent1.result && state.agent2.status === "failed") {
      resultsNotice.textContent =
        "Startup Idea Research results are preserved below. Market Analysis encountered an error—retry Market Analysis anytime from the Validation Workspace.";
    } else if (state.agent1.result) {
      resultsNotice.textContent =
        "Startup Idea Research is ready below. Launch Market Analysis next to evaluate market size, growth, customer demand, and industry opportunities using the same idea.";
    } else if (state.agent2.result) {
      resultsNotice.textContent =
        "Standalone Market Opportunity Analysis is ready below. You can run or retry Startup Idea Research anytime from the Validation Workspace.";
    }
  }

  if (a1SectionsWrap) a1SectionsWrap.hidden = !state.agent1.result;
  if (a1UnavailableNote) {
    a1UnavailableNote.hidden = Boolean(
      state.agent1.result || state.orchestration.response?.agent1?.output,
    );
  }

  if (a2Dashboard) a2Dashboard.hidden = !state.agent2.result;
  if (a2Placeholder) {
    a2Placeholder.hidden = Boolean(
      state.agent2.result || state.orchestration.response?.agent2?.output,
    );
    if (!state.agent2.result) {
      if (state.agent2.status === "running") {
        a2PlaceholderTitle.textContent = "Researching the market opportunity…";
        a2PlaceholderBody.textContent =
          "Running independent web research, extracting market figures, computing transparent TAM/SAM/SOM estimates, and organizing customer demand insights.";
      } else if (state.agent2.status === "failed") {
        a2PlaceholderTitle.textContent = "Market Analysis did not complete—your Idea Research is preserved.";
        a2PlaceholderBody.textContent =
          state.agent2.error ||
          "You can retry Market Analysis on the same startup idea without losing your Startup Idea Research findings.";
      } else {
        a2PlaceholderTitle.textContent = "Ready to analyze the market opportunity.";
        a2PlaceholderBody.textContent =
          "Market Analysis independently researches global and target-country market sizes, growth rates, customer demand, and emerging opportunities—then computes TAM, SAM, and SOM deterministically.";
      }
    }
  }

  renderCombinedSummary(combinedSummaryGrid, state);
  renderSharedContextBanner();
}

function validateSubmission() {
  const result = validateSubmissionFields({
    idea: ideaInput.value,
    target_geography: geographyInput.value,
    target_customer: customerInput?.value || "",
  });
  for (const [name, message] of Object.entries(result.errors)) {
    const input = name === "idea" ? ideaInput : name === "target_geography" ? geographyInput : customerInput;
    const errorNode = fieldErrors[name];
    if (errorNode) {
      errorNode.textContent = message;
      errorNode.hidden = !message;
    }
    input?.setAttribute("aria-invalid", message ? "true" : "false");
  }
  if (!result.valid) {
    const firstInvalid = Object.keys(result.errors).find((name) => result.errors[name]);
    const input = firstInvalid === "idea" ? ideaInput : firstInvalid === "target_geography" ? geographyInput : customerInput;
    input?.focus();
    setFormError("Please correct the highlighted fields before continuing.");
    return null;
  }
  setFormError("");
  return result.fields;
}

async function executeAgent1() {
  if (state.agent1.isRunning || state.agent2.isRunning || state.orchestration.isRunning || !state.submission) return;

  const payload = buildAgent1Payload(state);
  state.agent1.isRunning = true;
  state.agent1.status = "running";
  state.agent1.error = null;
  state.agent1.result = null;
  state.agent1.controller = new AbortController();

  // Reset Agent 2 UI for this new Agent 1 run
  setPanelError(a1ErrorBox, a1ErrorText, "");
  setPanelError(a2ErrorBox, a2ErrorText, "");
  a1CancelButton.hidden = false;
  a1RetryButton.hidden = true;

  setChipState(a1StatusChip, a1StatusDot, "running");
  a1ProgressMessage.textContent =
    "Running Startup Idea Research: clarifying your concept, planning research questions, searching public sources, and organizing evidence…";
  renderPipelineSteps(a1StageList, "running");

  setChipState(a2StatusChip, a2StatusDot, "not_started");
  a2ProgressMessage.textContent =
    "Waiting for Startup Idea Research to finish before unlocking Market Analysis on the same submission.";
  renderAgent2PipelineSteps(a2StageList, "not_started");

  startTimer("agent1", a1ElapsedLabel);
  renderSharedContextBanner();
  updateHeroCardStatus();
  updateAgent2ActionControls();
  syncUnifiedDossier();

  document.querySelector("#research-progress")?.scrollIntoView({
    behavior: scrollBehavior(),
    block: "start",
  });

  try {
    const response = await runAgent1(payload, { signal: state.agent1.controller.signal });
    stopTimer("agent1");
    state.agent1.result = response;

    const overall = response.execution_metadata?.overall_status || "success";
    const mappedStatus =
      overall === "partial_success" || overall === "no_sources" ? "partial" : "completed";
    state.agent1.status = mappedStatus;

    renderPipelineSteps(a1StageList, "completed", response.execution_metadata);
    renderAgent1Results(response, state.submission.idea);

    setChipState(a1StatusChip, a1StatusDot, mappedStatus);
    a1ProgressMessage.textContent =
      mappedStatus === "partial"
        ? "Startup Idea Research partially completed (some searches failed or returned no sources). Available evidence is ready below."
        : "Startup Idea Research completed. Review the findings below, and launch Market Analysis whenever you are ready.";

    // Unlock Agent 2 explicitly (never auto-fabricating or hiding user control)
    a2ProgressMessage.textContent =
      "Startup Idea Research complete. Click 'Run Market Analysis' to launch independent market sizing and opportunity research on the same idea.";
  } catch (error) {
    stopTimer("agent1");
    const safeMsg = formatErrorMessage(error, "Startup Idea Research");
    state.agent1.status = "failed";
    state.agent1.error = safeMsg;
    renderPipelineSteps(a1StageList, "failed");
    setChipState(a1StatusChip, a1StatusDot, "failed", error?.name === "AbortError" ? "Cancelled" : "Failed");
    a1ProgressMessage.textContent = "Startup Idea Research could not complete this request.";
    setPanelError(a1ErrorBox, a1ErrorText, safeMsg);

    const allowRetry = !(error instanceof ApiError && error.status === 422);
    a1RetryButton.hidden = !allowRetry;

    // Do NOT auto-run Agent 2 on Agent 1 failure; explain standalone option honestly
    a2ProgressMessage.textContent =
      "Startup Idea Research failed, so Market Analysis was not started automatically. Retry above, or run Market Analysis standalone using only your submitted idea and geography.";
  } finally {
    state.agent1.isRunning = false;
    state.agent1.controller = null;
    a1CancelButton.hidden = true;
    updateHeroCardStatus();
    updateAgent2ActionControls();
    syncUnifiedDossier();

    if (state.agent1.result) {
      const resultsTitle = document.querySelector("#results-title");
      if (resultsTitle) resultsTitle.focus({ preventScroll: true });
      resultsSection.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
    }
  }
}

async function executeAgent2({ standalone = false } = {}) {
  if (state.agent2.isRunning || state.agent1.isRunning || state.orchestration.isRunning || !state.submission) return;
  if (!standalone && !hasCompletedAgent1(state)) return;

  const payload = buildAgent2Payload(state, { useAgent1Context: !standalone });
  if (!payload) return;

  state.agent2.isRunning = true;
  state.agent2.status = "running";
  state.agent2.error = null;
  state.agent2.standalone = standalone;
  state.agent2.controller = new AbortController();

  setPanelError(a2ErrorBox, a2ErrorText, "");
  setChipState(a2StatusChip, a2StatusDot, "running");
  a2ProgressMessage.textContent = standalone
    ? "Running Market Analysis standalone: researching market size, growth, demand, and opportunities directly from your submitted idea…"
    : "Running Market Analysis: conducting independent web research, calculating TAM/SAM/SOM, and synthesizing market opportunities…";
  renderAgent2PipelineSteps(a2StageList, "running");
  startTimer("agent2", a2ElapsedLabel);

  updateHeroCardStatus();
  updateAgent2ActionControls();
  syncUnifiedDossier();

  try {
    const response = await runAgent2(payload, { signal: state.agent2.controller.signal });
    stopTimer("agent2");

    // Preserve Agent 1 results completely; store and render Agent 2 response
    state.agent2.result = response;
    const mappedStatus =
      response.status === "completed"
        ? "completed"
        : response.status === "failed"
          ? "failed"
          : "partial";
    state.agent2.status = mappedStatus;

    renderAgent2PipelineSteps(a2StageList, mappedStatus, response);
    renderMarketAnalysisResults(response);

    setChipState(a2StatusChip, a2StatusDot, mappedStatus);
    if (mappedStatus === "completed") {
      a2ProgressMessage.textContent =
        "Market Analysis completed. Review Market Opportunity Analysis and your Startup Validation Report below.";
    } else if (mappedStatus === "partial") {
      a2ProgressMessage.textContent =
        "Market Analysis partially completed. Retrieved sources and available calculations are shown below with limitations.";
    } else {
      a2ProgressMessage.textContent =
        "Market Analysis could not retrieve external sources. No figures were fabricated; review limitations or retry.";
      state.agent2.error =
        "External market search returned no usable sources. You can retry Market Analysis without losing your Idea Research results.";
    }
  } catch (error) {
    stopTimer("agent2");
    const safeMsg = formatErrorMessage(error, "Market Analysis");
    // IMPORTANT: Never clear or overwrite state.agent1.result when Agent 2 fails!
    state.agent2.status = "failed";
    state.agent2.error = safeMsg;
    renderAgent2PipelineSteps(a2StageList, "failed");
    setChipState(a2StatusChip, a2StatusDot, "failed", error?.name === "AbortError" ? "Cancelled" : "Failed");
    a2ProgressMessage.textContent =
      "Market Analysis failed. Your completed Startup Idea Research remains intact below.";
    setPanelError(a2ErrorBox, a2ErrorText, safeMsg);
  } finally {
    state.agent2.isRunning = false;
    state.agent2.controller = null;
    updateHeroCardStatus();
    updateAgent2ActionControls();
    syncUnifiedDossier();

    if (state.agent2.result) {
      document.querySelector("#agent2-results")?.scrollIntoView({
        behavior: scrollBehavior(),
        block: "start",
      });
    }
  }
}

async function executeOrchestrator(validated) {
  if (state.orchestration.isRunning || state.agent1.isRunning || state.agent2.isRunning) return;
  startNewSubmission(state, validated);
  // A new submission replaces the visible standalone context just as an Agent 1 run does.
  state.agent1.status = "not_started";
  state.agent1.isRunning = false;
  state.agent1.result = null;
  state.agent1.error = null;
  state.orchestration.isRunning = true;
  state.orchestration.status = "running";
  state.orchestration.controller = new AbortController();
  state.orchestration.error = null;
  state.orchestration.agent1 = { status: "running", output: null, errors: [] };
  state.orchestration.agent2 = { status: "waiting", output: null, errors: [] };
  state.orchestration.agent3 = { status: "waiting", output: null, errors: [] };
  updateHeroCardStatus();
  updateAgent2ActionControls();
  syncUnifiedDossier();
  orchestrationReport?.scrollIntoView({ behavior: scrollBehavior(), block: "start" });

  try {
    const response = await runOrchestrator(buildOrchestratorPayload(state), {
      signal: state.orchestration.controller.signal,
    });
    storeOrchestrationResponse(state, response);
  } catch (error) {
    state.orchestration.status = "failed";
    state.orchestration.error = formatErrorMessage(error, "the complete workflow");
    // A request-level failure provides no trustworthy per-agent outcome.
    state.orchestration.agent1 = { status: "failed", output: null, errors: [] };
    state.orchestration.agent2 = { status: "waiting", output: null, errors: [] };
    state.orchestration.agent3 = { status: "waiting", output: null, errors: [] };
  } finally {
    state.orchestration.isRunning = false;
    state.orchestration.controller = null;
    updateHeroCardStatus();
    updateAgent2ActionControls();
    syncUnifiedDossier();
    orchestrationReport?.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
  }
}

async function initHealthBadge() {
  if (!modeBadge) return;
  const dot = modeBadge.querySelector(".pulse-dot");
  try {
    const health = await checkHealth();
    const mode = healthModeLabel(health);
    modeBadge.replaceChildren(
      ...(dot
        ? [dot, document.createTextNode(` ${mode}`)]
        : [document.createTextNode(mode)]),
    );
    modeBadge.title = healthModeLabel(health) === "API MODE UNKNOWN"
      ? "Health endpoint returned an unrecognized mode or inconsistent live_research value."
      : `Backend health: ${mode}`;
    modeBadge.classList.toggle("badge-online", mode !== "API MODE UNKNOWN");
    modeBadge.classList.toggle("badge-offline", mode === "API MODE UNKNOWN");
  } catch (error) {
    const configurationMissing = error?.code === "api_configuration_missing";
    const label = configurationMissing ? "API CONFIGURATION REQUIRED" : "API UNREACHABLE";
    modeBadge.replaceChildren(
      ...(dot
        ? [dot, document.createTextNode(` ${label}`)]
        : [document.createTextNode(label)]),
    );
    modeBadge.title = error?.message || label;
    modeBadge.classList.add("badge-offline");
  }
}

// Form & Agent 1 event wiring
ideaInput.addEventListener("input", () => {
  updateCharCount();
  if (fieldErrors.idea) { fieldErrors.idea.hidden = true; ideaInput.setAttribute("aria-invalid", "false"); }
  if (!formValidationError.hidden) setFormError("");
});

geographyInput.addEventListener("input", () => {
  if (fieldErrors.target_geography) { fieldErrors.target_geography.hidden = true; geographyInput.setAttribute("aria-invalid", "false"); }
  if (!formValidationError.hidden) setFormError("");
});

customerInput?.addEventListener("input", () => {
  if (fieldErrors.target_customer) { fieldErrors.target_customer.hidden = true; customerInput.setAttribute("aria-invalid", "false"); }
  if (!formValidationError.hidden) setFormError("");
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.agent1.isRunning || state.agent2.isRunning || state.orchestration.isRunning) return;
  const validated = validateSubmission();
  if (!validated) return;
  startNewSubmission(state, validated);
  executeAgent1();
});

runOrchestratorButton?.addEventListener("click", () => {
  if (state.orchestration.isRunning || state.agent1.isRunning || state.agent2.isRunning) return;
  const validated = validateSubmission();
  if (!validated) return;
  executeOrchestrator(validated);
});

a1CancelButton?.addEventListener("click", () => {
  if (state.agent1.controller) state.agent1.controller.abort();
});

a1RetryButton?.addEventListener("click", () => {
  if (state.submission && !state.agent1.isRunning && !state.agent2.isRunning) {
    executeAgent1();
  }
});

// Agent 2 event wiring (all guarded against duplicate clicks)
a2RunButton?.addEventListener("click", () => {
  executeAgent2({ standalone: false });
});

dossierRunAgent2Button?.addEventListener("click", () => {
  executeAgent2({ standalone: false });
});

a2PlaceholderRunButton?.addEventListener("click", () => {
  const useStandalone = !hasCompletedAgent1(state) && state.agent1.status === "failed";
  executeAgent2({ standalone: useStandalone });
});

a2StandaloneButton?.addEventListener("click", () => {
  executeAgent2({ standalone: true });
});

a2CancelButton?.addEventListener("click", () => {
  if (state.agent2.controller) state.agent2.controller.abort();
});

a2RetryButton?.addEventListener("click", () => {
  executeAgent2({ standalone: state.agent2.standalone });
});

// Chapter carousel controls & reduced-motion parallax
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const rail = document.querySelector("#chapter-rail");
if (rail) {
  const scrollCarousel = (distance) => {
    rail.scrollBy({ left: distance, behavior: reducedMotion.matches ? "auto" : "smooth" });
  };
  rail.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      scrollCarousel(event.key === "ArrowRight" ? 260 : -260);
    }
  });
  document.querySelector("#rail-prev")?.addEventListener("click", () => scrollCarousel(-260));
  document.querySelector("#rail-next")?.addEventListener("click", () => scrollCarousel(260));
}

const heroSection = document.querySelector(".hero");
let parallaxFrame = null;
if (heroSection && !reducedMotion.matches) {
  window.addEventListener(
    "scroll",
    () => {
      if (parallaxFrame !== null) return;
      parallaxFrame = window.requestAnimationFrame(() => {
        if (!reducedMotion.matches) {
          const bounds = heroSection.getBoundingClientRect();
          if (bounds.bottom > 0 && bounds.top < window.innerHeight) {
            const drift = Math.max(-16, Math.min(16, (window.innerHeight - bounds.top) * 0.018 - 9));
            heroSection.style.setProperty("--scroll-drift", `${drift}px`);
          }
        }
        parallaxFrame = null;
      });
    },
    { passive: true },
  );
}

// Initial state
updateCharCount();
renderPipelineSteps(a1StageList, "idle");
renderAgent2PipelineSteps(a2StageList, "not_started");
updateHeroCardStatus();
updateAgent2ActionControls();
initHealthBadge();
