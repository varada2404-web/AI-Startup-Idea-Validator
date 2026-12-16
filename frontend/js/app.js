/**
 * PitchCheck — Customer-facing startup validation application controller.
 * Manages idea submission, honest validation progress, cancellation & retry,
 * operating-mode disclosure, and consolidated validation report rendering.
 */

import {
  ApiError,
  NetworkError,
  RequestTimeoutError,
  checkHealth,
  healthModeLabel,
  runOrchestrator,
} from "./api.js";
import { clearChildren, createBadge, formatLabel } from "./dom.js";
import { renderCombinedSummary } from "./render_market.js";
import { renderOrchestrationResults } from "./render_orchestration.js";
import {
  applyOrchestrationCancellation,
  applyOrchestrationFailure,
  buildOrchestratorPayload,
  createValidationState,
  hasAnyResults,
  snapshotCompletedUpstream,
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

// Header, operating mode & Hero status
const modeBadge = document.querySelector("#mode-badge");
const modeBanner = document.querySelector("#mode-banner");
const modeBannerBadge = document.querySelector("#mode-banner-badge");
const modeBannerText = document.querySelector("#mode-banner-text");
const retryHealthButton = document.querySelector("#retry-health-button");
const cardStatusText = document.querySelector("#card-status-text");
const cardStatusDot = document.querySelector("#card-status-dot");

// Validation progress stepper elements
const progressSection = document.querySelector("#validation-progress");
const progressMessage = document.querySelector("#validation-progress-message");
const progressIndeterminateBar = document.querySelector("#progress-indeterminate-bar");
const sharedBanner = document.querySelector("#shared-idea-banner");
const sharedIdeaText = document.querySelector("#shared-idea-text");
const sharedIdeaTags = document.querySelector("#shared-idea-tags");
const orchestrationStatusBadge = document.querySelector("#orchestration-overall-status");
const orchestrationCancelButton = document.querySelector("#orchestration-cancel-button");
const orchestrationRetryButton = document.querySelector("#orchestration-retry-button");

const stepNodes = {
  idea: {
    item: document.querySelector("#step-idea"),
    status: document.querySelector("#step-idea-status"),
    detail: document.querySelector("#step-idea-detail"),
    defaultDetail: "Clarifying problem framing, customer segments, and core assumptions.",
  },
  market: {
    item: document.querySelector("#step-market"),
    status: document.querySelector("#step-market-status"),
    detail: document.querySelector("#step-market-detail"),
    defaultDetail: "Evaluating market sizing, growth signals, demand, and opportunities.",
  },
  competitors: {
    item: document.querySelector("#step-competitors"),
    status: document.querySelector("#step-competitors-status"),
    detail: document.querySelector("#step-competitors-detail"),
    defaultDetail: "Identifying alternatives, positioning, and source-attributed claims.",
  },
  report: {
    item: document.querySelector("#step-report"),
    status: document.querySelector("#step-report-status"),
    detail: document.querySelector("#step-report-detail"),
    defaultDetail: "Consolidating findings, confidence notes, and verifiable sources.",
  },
};

// Consolidated report & navigation elements
const resultsSection = document.querySelector("#results");
const navResultsLink = document.querySelector("#nav-results-link");
const contextIdea = document.querySelector("#context-idea");
const contextProviderSummary = document.querySelector("#context-provider-summary");
const resultsStatusBadge = document.querySelector("#results-status-badge");
const resultsNotice = document.querySelector("#results-notice");
const combinedSummaryGrid = document.querySelector("#combined-summary-grid");

const state = createValidationState();

function scrollBehavior() {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return "auto";
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
}

function updateCharCount() {
  if (!charCount || !ideaInput) return;
  const len = Array.from(ideaInput.value).length;
  charCount.textContent = `${len.toLocaleString()} characters`;
}

function setFormError(message) {
  if (!formValidationError) return;
  if (!message) {
    formValidationError.textContent = "";
    formValidationError.hidden = true;
    return;
  }
  formValidationError.textContent = message;
  formValidationError.hidden = false;
}

function formatErrorMessage(error) {
  if (error?.name === "AbortError") {
    return "Validation request was cancelled in the browser before a response was returned. Background research may still finish on the server.";
  }
  if (error instanceof RequestTimeoutError) {
    return "The validation request took longer than expected. External research providers may be busy—please try again.";
  }
  if (error instanceof NetworkError) {
    return "Unable to reach the PitchCheck server. Verify your connection and try again.";
  }
  if (error instanceof ApiError) {
    return error.message;
  }
  return "We could not complete your validation report right now. Please try again.";
}

function setStepState(key, visualState, badgeLabel, detailText = null) {
  const node = stepNodes[key];
  if (!node) return;
  if (node.item) node.item.className = `stepper-item step-${visualState}`;
  if (node.status) node.status.textContent = badgeLabel;
  if (node.detail) node.detail.textContent = detailText || node.defaultDetail;
}

function renderSharedSubmissionStrip() {
  if (!sharedBanner || !state.submission) return;
  sharedBanner.hidden = false;
  if (sharedIdeaText) sharedIdeaText.textContent = state.submission.idea;
  if (sharedIdeaTags) {
    clearChildren(sharedIdeaTags);
    sharedIdeaTags.append(createBadge(state.submission.targetGeography, "user"));
    if (state.submission.targetCustomer) {
      sharedIdeaTags.append(createBadge(state.submission.targetCustomer, "model"));
    }
    const industry = state.orchestration.agent1.output?.idea_brief?.industry;
    if (industry) {
      sharedIdeaTags.append(createBadge(industry, "accent"));
    }
  }
}

function updateHeroCardStatus() {
  const running = state.orchestration.isRunning;

  let dotState = "idle";
  let text = "READY";
  if (running) {
    dotState = "running";
    text = "VALIDATING";
  } else if (state.orchestration.cancelled) {
    dotState = "idle";
    text = "CANCELLED";
  } else if (state.orchestration.response?.overall_status) {
    const status = state.orchestration.status;
    dotState = status === "failed" ? "failed" : "completed";
    text =
      status === "succeeded"
        ? "REPORT READY"
        : status === "partial"
          ? "PARTIAL REPORT READY"
          : "ATTENTION NEEDED";
  } else if (state.orchestration.error) {
    dotState = "failed";
    text = "ATTENTION NEEDED";
  }

  if (cardStatusDot) cardStatusDot.className = `status-dot status-${dotState}`;
  if (cardStatusText) cardStatusText.textContent = text;

  if (submitButton) {
    submitButton.disabled = running;
    submitButton.setAttribute("aria-busy", String(running));
    if (submitButton.firstElementChild) {
      submitButton.firstElementChild.textContent = running
        ? "Generating Validation Report…"
        : "Generate Validation Report";
    }
  }
  if (ideaInput) ideaInput.disabled = running;
  if (geographyInput) geographyInput.disabled = running;
  if (customerInput) customerInput.disabled = running;
}

function syncValidationStepper() {
  const orch = state.orchestration;

  if (progressIndeterminateBar) {
    progressIndeterminateBar.hidden = !orch.isRunning;
  }

  if (orch.isRunning) {
    if (progressMessage) {
      progressMessage.textContent =
        "Researching your startup idea, market opportunity, and competitive landscape. Stage results will update once research completes.";
    }
    setStepState("idea", "active", "In Progress", "Analyzing your concept, target customers, and research questions.");
    setStepState("market", "pending", "Pending", "Will evaluate market sizing, growth, demand, and opportunities.");
    setStepState("competitors", "pending", "Pending", "Will identify alternatives and verify public source evidence.");
    setStepState("report", "pending", "Pending", "Will consolidate all findings and sources into your report.");
    return;
  }

  if (orch.cancelled) {
    const preservedIdea = Boolean(orch.agent1.output);
    const preservedMarket = Boolean(orch.agent2.output);
    if (progressMessage) {
      progressMessage.textContent = preservedIdea || preservedMarket
        ? "Validation request was cancelled in the browser. Earlier completed findings remain preserved below."
        : "Validation request was cancelled in the browser before results returned. You can try again anytime.";
    }
    if (preservedIdea) {
      const m1 = orch.agent1.output.execution_metadata || {};
      const srcCount = m1.packaged_unique_sources ?? m1.unique_sources_count ?? 0;
      setStepState("idea", "completed", "Preserved", `Preserved completed idea research (${srcCount} source${srcCount === 1 ? "" : "s"}).`);
    } else {
      setStepState("idea", "cancelled", "Cancelled", "Cancelled before idea research returned.");
    }
    if (preservedMarket) {
      const evCount = orch.agent2.output.evidence?.length ?? 0;
      setStepState("market", "completed", "Preserved", `Preserved completed market analysis (${evCount} source${evCount === 1 ? "" : "s"}).`);
    } else {
      setStepState("market", "cancelled", "Cancelled", "Cancelled before market analysis returned.");
    }
    setStepState("competitors", "cancelled", "Cancelled", "Cancelled before competitor research returned.");
    setStepState("report", "cancelled", "Cancelled", "Report generation was cancelled in the browser.");
    return;
  }

  if (orch.response) {
    const a1 = orch.agent1;
    const a2 = orch.agent2;
    const a3 = orch.agent3;

    if (a1.status === "succeeded") {
      const m1 = a1.output?.execution_metadata || {};
      const srcCount = m1.packaged_unique_sources ?? m1.unique_sources_count ?? 0;
      const partial = m1.overall_status === "partial_success" || m1.overall_status === "no_sources";
      setStepState(
        "idea",
        partial ? "partial" : "completed",
        partial ? "Partial" : "Completed",
        `Structured brief completed with ${srcCount} unique source${srcCount === 1 ? "" : "s"}.`,
      );
    } else if (a1.status === "failed") {
      setStepState("idea", "failed", "Failed", a1.errors[0]?.message || "Could not complete idea research.");
    } else {
      setStepState("idea", "pending", formatLabel(a1.status));
    }

    if (a2.status === "succeeded") {
      const rStatus = a2.output?.status || "completed";
      const evCount = a2.output?.evidence?.length ?? a2.output?.execution_metadata?.evidence_items_count ?? 0;
      const visual = rStatus === "completed" ? "completed" : rStatus === "failed" ? "failed" : "partial";
      setStepState(
        "market",
        visual,
        rStatus === "completed" ? "Completed" : formatLabel(rStatus),
        `Reviewed ${evCount} market source${evCount === 1 ? "" : "s"} (${formatLabel(rStatus).toLowerCase()} coverage).`,
      );
    } else if (a2.status === "skipped") {
      setStepState("market", "skipped", "Skipped", "Skipped because idea research did not complete.");
    } else if (a2.status === "failed") {
      setStepState("market", "failed", "Failed", a2.errors[0]?.message || "Market research could not complete.");
    } else {
      setStepState("market", "pending", formatLabel(a2.status));
    }

    if (a3.status === "succeeded") {
      const compCount = Array.isArray(a3.output?.competitors) ? a3.output.competitors.length : 0;
      const srcCount = Array.isArray(a3.output?.sources) ? a3.output.sources.length : 0;
      const insufficient = a3.output?.evidence_status === "insufficient" || a3.output?.search_status === "partial";
      setStepState(
        "competitors",
        insufficient ? "partial" : "completed",
        insufficient ? "Limited Evidence" : "Completed",
        `${compCount} validated profile${compCount === 1 ? "" : "s"} from ${srcCount} source${srcCount === 1 ? "" : "s"}.`,
      );
    } else if (a3.status === "skipped") {
      setStepState("competitors", "skipped", "Skipped", "Skipped because earlier research did not complete.");
    } else if (a3.status === "failed") {
      setStepState("competitors", "failed", "Failed", a3.errors[0]?.message || "Competitor analysis could not complete.");
    } else {
      setStepState("competitors", "pending", formatLabel(a3.status));
    }

    const overall = orch.status;
    if (overall === "succeeded") {
      setStepState("report", "completed", "Completed", "Your full startup validation report is ready below.");
      if (progressMessage) {
        progressMessage.textContent = "Validation complete. Explore your consolidated report sections below.";
      }
    } else if (overall === "partial") {
      setStepState("report", "partial", "Partial", "Partial validation report ready; completed findings are preserved below.");
      if (progressMessage) {
        progressMessage.textContent = "Validation finished with partial results. Available findings and limitations are shown below.";
      }
    } else {
      setStepState("report", "failed", "Unavailable", "Unable to assemble a complete validation report.");
      if (progressMessage) {
        progressMessage.textContent = "Research could not be completed. Review the notice below and try again.";
      }
    }
    return;
  }

  if (orch.error) {
    if (progressMessage) {
      progressMessage.textContent = "We could not complete the validation request. You can try again below.";
    }
    setStepState("idea", "failed", "Failed", "Request did not return research results.");
    setStepState("market", "pending", "Not Run", "Did not run because the request failed.");
    setStepState("competitors", "pending", "Not Run", "Did not run because the request failed.");
    setStepState("report", "failed", "Unavailable", "No validation report could be generated.");
    return;
  }

  // Default initial state
  if (progressMessage) {
    progressMessage.textContent = "Enter your startup idea above and select Generate Validation Report to begin.";
  }
  setStepState("idea", "pending", "Pending");
  setStepState("market", "pending", "Pending");
  setStepState("competitors", "pending", "Pending");
  setStepState("report", "pending", "Pending");
}

function syncConsolidatedReport() {
  const orch = state.orchestration;
  const hasReportContent = Boolean(orch.response);
  const showResultsSection = hasReportContent;

  if (resultsSection) resultsSection.hidden = !showResultsSection;
  if (navResultsLink) navResultsLink.hidden = !showResultsSection;

  if (orchestrationCancelButton) {
    orchestrationCancelButton.hidden = !orch.isRunning;
  }
  if (orchestrationRetryButton) {
    const canRetry =
      !orch.isRunning &&
      Boolean(state.submission) &&
      (orch.cancelled ||
        Boolean(orch.error) ||
        orch.status === "failed" ||
        orch.status === "partial");
    orchestrationRetryButton.hidden = !canRetry;
  }

  renderOrchestrationResults(orch.response, {
    loading: orch.isRunning,
    requestError: orch.error,
    cancelled: orch.cancelled,
    cancelMessage: orch.cancelMessage || "",
    mode: state.health.mode,
  });

  if (combinedSummaryGrid) {
    renderCombinedSummary(combinedSummaryGrid, state);
  }
  renderSharedSubmissionStrip();

  if (!showResultsSection) return;

  if (contextIdea && state.submission) {
    contextIdea.textContent = state.submission.idea;
  }

  if (resultsStatusBadge) {
    const status = orch.cancelled ? "cancelled" : orch.status;
    const labelMap = {
      succeeded: "COMPLETED",
      partial: "PARTIAL RESULTS",
      cancelled: "CANCELLED",
      failed: "UNABLE TO COMPLETE",
    };
    resultsStatusBadge.textContent = labelMap[status] || formatLabel(status).toUpperCase();
    resultsStatusBadge.className = `status-pill status-pill-${status}`;
  }

  if (contextProviderSummary) {
    const parts = [];
    if (state.health.mode === "DEMO") parts.push("Demo Preview (Simulated)");
    else if (state.health.mode === "LIVE") parts.push("Live Research");
    const a1Sources =
      orch.agent1.output?.evidence_package?.unique_sources ??
      orch.agent1.output?.search_report?.unique_sources_count ??
      0;
    const a2Sources = orch.agent2.output?.evidence?.length ?? 0;
    const a3Sources = Array.isArray(orch.agent3.output?.sources) ? orch.agent3.output.sources.length : 0;
    const total = a1Sources + a2Sources + a3Sources;
    parts.push(`${total} supporting source${total === 1 ? "" : "s"}`);
    contextProviderSummary.textContent = parts.join(" · ");
  }

  if (resultsNotice) {
    if (orch.cancelled) {
      resultsNotice.textContent =
        "The latest validation request was cancelled in the browser. Earlier completed findings remain preserved below.";
    } else if (orch.status === "succeeded") {
      const prefix = state.health.mode === "DEMO" ? "Simulated demo preview — " : "";
      resultsNotice.textContent =
        `${prefix}Review the Executive Overview, Market Opportunity, Competitive Landscape, Idea Research, and Evidence & Confidence sections below.`;
    } else if (orch.status === "partial") {
      resultsNotice.textContent =
        "Validation completed with partial coverage. Completed sections are available below alongside documented limitations.";
    } else {
      resultsNotice.textContent =
        "Validation could not complete all stages. Review any available details and try again above.";
    }
  }
}

function validateSubmission() {
  const result = validateSubmissionFields({
    idea: ideaInput?.value || "",
    target_geography: geographyInput?.value || "",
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
    setFormError("Please correct the highlighted fields before generating your report.");
    return null;
  }
  setFormError("");
  return result.fields;
}

async function executeValidation(validated) {
  if (state.orchestration.isRunning) return;
  const upstreamSnapshot = snapshotCompletedUpstream(state);
  startNewSubmission(state, validated);

  state.orchestration.isRunning = true;
  state.orchestration.status = "running";
  state.orchestration.cancelled = false;
  state.orchestration.cancelMessage = null;
  state.orchestration.controller = new AbortController();
  state.orchestration.error = null;
  state.orchestration.agent1 = { status: "running", output: null, errors: [] };
  state.orchestration.agent2 = { status: "waiting", output: null, errors: [] };
  state.orchestration.agent3 = { status: "waiting", output: null, errors: [] };

  updateHeroCardStatus();
  syncValidationStepper();
  syncConsolidatedReport();
  progressSection?.scrollIntoView({ behavior: scrollBehavior(), block: "start" });

  try {
    const response = await runOrchestrator(buildOrchestratorPayload(state), {
      signal: state.orchestration.controller.signal,
    });
    storeOrchestrationResponse(state, response);
  } catch (error) {
    if (error?.name === "AbortError") {
      applyOrchestrationCancellation(
        state,
        upstreamSnapshot,
        "Validation request was cancelled in the browser before a response was returned. Background research may still finish on the server.",
      );
    } else {
      applyOrchestrationFailure(state, formatErrorMessage(error));
    }
  } finally {
    state.orchestration.isRunning = false;
    state.orchestration.controller = null;
    updateHeroCardStatus();
    syncValidationStepper();
    syncConsolidatedReport();

    if (state.orchestration.response && !state.orchestration.cancelled) {
      const resultsTitle = document.querySelector("#results-title");
      resultsTitle?.focus?.({ preventScroll: true });
      resultsSection?.scrollIntoView?.({ behavior: scrollBehavior(), block: "start" });
    }
  }
}

function renderModeBanner() {
  if (!modeBanner) return;
  const { status, mode, label, error } = state.health;
  if (status === "connecting") {
    modeBanner.hidden = true;
    return;
  }
  modeBanner.hidden = false;
  if (mode === "DEMO") {
    modeBanner.className = "mode-banner mode-banner-demo";
    if (modeBannerBadge) {
      modeBannerBadge.textContent = "DEMO PREVIEW · SIMULATED";
      modeBannerBadge.className = "pill-tag pill-warn";
    }
    if (modeBannerText) {
      modeBannerText.textContent =
        "Running in Demo mode with local sample data. Displayed market figures, competitors, and sources are illustrative placeholders—not live market research.";
    }
    if (retryHealthButton) retryHealthButton.hidden = true;
    return;
  }
  if (mode === "LIVE") {
    modeBanner.className = "mode-banner mode-banner-live";
    if (modeBannerBadge) {
      modeBannerBadge.textContent = "LIVE RESEARCH";
      modeBannerBadge.className = "pill-tag pill-user";
    }
    if (modeBannerText) {
      modeBannerText.textContent =
        "Live research is enabled. External web excerpts and automated summaries are not independently audited facts.";
    }
    if (retryHealthButton) retryHealthButton.hidden = true;
    return;
  }
  modeBanner.className = "mode-banner mode-banner-offline";
  if (modeBannerBadge) {
    modeBannerBadge.textContent = label || "CONNECTION UNAVAILABLE";
    modeBannerBadge.className = "pill-tag pill-missing";
  }
  if (modeBannerText) {
    modeBannerText.textContent =
      error || "Unable to verify PitchCheck server status. Check your connection and retry.";
  }
  if (retryHealthButton) retryHealthButton.hidden = false;
}

async function initHealthBadge() {
  if (!modeBadge) return;
  const dot = modeBadge.querySelector(".pulse-dot");
  state.health = { status: "connecting", mode: null, liveResearch: null, label: "CONNECTING", error: null };
  modeBadge.classList.remove("badge-online", "badge-demo", "badge-offline");
  try {
    const health = await checkHealth();
    const label = healthModeLabel(health);
    const isDemo = label === "DEMO MODE";
    const isLive = label === "LIVE RESEARCH";
    state.health = {
      status: isDemo || isLive ? "online" : "offline",
      mode: isDemo ? "DEMO" : isLive ? "LIVE" : null,
      liveResearch: typeof health?.live_research === "boolean" ? health.live_research : null,
      label,
      error:
        isDemo || isLive
          ? null
          : "Health check returned an unrecognized operating mode.",
    };
    modeBadge.replaceChildren(
      ...(dot
        ? [dot, document.createTextNode(` ${label}`)]
        : [document.createTextNode(label)]),
    );
    modeBadge.title = state.health.error || `Operating mode: ${label}`;
    modeBadge.classList.toggle("badge-online", isLive);
    modeBadge.classList.toggle("badge-demo", isDemo);
    modeBadge.classList.toggle("badge-offline", !isDemo && !isLive);
  } catch (error) {
    const configurationMissing = error?.code === "api_configuration_missing";
    const label = configurationMissing ? "API CONFIGURATION REQUIRED" : "API UNREACHABLE";
    state.health = {
      status: "offline",
      mode: null,
      liveResearch: null,
      label,
      error: error?.message || label,
    };
    modeBadge.replaceChildren(
      ...(dot
        ? [dot, document.createTextNode(` ${label}`)]
        : [document.createTextNode(label)]),
    );
    modeBadge.title = state.health.error;
    modeBadge.classList.add("badge-offline");
  }
  renderModeBanner();
  if (hasAnyResults(state)) syncConsolidatedReport();
}

// Event wiring
ideaInput?.addEventListener("input", () => {
  updateCharCount();
  if (fieldErrors.idea) { fieldErrors.idea.hidden = true; ideaInput.setAttribute("aria-invalid", "false"); }
  if (formValidationError && !formValidationError.hidden) setFormError("");
});

geographyInput?.addEventListener("input", () => {
  if (fieldErrors.target_geography) { fieldErrors.target_geography.hidden = true; geographyInput.setAttribute("aria-invalid", "false"); }
  if (formValidationError && !formValidationError.hidden) setFormError("");
});

customerInput?.addEventListener("input", () => {
  if (fieldErrors.target_customer) { fieldErrors.target_customer.hidden = true; customerInput.setAttribute("aria-invalid", "false"); }
  if (formValidationError && !formValidationError.hidden) setFormError("");
});

form?.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.orchestration.isRunning) return;
  const validated = validateSubmission();
  if (!validated) return;
  executeValidation(validated);
});

orchestrationCancelButton?.addEventListener("click", () => {
  if (state.orchestration.controller) state.orchestration.controller.abort();
});

orchestrationRetryButton?.addEventListener("click", () => {
  if (!state.submission || state.orchestration.isRunning) return;
  executeValidation({
    idea: state.submission.idea,
    target_geography: state.submission.targetGeography,
    target_customer: state.submission.targetCustomer || "",
  });
});

retryHealthButton?.addEventListener("click", () => {
  initHealthBadge();
});

// Initial render
updateCharCount();
updateHeroCardStatus();
syncValidationStepper();
initHealthBadge();
