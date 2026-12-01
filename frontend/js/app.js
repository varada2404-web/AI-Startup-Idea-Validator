/**
 * PitchCheck — Agent 1 frontend controller.
 * Wires form validation, POST /api/v1/agent1/run, loading/cancel/retry UX,
 * safe error display, and modular result rendering.
 */

import {
  ApiError,
  NetworkError,
  RequestTimeoutError,
  checkHealth,
  runAgent1,
} from "./api.js";
import { MIN_GEOGRAPHY_LENGTH, MIN_IDEA_LENGTH } from "./config.js";
import { renderAgent1Results, renderPipelineSteps } from "./render.js";

const form = document.querySelector("#idea-form");
const ideaInput = document.querySelector("#idea");
const geographyInput = document.querySelector("#target-geography");
const charCount = document.querySelector("#char-count");
const formValidationError = document.querySelector("#form-validation-error");
const submitButton = document.querySelector("#submit-button");
const cancelButton = document.querySelector("#cancel-button");
const retryButton = document.querySelector("#retry-button");

const modeBadge = document.querySelector("#mode-badge");
const cardStatusText = document.querySelector("#card-status-text");
const cardStatusDot = document.querySelector("#card-status-dot");

const runStatusChip = document.querySelector("#run-status");
const progressMessage = document.querySelector("#progress-message");
const progressDot = document.querySelector(".progress-summary .status-dot");
const elapsedLabel = document.querySelector("#elapsed-timer");
const stageList = document.querySelector("#stage-list");
const runErrorBox = document.querySelector("#run-error");
const runErrorText = document.querySelector("#run-error-text");

const resultsSection = document.querySelector("#results");
const navResultsLink = document.querySelector("#nav-results-link");
const railResultsLink = document.querySelector("#rail-results-link");

let isRunning = false;
let activeController = null;
let timerInterval = null;
let lastSubmittedPayload = null;

function updateCharCount() {
  const len = ideaInput.value.length;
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

function setRunError(message, { allowRetry = true } = {}) {
  if (!message) {
    runErrorText.textContent = "";
    runErrorBox.hidden = true;
    retryButton.hidden = true;
    return;
  }
  runErrorText.textContent = message;
  runErrorBox.hidden = false;
  retryButton.hidden = !allowRetry || !lastSubmittedPayload;
}

function setOverallState(state, message) {
  progressMessage.textContent = message;
  progressDot.className = `status-dot status-${state}`;
  if (cardStatusDot) cardStatusDot.className = `status-dot status-${state}`;
  if (cardStatusText) {
    const labels = {
      idle: "READY TO RESEARCH",
      running: "AGENT 01 RUNNING",
      completed: "DOSSIER READY",
      failed: "RUN FAILED",
    };
    cardStatusText.textContent = labels[state] || "READY";
  }
}

function setBusy(busy) {
  isRunning = busy;
  submitButton.disabled = busy;
  ideaInput.disabled = busy;
  geographyInput.disabled = busy;
  submitButton.firstElementChild.textContent = busy
    ? "Running Agent 1 research…"
    : "Start Research";
  submitButton.setAttribute("aria-busy", String(busy));
  cancelButton.hidden = !busy;
}

function startElapsedTimer() {
  stopElapsedTimer();
  const startedAt = Date.now();
  elapsedLabel.textContent = "Elapsed: 0s";
  elapsedLabel.hidden = false;
  timerInterval = window.setInterval(() => {
    const seconds = Math.floor((Date.now() - startedAt) / 1000);
    elapsedLabel.textContent = `Elapsed: ${seconds}s`;
  }, 1000);
}

function stopElapsedTimer() {
  if (timerInterval !== null) {
    window.clearInterval(timerInterval);
    timerInterval = null;
  }
}

function validateSubmission() {
  const idea = ideaInput.value.trim();
  const target_geography = geographyInput.value.trim();

  if (idea.length < MIN_IDEA_LENGTH) {
    setFormError(
      `Please describe your startup idea in at least ${MIN_IDEA_LENGTH} characters (currently ${idea.length}).`,
    );
    ideaInput.focus();
    return null;
  }

  if (target_geography.length < MIN_GEOGRAPHY_LENGTH) {
    setFormError(
      `Please enter a target geography of at least ${MIN_GEOGRAPHY_LENGTH} characters (e.g., India, United States, Germany).`,
    );
    geographyInput.focus();
    return null;
  }

  setFormError("");
  return { idea, target_geography };
}

async function executeAgent1(payload) {
  if (isRunning) return;

  lastSubmittedPayload = payload;
  setRunError("");
  setBusy(true);
  resultsSection.hidden = true;
  navResultsLink.hidden = true;
  if (railResultsLink) railResultsLink.hidden = true;

  runStatusChip.textContent = "Running";
  setOverallState(
    "running",
    "Executing Agent 1: analyzing idea, planning queries, running Tavily web searches, and packaging evidence (typically 30–55s)…",
  );
  renderPipelineSteps(stageList, "running");
  startElapsedTimer();

  const progressSection = document.querySelector("#research-progress");
  if (progressSection) {
    progressSection.scrollIntoView({
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      block: "start",
    });
  }

  activeController = new AbortController();

  try {
    const response = await runAgent1(payload, { signal: activeController.signal });
    stopElapsedTimer();
    renderPipelineSteps(stageList, "completed", response.execution_metadata);
    renderAgent1Results(response, payload.idea);

    const status = response.execution_metadata?.overall_status || "success";
    runStatusChip.textContent = status === "partial_success" ? "Partial Success" : "Completed";
    setOverallState(
      "completed",
      status === "partial_success"
        ? "Agent 1 completed with partial search failures. Available evidence is ready below."
        : "Agent 1 research dossier is ready below.",
    );

    resultsSection.hidden = false;
    navResultsLink.hidden = false;
    if (railResultsLink) railResultsLink.hidden = false;

    const resultsTitle = document.querySelector("#results-title");
    if (resultsTitle) resultsTitle.focus({ preventScroll: true });
    resultsSection.scrollIntoView({
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      block: "start",
    });
  } catch (error) {
    stopElapsedTimer();
    if (error?.name === "AbortError") {
      runStatusChip.textContent = "Cancelled";
      setOverallState("idle", "Research request cancelled. You can adjust your idea and try again.");
      renderPipelineSteps(stageList, "idle");
      setRunError("The Agent 1 request was cancelled before completion.", { allowRetry: true });
    } else if (error instanceof RequestTimeoutError) {
      runStatusChip.textContent = "Timed Out";
      setOverallState("failed", "The Agent 1 request timed out.");
      renderPipelineSteps(stageList, "failed");
      setRunError(error.message, { allowRetry: true });
    } else if (error instanceof NetworkError) {
      runStatusChip.textContent = "Offline";
      setOverallState("failed", "Could not reach the backend server.");
      renderPipelineSteps(stageList, "failed");
      setRunError(
        "Unable to connect to the PitchCheck backend API. Verify the FastAPI server is running and try again.",
        { allowRetry: true },
      );
    } else if (error instanceof ApiError) {
      runStatusChip.textContent = `Error ${error.status || ""}`.trim();
      setOverallState("failed", "Agent 1 could not complete this request.");
      renderPipelineSteps(stageList, "failed");
      setRunError(error.message, { allowRetry: error.status !== 422 });
    } else {
      runStatusChip.textContent = "Failed";
      setOverallState("failed", "An unexpected error occurred.");
      renderPipelineSteps(stageList, "failed");
      setRunError("Something went wrong while running Agent 1. Please try again.", {
        allowRetry: true,
      });
    }
  } finally {
    activeController = null;
    setBusy(false);
  }
}

async function initHealthBadge() {
  if (!modeBadge) return;
  const dot = modeBadge.querySelector(".pulse-dot");
  try {
    await checkHealth();
    modeBadge.replaceChildren(
      ...(dot ? [dot, document.createTextNode(" AGENT 1 LIVE API")] : [document.createTextNode("AGENT 1 LIVE API")]),
    );
    modeBadge.classList.add("badge-online");
  } catch {
    modeBadge.replaceChildren(
      ...(dot ? [dot, document.createTextNode(" API UNREACHABLE")] : [document.createTextNode("API UNREACHABLE")]),
    );
    modeBadge.classList.add("badge-offline");
  }
}

// Event wiring
ideaInput.addEventListener("input", () => {
  updateCharCount();
  if (!formValidationError.hidden) setFormError("");
});

geographyInput.addEventListener("input", () => {
  if (!formValidationError.hidden) setFormError("");
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const payload = validateSubmission();
  if (!payload) return;
  executeAgent1(payload);
});

cancelButton.addEventListener("click", () => {
  if (activeController) activeController.abort();
});

retryButton.addEventListener("click", () => {
  if (lastSubmittedPayload && !isRunning) {
    executeAgent1(lastSubmittedPayload);
  }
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
renderPipelineSteps(stageList, "idle");
initHealthBadge();
