import { healthModeLabel } from "./api.js";

export async function initializeHealth({
  configurationError,
  checkHealth,
  modeBadge,
  state,
  logger = globalThis.console,
}) {
  if (configurationError) {
    modeBadge.textContent = "BACKEND NOT CONFIGURED";
    modeBadge.classList.add("badge-offline");
    modeBadge.title = configurationError;
    state.health.status = "offline";
    state.health.error = configurationError;
    logger?.error?.("pitchcheck.health_initialization_failed", {
      stage: "configuration",
      error: { name: "ConfigurationError", message: configurationError },
    });
    return;
  }

  try {
    const health = await checkHealth();
    const label = healthModeLabel(health);
    state.health.status = "online";
    state.health.mode = health?.mode === "DEMO" || health?.mode === "LIVE" ? health.mode : null;
    state.health.liveResearch = typeof health?.live_research === "boolean" ? health.live_research : null;
    state.health.label = label;
    state.health.error = null;
    modeBadge.textContent = label;
    modeBadge.classList.toggle("badge-online", label === "LIVE RESEARCH");
    modeBadge.classList.toggle("badge-offline", label === "API MODE UNKNOWN");
  } catch (error) {
    state.health.status = "offline";
    state.health.error = error?.message || "Health check failed.";
    modeBadge.textContent = "API UNREACHABLE";
    modeBadge.classList.add("badge-offline");
    logger?.error?.("pitchcheck.health_initialization_failed", {
      stage: "health_check",
      error: {
        name: error?.name || "Error",
        message: error?.message || "Health check failed.",
      },
    });
  }
}
