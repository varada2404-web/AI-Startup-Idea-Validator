const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "::1", "[::1]"]);

function validatedOrigin(value) {
  if (typeof value !== "string" || !value.trim()) return null;
  try {
    const parsed = new URL(value.trim());
    if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password ||
      parsed.pathname !== "/" || parsed.search || parsed.hash) return null;
    return parsed.origin;
  } catch {
    return null;
  }
}

function isRenderOrigin(location) {
  return location.protocol === "https:" &&
    (location.hostname === "onrender.com" || location.hostname.endsWith(".onrender.com"));
}

function logConfigurationError(logger, error, stage) {
  logger?.error?.("pitchcheck.api_configuration_failed", {
    stage,
    error: {
      name: error?.name || "Error",
      message: error?.message || "Unable to load backend configuration.",
    },
  });
}

export async function configureApiBase({
  browserWindow = globalThis.window,
  fetchImpl = globalThis.fetch,
  logger = globalThis.console,
} = {}) {
  if (!browserWindow) return;
  delete browserWindow.PITCHCHECK_API_CONFIG_ERROR;

  const explicitBase = browserWindow.PITCHCHECK_API_BASE;
  const localHosts = LOCAL_HOSTS.has(browserWindow.location.hostname);
  const localOverride = localHosts
    ? new URLSearchParams(browserWindow.location.search).get("apiBase")
    : null;
  if (localOverride) {
    browserWindow.PITCHCHECK_API_BASE = localOverride;
    return;
  }
  if (typeof explicitBase === "string" && explicitBase.trim()) return;
  if (localHosts) {
    browserWindow.PITCHCHECK_API_BASE = validatedOrigin(browserWindow.location.origin) || "";
    return;
  }

  try {
    const response = await fetchImpl("/api/runtime-config", {
      headers: { Accept: "application/json" },
    });
    const configuration = await response.json().catch(() => ({}));
    if (response.ok) {
      if (typeof configuration.api_base !== "string") {
        throw new Error("Runtime configuration did not include api_base.");
      }
      // Keep invalid explicit configuration visible; config.js will reject it.
      browserWindow.PITCHCHECK_API_BASE = configuration.api_base;
      return;
    }

    // The Render FastAPI app serves the static frontend but has no Vercel
    // function route. Only that specific 404 may use a validated same-origin URL.
    if (response.status === 404 && isRenderOrigin(browserWindow.location)) {
      browserWindow.PITCHCHECK_API_BASE = validatedOrigin(browserWindow.location.origin) || "";
      if (browserWindow.PITCHCHECK_API_BASE) return;
      throw new Error("The Render page origin is not a valid HTTP(S) backend origin.");
    }
    throw new Error(configuration.error || `Runtime configuration returned HTTP ${response.status}.`);
  } catch (error) {
    browserWindow.PITCHCHECK_API_CONFIG_ERROR = error?.message || "Unable to load backend configuration.";
    logConfigurationError(logger, error, "runtime_config");
  }
}
