const localHosts = new Set(["localhost", "127.0.0.1", "::1", "[::1]"]);
const isLocal = localHosts.has(window.location.hostname);

if (isLocal) {
  const localOverride = new URLSearchParams(window.location.search).get("apiBase");
  if (localOverride) window.PITCHCHECK_API_BASE = localOverride;
} else {
  try {
    const response = await fetch("/api/runtime-config", { headers: { Accept: "application/json" } });
    const configuration = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(configuration.error || `Runtime configuration returned HTTP ${response.status}.`);
    }
    if (typeof configuration.api_base === "string") {
      window.PITCHCHECK_API_BASE = configuration.api_base;
    } else {
      throw new Error("PITCHCHECK_API_BASE is not configured in the Vercel project environment.");
    }
  } catch (error) {
    window.PITCHCHECK_API_CONFIG_ERROR = error?.message || "Unable to load backend configuration.";
  }
}

await import("./app.js");
