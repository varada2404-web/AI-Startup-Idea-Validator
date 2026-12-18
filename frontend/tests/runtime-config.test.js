import test from "node:test";
import assert from "node:assert/strict";
import { configureApiBase } from "../js/runtime-config.js";
import { initializeHealth } from "../js/health.js";
import { resolveApiBase } from "../js/config.js";

function browserWindow({ origin, hostname, protocol = "https:", search = "", apiBase } = {}) {
  return {
    location: { origin, hostname, protocol, search },
    ...(apiBase === undefined ? {} : { PITCHCHECK_API_BASE: apiBase }),
  };
}

function response(status, payload = {}) {
  return { status, ok: status >= 200 && status < 300, json: async () => payload };
}

test("Render same-origin uses the validated page origin only after runtime route 404", async () => {
  const target = browserWindow({ origin: "https://pitchcheck-ai.onrender.com", hostname: "pitchcheck-ai.onrender.com" });
  let requests = 0;
  await configureApiBase({ browserWindow: target, fetchImpl: async () => { requests += 1; return response(404); }, logger: null });
  assert.equal(requests, 1);
  assert.equal(target.PITCHCHECK_API_BASE, "https://pitchcheck-ai.onrender.com");
  assert.equal(target.PITCHCHECK_API_CONFIG_ERROR, undefined);
});

test("Vercel runtime configuration continues to provide a separate backend origin", async () => {
  const target = browserWindow({ origin: "https://pitchcheck.vercel.app", hostname: "pitchcheck.vercel.app" });
  await configureApiBase({ browserWindow: target, fetchImpl: async () => response(200, { api_base: "https://backend.onrender.com" }), logger: null });
  assert.equal(target.PITCHCHECK_API_BASE, "https://backend.onrender.com");
  assert.equal(resolveApiBase({ configuredBase: target.PITCHCHECK_API_BASE }), "https://backend.onrender.com");
});

test("explicit runtime backend origin takes precedence over deployment lookup", async () => {
  const target = browserWindow({
    origin: "https://pitchcheck.vercel.app",
    hostname: "pitchcheck.vercel.app",
    apiBase: "https://explicit-backend.example.test",
  });
  let requested = false;
  await configureApiBase({ browserWindow: target, fetchImpl: async () => { requested = true; return response(503); }, logger: null });
  assert.equal(requested, false);
  assert.equal(target.PITCHCHECK_API_BASE, "https://explicit-backend.example.test");
});

test("missing runtime configuration does not fall back outside Render or localhost", async () => {
  const target = browserWindow({ origin: "https://pitchcheck.vercel.app", hostname: "pitchcheck.vercel.app" });
  await configureApiBase({ browserWindow: target, fetchImpl: async () => response(503, { error: "PITCHCHECK_API_BASE is not configured." }), logger: null });
  assert.equal(target.PITCHCHECK_API_BASE, undefined);
  assert.match(target.PITCHCHECK_API_CONFIG_ERROR, /not configured/);
  assert.equal(resolveApiBase({ hostname: "pitchcheck.vercel.app", origin: target.location.origin }), null);
});

test("invalid configured backend URL remains invalid and is not replaced by same-origin", async () => {
  const target = browserWindow({ origin: "https://pitchcheck-ai.onrender.com", hostname: "pitchcheck-ai.onrender.com" });
  await configureApiBase({ browserWindow: target, fetchImpl: async () => response(200, { api_base: "https://backend.onrender.com/api/v1" }), logger: null });
  assert.equal(target.PITCHCHECK_API_BASE, "https://backend.onrender.com/api/v1");
  assert.equal(resolveApiBase({ configuredBase: target.PITCHCHECK_API_BASE }), null);
});

test("runtime-config 404 outside Render is a configuration error", async () => {
  const target = browserWindow({ origin: "https://pitchcheck.vercel.app", hostname: "pitchcheck.vercel.app" });
  await configureApiBase({ browserWindow: target, fetchImpl: async () => response(404), logger: null });
  assert.match(target.PITCHCHECK_API_CONFIG_ERROR, /HTTP 404/);
  assert.equal(target.PITCHCHECK_API_BASE, undefined);
});

test("same-origin fallback does not erase genuine runtime configuration request failures", async () => {
  const target = browserWindow({ origin: "https://pitchcheck-ai.onrender.com", hostname: "pitchcheck-ai.onrender.com" });
  await configureApiBase({ browserWindow: target, fetchImpl: async () => { throw new TypeError("network down"); }, logger: null });
  assert.equal(target.PITCHCHECK_API_BASE, undefined);
  assert.equal(target.PITCHCHECK_API_CONFIG_ERROR, "network down");
});

test("localhost retains only its explicit local origin or apiBase override", async () => {
  const local = browserWindow({ origin: "http://localhost:5173", hostname: "localhost" });
  await configureApiBase({ browserWindow: local, fetchImpl: async () => { throw new Error("must not fetch runtime config"); }, logger: null });
  assert.equal(local.PITCHCHECK_API_BASE, "http://localhost:5173");
  const override = browserWindow({ origin: "http://localhost:5173", hostname: "localhost", search: "?apiBase=http://localhost:8000" });
  await configureApiBase({ browserWindow: override, logger: null });
  assert.equal(override.PITCHCHECK_API_BASE, "http://localhost:8000");
});

test("API endpoints append route prefixes once to the configured origin", async () => {
  const priorWindow = globalThis.window;
  globalThis.window = {
    PITCHCHECK_API_BASE: "https://backend.example.test",
    location: { hostname: "pitchcheck.vercel.app", origin: "https://pitchcheck.vercel.app" },
  };
  try {
    const config = await import(`../js/config.js?runtime-config-test=${Date.now()}`);
    assert.equal(config.ENDPOINTS.health, "https://backend.example.test/api/v1/health");
    assert.equal(config.ENDPOINTS.evaluations, "https://backend.example.test/api/v2/evaluations");
    assert.equal(config.API_CONFIGURATION_ERROR, "");
  } finally {
    if (priorWindow === undefined) delete globalThis.window;
    else globalThis.window = priorWindow;
  }
});

function healthHarness() {
  const classes = new Set();
  const modeBadge = {
    textContent: "CONNECTING",
    title: "",
    classList: {
      add: (name) => classes.add(name),
      toggle: (name, enabled) => enabled ? classes.add(name) : classes.delete(name),
    },
  };
  const state = { health: { status: "connecting", mode: null, liveResearch: null, label: "CONNECTING", error: null } };
  const logs = [];
  return { modeBadge, state, logs, logger: { error: (...args) => logs.push(args) } };
}

test("successful health check displays connected mode and records online state", async () => {
  const harness = healthHarness();
  let called = false;
  await initializeHealth({ ...harness, configurationError: "", checkHealth: async () => { called = true; return { status: "ok", mode: "DEMO", live_research: false }; } });
  assert.equal(called, true);
  assert.equal(harness.modeBadge.textContent, "DEMO MODE");
  assert.equal(harness.state.health.status, "online");
  assert.equal(harness.state.health.error, null);
});

test("failed health check is reported as unreachable with structured logging", async () => {
  const harness = healthHarness();
  await initializeHealth({ ...harness, configurationError: "", checkHealth: async () => { throw new Error("connection refused"); } });
  assert.equal(harness.modeBadge.textContent, "API UNREACHABLE");
  assert.equal(harness.state.health.status, "offline");
  assert.equal(harness.logs[0][0], "pitchcheck.health_initialization_failed");
  assert.equal(harness.logs[0][1].stage, "health_check");
});

test("configuration errors stop health request and retain a distinct diagnostic", async () => {
  const harness = healthHarness();
  let called = false;
  await initializeHealth({ ...harness, configurationError: "Backend URL is invalid", checkHealth: async () => { called = true; } });
  assert.equal(called, false);
  assert.equal(harness.modeBadge.textContent, "BACKEND NOT CONFIGURED");
  assert.equal(harness.modeBadge.title, "Backend URL is invalid");
  assert.equal(harness.logs[0][1].stage, "configuration");
});
