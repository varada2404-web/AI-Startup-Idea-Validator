import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolveApiBase } from "../js/config.js";
import { healthModeLabel } from "../js/api.js";
import { validateSubmissionFields } from "../js/state.js";

test("API base uses configured backend, permits local origin, and requires production configuration", () => {
  assert.equal(resolveApiBase({ configuredBase: " https://backend.example.test/ ", hostname: "pitchcheck.test" }), "https://backend.example.test");
  assert.equal(resolveApiBase({ hostname: "localhost", origin: "http://localhost:5500" }), "http://localhost:5500");
  assert.equal(resolveApiBase({ hostname: "pitchcheck.test", origin: "https://pitchcheck.test" }), null);
  assert.equal(resolveApiBase({ configuredBase: "javascript:alert(1)", hostname: "pitchcheck.test" }), null);
  assert.equal(resolveApiBase({ configuredBase: "https://backend.example.test/api/v1", hostname: "pitchcheck.test" }), null);
});

test("submission validation enforces backend character limits and optional customer", () => {
  const valid = validateSubmissionFields({ idea: "i".repeat(20), target_geography: "IN" });
  assert.equal(valid.valid, true);
  assert.equal(validateSubmissionFields({ idea: "i".repeat(4000), target_geography: "g".repeat(120), target_customer: "c".repeat(300) }).valid, true);
  assert.match(validateSubmissionFields({ idea: "i".repeat(4001), target_geography: "g".repeat(121) }).errors.idea, /4,000/);
  assert.match(validateSubmissionFields({ idea: "i".repeat(20), target_geography: "g".repeat(121) }).errors.target_geography, /120/);
  assert.match(validateSubmissionFields({ idea: "i".repeat(20), target_geography: "IN", target_customer: "c".repeat(301) }).errors.target_customer, /300/);
});

test("health status distinguishes demo and live research from unknown combinations", () => {
  assert.equal(healthModeLabel({ mode: "DEMO", live_research: false }), "DEMO MODE");
  assert.equal(healthModeLabel({ mode: "LIVE", live_research: true }), "LIVE RESEARCH");
  assert.equal(healthModeLabel({ mode: "DEMO", live_research: true }), "API MODE UNKNOWN");
  assert.equal(healthModeLabel({ status: "ok" }), "API MODE UNKNOWN");
});

test("landing page labels the three-agent sequential workflow without coming-soon claims", async () => {
  const html = await readFile(new URL("../index.html", import.meta.url), "utf8");
  const summaryRenderer = await readFile(new URL("../js/render_market.js", import.meta.url), "utf8");
  assert.match(html, /3-AGENT WORKFLOW/);
  assert.match(html, /Run complete 3-agent workflow/);
  assert.match(html, /Agent 1 → Agent 2 → Agent 3/);
  assert.doesNotMatch(html, /2 ACTIVE AGENTS|Coming soon|ALSO PLANNED/i);
  assert.doesNotMatch(summaryRenderer, /Coming Soon/i);
});
