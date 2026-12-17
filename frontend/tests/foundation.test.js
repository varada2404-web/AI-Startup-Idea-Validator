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

test("landing page presents the two-phase six-agent evaluation workflow", async () => {
  const html = await readFile(new URL("../index.html", import.meta.url), "utf8");
  const css = await readFile(new URL("../css/styles.css", import.meta.url), "utf8");
  const agentConfig = await readFile(new URL("../js/config.js", import.meta.url), "utf8");
  const summaryRenderer = await readFile(new URL("../js/render_market.js", import.meta.url), "utf8");

  // One submission action; cancellation is separate and hidden until a request runs.
  const formMatch = html.match(/<form id="idea-form"[\s\S]*?<\/form>/);
  assert.ok(formMatch, "expected #idea-form in index.html");
  const formButtons = [...formMatch[0].matchAll(/<button\b[^>]*>([\s\S]*?)<\/button>/g)];
  assert.equal(formButtons.filter(([markup]) => /class="primary-button"/.test(markup)).length, 1, "form has one primary action");
  assert.match(formButtons.find(([markup]) => /class="primary-button"/.test(markup))[1], /Run full evaluation/);
  assert.match(formMatch[0], /id="retry-evaluation-button"[^>]*hidden/);
  assert.match(formMatch[0], /id="cancel-evaluation-button"[^>]*hidden/);
  assert.match(formMatch[0], /\/api\/v2\/evaluations/);

  const visibleHtml = html.replace(/<!--[\s\S]*?-->/g, "");
  for (const label of ["Startup Idea Research", "Market Analysis", "Competitor Analysis", "SWOT & Risk Analysis", "MVP Recommendations", "Go-to-Market Strategy"]) {
    assert.match(agentConfig, new RegExp(label.replaceAll("&", "&")));
  }
  assert.match(visibleHtml, /Parallel/);
  assert.match(visibleHtml, /POST \/api\/v2\/evaluations/);
  assert.doesNotMatch(visibleHtml, /Coming soon|Coming Soon|2 ACTIVE AGENTS/i);
  const summaryCode = summaryRenderer
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/\/\/[^\n]*/g, "");
  assert.doesNotMatch(summaryCode, /Coming Soon|3-agent workflow/i);

  // Responsive & accessibility CSS checks
  assert.match(css, /@media \(max-width: 1024px\)/);
  assert.match(css, /@media \(max-width: 720px\)/);
  assert.match(css, /prefers-reduced-motion/);
  assert.match(css, /:focus-visible/);
  assert.match(html, /class="skip-link"/);
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /maxlength="4000"/);
  assert.match(html, /maxlength="120"/);
  assert.match(html, /maxlength="300"/);
  assert.match(html, /src="\/js\/bootstrap.js"/);
});
