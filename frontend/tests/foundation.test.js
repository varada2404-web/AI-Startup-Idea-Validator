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

test("landing page presents a single primary validation action with zero internal agent terminology or Run ID", async () => {
  const html = await readFile(new URL("../index.html", import.meta.url), "utf8");
  const css = await readFile(new URL("../css/styles.css", import.meta.url), "utf8");
  const summaryRenderer = await readFile(new URL("../js/render_market.js", import.meta.url), "utf8");

  // Single primary workflow CTA inside #idea-form
  const formMatch = html.match(/<form id="idea-form"[\s\S]*?<\/form>/);
  assert.ok(formMatch, "expected #idea-form in index.html");
  const formButtons = [...formMatch[0].matchAll(/<button\b[^>]*>([\s\S]*?)<\/button>/g)];
  assert.equal(formButtons.length, 1, "validation form must have exactly one primary action button");
  assert.match(formButtons[0][1], /Generate Validation Report/);

  // Strip HTML comments and hidden legacy compatibility anchor before checking visible customer copy
  const visibleHtml = html
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<div id="agent2-results"[\s\S]*?<\/div>/g, "");

  assert.match(visibleHtml, /Idea Research/);
  assert.match(visibleHtml, /Market Opportunity/);
  assert.match(visibleHtml, /Competitive Landscape/);
  assert.match(visibleHtml, /Understanding your idea/);
  assert.match(visibleHtml, /Researching the market/);
  assert.match(visibleHtml, /Evaluating competitors/);
  assert.match(visibleHtml, /Preparing your validation report/);
  assert.doesNotMatch(visibleHtml, /Agent 1|Agent 2|Agent 3|3-AGENT WORKFLOW|Sequential research workflow|Run ID|LangGraph|Coming soon|ALSO PLANNED/i);
  const summaryCode = summaryRenderer
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/\/\/[^\n]*/g, "");
  assert.doesNotMatch(summaryCode, /Coming Soon|3-agent workflow|Agent 1|Agent 2|Agent 3/i);

  // Responsive & accessibility CSS checks
  assert.match(css, /@media \(max-width: 1024px\)/);
  assert.match(css, /@media \(max-width: 720px\)/);
  assert.match(css, /prefers-reduced-motion/);
  assert.match(css, /:focus-visible/);
  assert.match(html, /class="skip-link"/);
  assert.match(html, /aria-live="polite"/);
});
