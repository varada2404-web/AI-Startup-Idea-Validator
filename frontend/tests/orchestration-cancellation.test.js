import test from "node:test";
import assert from "node:assert/strict";

class MiniClassList {
  constructor(owner) {
    this.owner = owner;
  }
  _set() {
    return new Set(String(this.owner.className || "").split(/\s+/).filter(Boolean));
  }
  _save(set) {
    this.owner.className = [...set].join(" ");
  }
  add(...tokens) {
    const s = this._set();
    for (const t of tokens) if (t) s.add(t);
    this._save(s);
  }
  remove(...tokens) {
    const s = this._set();
    for (const t of tokens) s.delete(t);
    this._save(s);
  }
  toggle(token, force) {
    const s = this._set();
    const shouldAdd = force === undefined ? !s.has(token) : Boolean(force);
    if (shouldAdd) s.add(token);
    else s.delete(token);
    this._save(s);
    return shouldAdd;
  }
  contains(token) {
    return this._set().has(token);
  }
}

class HarnessElement {
  constructor(tagName, id = "") {
    this.tagName = tagName.toLowerCase();
    this.id = id;
    this.children = [];
    this.attributes = {};
    this.listeners = new Map();
    this.className = "";
    this.classList = new MiniClassList(this);
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.href = "";
    this.title = "";
    this.style = { setProperty() {} };
    this._text = "";
  }
  append(...nodes) {
    for (const node of nodes) {
      this.children.push(typeof node === "string" ? { textContent: node, children: [] } : node);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this._text = "";
    this.append(...nodes);
  }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
  }
  getAttribute(name) {
    return this.attributes[name] ?? null;
  }
  addEventListener(eventName, handler) {
    const list = this.listeners.get(eventName) || [];
    list.push(handler);
    this.listeners.set(eventName, list);
  }
  dispatch(eventName, event = {}) {
    const evt = { preventDefault() {}, ...event };
    for (const handler of this.listeners.get(eventName) || []) handler(evt);
  }
  click() {
    if (!this.disabled) this.dispatch("click");
  }
  focus() {}
  scrollIntoView() {}
  querySelector(selector) {
    const cls = selector.startsWith(".") ? selector.slice(1) : null;
    if (!cls) return null;
    const visit = (node) => {
      if (node instanceof HarnessElement && node.classList.contains(cls)) return node;
      for (const child of node.children || []) {
        const hit = visit(child);
        if (hit) return hit;
      }
      return null;
    };
    return visit(this);
  }
  get firstElementChild() {
    return this.children.find((child) => child instanceof HarnessElement) || null;
  }
  get childElementCount() {
    return this.children.filter((child) => child instanceof HarnessElement).length;
  }
  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }
  get textContent() {
    return this._text + this.children.map((child) => child.textContent).join("");
  }
}

function makeOrchestrationSuccess(idea = "An AI-assisted GST invoicing SaaS for clinics in India.") {
  return {
    run_id: "orch-run-001",
    submission: {
      run_id: "orch-run-001",
      idea,
      target_geography: "India",
      target_customer: "Independent clinics",
    },
    overall_status: "succeeded",
    agent1: {
      status: "succeeded",
      errors: [],
      output: {
        idea_brief: {
          problem: "Manual GST billing overhead for independent clinics.",
          solution: "AI-assisted GST invoicing and reconciliation SaaS.",
          target_customers: ["Independent clinics"],
          industry: "Healthcare FinTech",
          business_model: "B2B SaaS",
          target_geography: "India",
          assumptions: ["Clinics need automated GST reconciliation."],
          missing_information: ["Monthly pricing tiers"],
        },
        research_plan: { target_geography: "India", industry: "Healthcare FinTech", queries: [], research_gaps: [], assumptions_to_validate: [] },
        search_report: { total_queries: 1, successful_queries: 1, failed_queries: 0, unique_sources_count: 1, sources: [], errors: [] },
        evidence_package: {
          total_sources_received: 1,
          unique_sources: 1,
          duplicate_sources: 0,
          total_categories: 5,
          categories: [
            {
              category: "market_research",
              total_evidence: 1,
              unique_domains: ["evidence.example"],
              coverage_status: "limited",
              evidence_items: [
                {
                  evidence_id: "ev_a1_01",
                  title: "India Clinic Software Report",
                  url: "https://evidence.example/clinic-software",
                  domain: "evidence.example",
                  content_snippet: "Independent clinics in India are adopting cloud GST tools.",
                  research_category: "market_research",
                  originating_queries: ["clinic billing software India"],
                  relevance_score: 0.9,
                },
              ],
            },
          ],
          metadata_quality_summary: { average_completeness: 0.8 },
          uncovered_categories: [],
          packaging_errors: [],
        },
        execution_metadata: { overall_status: "success", unique_sources_count: 1, packaged_unique_sources: 1, uncovered_categories: [], errors: [] },
      },
    },
    agent2: {
      status: "succeeded",
      errors: [],
      output: {
        agent: "market_analysis",
        status: "completed",
        idea_id: "run-001",
        market_overview: {
          industry: "Healthcare FinTech",
          sub_industry: "Clinic GST SaaS",
          business_model: "B2B SaaS",
          target_geography: ["India"],
          target_customer_segments: ["Independent clinics"],
        },
        market_size: {
          currency: "USD",
          tam: { value: 2.5, unit: "billion", currency: "USD", method: "top_down", year: 2025, geography: "India", source_ids: ["SRC001"], assumptions: [] },
          sam: { value: 0.4, unit: "billion", currency: "USD", method: "bottom_up", year: 2025, geography: "India", source_ids: ["SRC001"], assumptions: [] },
          som: { value: null, unit: null, currency: "USD", method: "unavailable", unavailable_reason: "No sourced or caller-provided realistic obtainable market share was available to compute SOM without inventing capture assumptions.", source_ids: [], assumptions: [] },
          discrepancies: [],
        },
        market_growth: { cagr: 14.5, historical_growth_rate: null, forecast_period: "2025-2030", trends: [], source_ids: ["SRC001"], discrepancies: [] },
        customer_analysis: { primary_segments: [], pain_points: [], demand_signals: [] },
        industry_opportunities: [{ title: "ABDM digitization", description: "Clinics adopting digital billing.", category: "regulatory", source_ids: ["SRC001"] }],
        geographic_opportunities: [],
        evidence: [
          {
            source_id: "SRC001",
            title: "India Healthcare SaaS Study",
            url: "https://market.example/india-health-saas",
            claim: "India clinic software market is valued at USD 2.5 billion.",
            reliability: "industry_report",
            numeric_facts: [],
          },
        ],
        limitations: ["Public clinic counts vary by state."],
        overall_confidence: "medium",
        execution_metadata: {
          queries_planned: 6,
          queries_executed: 6,
          successful_queries: 6,
          failed_queries: 0,
          raw_results_count: 10,
          deduplicated_results_count: 6,
          evidence_items_count: 1,
          llm_calls: {},
          llm_degraded: false,
          search_degraded: false,
        },
      },
    },
    agent3: {
      status: "succeeded",
      errors: [],
      output: {
        idea,
        search_status: "succeeded",
        evidence_status: "insufficient",
        competitors: [],
        gap_analysis: [],
        market_gap_claims: [],
        summary: "No profiles satisfied strict attribution.",
        search_queries_used: ["clinic GST billing India"],
        errors: [],
        sources: [
          {
            source_id: "A3-1",
            url: "https://comp.example/clinic-tools",
            title: "Clinic tools overview",
            query: "clinic GST billing India",
            category: "competitor_research",
            text: "Overview of clinic billing tools in India.",
            occurrences: [],
          },
        ],
        unavailable_information: ["Validated profiles"],
        unsupported_claims_count: 1,
      },
    },
  };
}

let importCounter = 0;

async function bootAppWithFetch(fetchHandler) {
  const ids = [
    ["#idea-form", "form"],
    ["#idea", "textarea"],
    ["#target-geography", "input"],
    ["#target-customer", "input"],
    ["#char-count", "span"],
    ["#form-validation-error", "div"],
    ["#idea-error", "span"],
    ["#geography-error", "span"],
    ["#customer-error", "span"],
    ["#submit-button", "button"],
    ["#mode-badge", "span"],
    ["#mode-banner", "div"],
    ["#mode-banner-badge", "span"],
    ["#mode-banner-text", "p"],
    ["#retry-health-button", "button"],
    ["#card-status-text", "span"],
    ["#card-status-dot", "span"],
    ["#validation-progress", "section"],
    ["#validation-progress-message", "p"],
    ["#progress-indeterminate-bar", "div"],
    ["#shared-idea-banner", "div"],
    ["#shared-idea-text", "p"],
    ["#shared-idea-tags", "div"],
    ["#orchestration-overall-status", "span"],
    ["#orchestration-cancel-button", "button"],
    ["#orchestration-retry-button", "button"],
    ["#orchestration-notice", "p"],
    ["#step-idea", "li"],
    ["#step-idea-status", "span"],
    ["#step-idea-detail", "span"],
    ["#step-market", "li"],
    ["#step-market-status", "span"],
    ["#step-market-detail", "span"],
    ["#step-competitors", "li"],
    ["#step-competitors-status", "span"],
    ["#step-competitors-detail", "span"],
    ["#step-report", "li"],
    ["#step-report-status", "span"],
    ["#step-report-detail", "span"],
    ["#results", "section"],
    ["#results-title", "h2"],
    ["#nav-results-link", "a"],
    ["#context-idea", "p"],
    ["#context-provider-summary", "span"],
    ["#results-status-badge", "span"],
    ["#results-notice", "p"],
    ["#orchestration-report", "div"],
    ["#orchestration-results", "div"],
    ["#combined-summary-grid", "div"],
    ["#agent2-confidence-panel", "div"],
  ];

  const dom = new Map();
  for (const [selector, tag] of ids) {
    dom.set(selector, new HarnessElement(tag, selector.slice(1)));
  }
  dom.get("#submit-button").append(new HarnessElement("span"));
  const dot = new HarnessElement("span");
  dot.className = "pulse-dot";
  dom.get("#mode-badge").append(dot);
  for (const hiddenSel of [
    "#orchestration-cancel-button",
    "#orchestration-retry-button",
    "#progress-indeterminate-bar",
    "#results",
  ]) {
    dom.get(hiddenSel).hidden = true;
  }

  globalThis.window = {
    location: { origin: "https://pitchcheck.example", hostname: "pitchcheck.example" },
    PITCHCHECK_API_BASE: "https://api.pitchcheck.example",
    matchMedia: () => ({ matches: true }),
    addEventListener() {},
  };
  globalThis.document = {
    querySelector: (selector) => dom.get(selector) || null,
    createElement: (tag) => new HarnessElement(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
  };
  globalThis.fetch = fetchHandler;

  importCounter += 1;
  await import(`../js/app.js?redesign_case=${importCounter}`);
  await new Promise((resolve) => setTimeout(resolve, 10));
  return dom;
}

function jsonRes(body, status = 200) {
  return { ok: status >= 200 && status < 300, status, json: async () => body };
}

async function flushMicrotasks() {
  for (let i = 0; i < 6; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
}

test("1. Intentional cancellation updates 4-stage stepper, Cancelled chip, hero status, and retry recovery", async () => {
  let orchestratorCallCount = 0;
  let aborted = false;

  const dom = await bootAppWithFetch(async (url, options = {}) => {
    if (url.endsWith("/api/v1/health")) {
      return jsonRes({ status: "ok", mode: "DEMO", live_research: false, live_providers_enabled: false });
    }
    if (url.endsWith("/api/v1/orchestrator/run")) {
      orchestratorCallCount += 1;
      if (orchestratorCallCount === 1) {
        return new Promise((_resolve, reject) => {
          options.signal.addEventListener("abort", () => {
            aborted = true;
            reject(new DOMException("Aborted", "AbortError"));
          });
        });
      }
      return jsonRes(makeOrchestrationSuccess());
    }
    throw new Error(`Unexpected URL: ${url}`);
  });

  dom.get("#idea").value = "An AI-assisted GST invoicing SaaS for independent clinics in India.";
  dom.get("#target-geography").value = "India";
  dom.get("#target-customer").value = "Independent clinics";

  dom.get("#idea-form").dispatch("submit");
  await flushMicrotasks();

  // Honest in-flight state without invented percentages or fake completions
  assert.equal(dom.get("#submit-button").disabled, true);
  assert.equal(dom.get("#submit-button").getAttribute("aria-busy"), "true");
  assert.equal(dom.get("#progress-indeterminate-bar").hidden, false);
  assert.equal(dom.get("#orchestration-cancel-button").hidden, false);
  assert.equal(dom.get("#orchestration-retry-button").hidden, true);
  assert.equal(dom.get("#card-status-text").textContent, "VALIDATING");
  assert.equal(dom.get("#orchestration-overall-status").textContent, "IN PROGRESS");
  assert.equal(dom.get("#step-idea-status").textContent, "In Progress");
  assert.equal(dom.get("#step-market-status").textContent, "Pending");
  assert.equal(dom.get("#step-competitors-status").textContent, "Pending");
  assert.equal(dom.get("#step-report-status").textContent, "Pending");

  // Cancel in flight
  dom.get("#orchestration-cancel-button").click();
  await flushMicrotasks();

  assert.equal(aborted, true);
  assert.equal(dom.get("#orchestration-overall-status").textContent, "CANCELLED");
  assert.equal(dom.get("#orchestration-overall-status").className, "status-pill status-pill-cancelled");
  assert.equal(dom.get("#card-status-text").textContent, "CANCELLED");
  assert.equal(dom.get("#card-status-dot").className, "status-dot status-idle");
  assert.equal(dom.get("#step-idea-status").textContent, "Cancelled");
  assert.equal(dom.get("#step-report-status").textContent, "Cancelled");
  assert.equal(dom.get("#progress-indeterminate-bar").hidden, true);
  assert.equal(dom.get("#orchestration-cancel-button").hidden, true);
  assert.equal(dom.get("#orchestration-retry-button").hidden, false);
  assert.equal(dom.get("#submit-button").disabled, false);
  assert.equal(dom.get("#submit-button").getAttribute("aria-busy"), "false");
  assert.match(dom.get("#orchestration-notice").textContent, /cancelled in the browser/i);
  assert.match(dom.get("#orchestration-notice").textContent, /may still finish on the server/i);

  // Retry succeeds and hides Retry/Cancel controls
  dom.get("#orchestration-retry-button").click();
  await flushMicrotasks();
  assert.equal(orchestratorCallCount, 2);
  assert.equal(dom.get("#orchestration-overall-status").textContent, "COMPLETED");
  assert.equal(dom.get("#card-status-text").textContent, "REPORT READY");
  assert.equal(dom.get("#step-idea-status").textContent, "Completed");
  assert.equal(dom.get("#step-market-status").textContent, "Completed");
  assert.equal(dom.get("#step-report-status").textContent, "Completed");
  assert.equal(dom.get("#results").hidden, false);
  assert.equal(dom.get("#orchestration-cancel-button").hidden, true);
  assert.equal(dom.get("#orchestration-retry-button").hidden, true);
});

test("2. Genuine failure shows Unable to Complete, error callout, Attention Needed, and Try Again", async () => {
  const dom = await bootAppWithFetch(async (url) => {
    if (url.endsWith("/api/v1/health")) {
      return jsonRes({ status: "ok", mode: "DEMO", live_research: false, live_providers_enabled: false });
    }
    if (url.endsWith("/api/v1/orchestrator/run")) {
      return jsonRes({ detail: { code: "orchestration_request_failed", message: "Research service unavailable." } }, 503);
    }
    throw new Error(`Unexpected URL: ${url}`);
  });

  dom.get("#idea").value = "An AI-assisted GST invoicing SaaS for independent clinics in India.";
  dom.get("#target-geography").value = "India";
  dom.get("#idea-form").dispatch("submit");
  await flushMicrotasks();

  assert.equal(dom.get("#orchestration-overall-status").textContent, "UNABLE TO COMPLETE");
  assert.equal(dom.get("#orchestration-overall-status").className, "status-pill status-pill-failed");
  assert.equal(dom.get("#card-status-text").textContent, "ATTENTION NEEDED");
  assert.equal(dom.get("#card-status-dot").className, "status-dot status-failed");
  assert.equal(dom.get("#step-idea-status").textContent, "Failed");
  assert.match(dom.get("#orchestration-notice").textContent, /Research service unavailable/);
  assert.equal(dom.get("#orchestration-cancel-button").hidden, true);
  assert.equal(dom.get("#orchestration-retry-button").hidden, false);
});

test("3. Partial failure preserves completed sections and enables Try Again", async () => {
  const partialPayload = makeOrchestrationSuccess();
  partialPayload.overall_status = "partial";
  partialPayload.agent3 = { status: "failed", output: null, errors: [{ message: "Competitor search timed out." }] };

  const dom = await bootAppWithFetch(async (url) => {
    if (url.endsWith("/api/v1/health")) {
      return jsonRes({ status: "ok", mode: "LIVE", live_research: true, live_providers_enabled: true });
    }
    if (url.endsWith("/api/v1/orchestrator/run")) {
      return jsonRes(partialPayload);
    }
    throw new Error(`Unexpected URL: ${url}`);
  });

  dom.get("#idea").value = "An AI-assisted GST invoicing SaaS for independent clinics in India.";
  dom.get("#target-geography").value = "India";
  dom.get("#idea-form").dispatch("submit");
  await flushMicrotasks();

  assert.equal(dom.get("#orchestration-overall-status").textContent, "PARTIAL RESULTS");
  assert.equal(dom.get("#card-status-text").textContent, "PARTIAL REPORT READY");
  assert.equal(dom.get("#step-idea-status").textContent, "Completed");
  assert.equal(dom.get("#step-market-status").textContent, "Completed");
  assert.equal(dom.get("#step-competitors-status").textContent, "Failed");
  assert.equal(dom.get("#step-report-status").textContent, "Partial");
  assert.equal(dom.get("#orchestration-retry-button").hidden, false);
  assert.match(dom.get("#orchestration-results").textContent, /USD 2\.5 billion/);
  assert.match(dom.get("#orchestration-results").textContent, /Competitor search timed out/);
});

test("4. Cancelling a subsequent run preserves earlier completed Idea Research and Market Analysis evidence", async () => {
  let orchCalls = 0;
  const dom = await bootAppWithFetch(async (url, options = {}) => {
    if (url.endsWith("/api/v1/health")) {
      return jsonRes({ status: "ok", mode: "DEMO", live_research: false, live_providers_enabled: false });
    }
    if (url.endsWith("/api/v1/orchestrator/run")) {
      orchCalls += 1;
      if (orchCalls === 1) return jsonRes(makeOrchestrationSuccess());
      return new Promise((_resolve, reject) => {
        options.signal.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    }
    throw new Error(`Unexpected URL: ${url}`);
  });

  dom.get("#idea").value = "An AI-assisted GST invoicing SaaS for independent clinics in India.";
  dom.get("#target-geography").value = "India";

  // First validation succeeds
  dom.get("#idea-form").dispatch("submit");
  await flushMicrotasks();
  assert.equal(dom.get("#orchestration-overall-status").textContent, "COMPLETED");

  // Second validation cancelled mid-flight
  dom.get("#idea-form").dispatch("submit");
  await flushMicrotasks();
  dom.get("#orchestration-cancel-button").click();
  await flushMicrotasks();

  assert.equal(dom.get("#orchestration-overall-status").textContent, "CANCELLED");
  assert.equal(dom.get("#card-status-text").textContent, "CANCELLED");
  assert.equal(dom.get("#step-idea-status").textContent, "Preserved");
  assert.equal(dom.get("#step-market-status").textContent, "Preserved");
  assert.equal(dom.get("#step-competitors-status").textContent, "Cancelled");
  assert.equal(dom.get("#results").hidden, false);
  assert.match(dom.get("#orchestration-results").textContent, /ev_a1_01/);
  assert.match(dom.get("#orchestration-results").textContent, /India Healthcare SaaS Study/);
  assert.match(dom.get("#orchestration-results").textContent, /USD 2\.5 billion/);
});
