import test from "node:test";
import assert from "node:assert/strict";

class DomNode {
  constructor(tag) {
    this.tagName = tag.toLowerCase();
    this.children = [];
    this.attributes = {};
    this.listeners = new Map();
    this.className = "";
    this.hidden = false;
    this._text = "";
    this.style = {};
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
  addEventListener(eventName, handler) {
    const handlers = this.listeners.get(eventName) || [];
    handlers.push(handler);
    this.listeners.set(eventName, handlers);
  }
  click() {
    for (const handler of this.listeners.get("click") || []) handler();
  }
  get childElementCount() {
    return this.children.filter((child) => child instanceof DomNode).length;
  }
  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }
  get textContent() {
    return this._text + this.children.map((child) => child.textContent).join("");
  }
}

function findAll(root, predicate) {
  const out = [];
  const visit = (node) => {
    if (node instanceof DomNode && predicate(node)) out.push(node);
    for (const child of node.children || []) visit(child);
  };
  visit(root);
  return out;
}

function setupDom() {
  const registry = new Map([
    ["#orchestration-results", new DomNode("div")],
    ["#orchestration-overall-status", new DomNode("span")],
    ["#orchestration-notice", new DomNode("p")],
    ["#combined-summary-grid", new DomNode("div")],
    ["#agent2-confidence-panel", new DomNode("div")],
  ]);
  globalThis.document = {
    createElement: (tag) => new DomNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: (selector) => registry.get(selector) || null,
  };
  return registry;
}

const { renderOrchestrationResults } = await import("../js/render_orchestration.js");
const { renderCombinedSummary } = await import("../js/render_market.js");
const { createValidationState, startNewSubmission, storeOrchestrationResponse } = await import("../js/state.js");

function fullOrchestrationFixture() {
  return {
    run_id: "live-smoke-phase1-001",
    submission: {
      run_id: "live-smoke-phase1-001",
      idea: "An AI-assisted GST invoicing and payment reconciliation SaaS platform for independent clinics in India.",
      target_geography: "India",
      target_customer: "Independent clinics",
    },
    overall_status: "succeeded",
    agent1: {
      status: "succeeded",
      errors: [],
      output: {
        idea_brief: {
          problem: "Independent clinics in India face manual GST invoicing and UPI reconciliation overhead.",
          solution: "AI-assisted GST invoicing and payment reconciliation SaaS.",
          target_customers: ["Independent clinics", "Small medical practices"],
          industry: "Healthcare Technology and Financial Technology",
          business_model: "SaaS",
          target_geography: "India",
          assumptions: ["Clinics struggle with manual GST reconciliation."],
          missing_information: ["Exact monthly SaaS pricing tiers"],
        },
        research_plan: {
          target_geography: "India",
          industry: "Healthcare Technology and Financial Technology",
          queries: [
            {
              category: "market_research",
              query: "medical practice software market size India",
              rationale: "Size the clinic software market in India.",
              priority: "high",
            },
            {
              category: "pricing_and_business_models",
              query: "clinic management software cost India",
              rationale: "Benchmark monthly clinic SaaS pricing.",
              priority: "medium",
            },
          ],
          research_gaps: ["Customer acquisition cost across tier-2 clinics"],
          assumptions_to_validate: ["Clinics prefer flat subscription over transaction fee"],
        },
        search_report: {
          total_queries: 2,
          successful_queries: 2,
          failed_queries: 0,
          unique_sources_count: 2,
          sources: [
            {
              title: "India Digital Health Market",
              url: "https://imarcgroup.example/india-digital-health",
              domain: "imarcgroup.example",
              category: "market_research",
              content: "Digital health adoption is expanding across small Indian clinics.",
              relevance_score: 0.84,
            },
          ],
          errors: [],
        },
        evidence_package: {
          total_sources_received: 2,
          unique_sources: 2,
          duplicate_sources: 0,
          total_categories: 5,
          categories: [
            {
              category: "market_research",
              total_evidence: 1,
              unique_domains: ["imarcgroup.example"],
              coverage_status: "limited",
              evidence_items: [
                {
                  evidence_id: "ev_001",
                  title: "India Digital Health Market",
                  url: "https://imarcgroup.example/india-digital-health",
                  domain: "imarcgroup.example",
                  content_snippet: "Digital health adoption is expanding across small Indian clinics.",
                  research_category: "market_research",
                  originating_queries: ["medical practice software market size India"],
                  relevance_score: 0.84,
                  published_date: "2025-02-01",
                },
              ],
            },
            {
              category: "competitor_research",
              total_evidence: 0,
              unique_domains: [],
              coverage_status: "none",
              evidence_items: [],
            },
          ],
          metadata_quality_summary: { average_completeness: 0.8 },
          uncovered_categories: ["competitor_research"],
          packaging_errors: ["One item lacked published_date"],
        },
        execution_metadata: {
          idea_analysis_provider: "gemini",
          idea_analysis_model: "gemini-3.5-flash-lite",
          idea_analysis_fallback_used: false,
          query_planning_provider: "groq",
          query_planning_model: "openai/gpt-oss-20b",
          query_planning_fallback_used: true,
          unique_sources_count: 2,
          packaged_unique_sources: 2,
          uncovered_categories: ["competitor_research"],
          overall_status: "partial_success",
          errors: [],
        },
      },
    },
    agent2: {
      status: "succeeded",
      errors: [],
      output: {
        status: "partial",
        overall_confidence: "medium",
        market_overview: {
          industry: "Healthcare Technology",
          sub_industry: "Clinic Billing SaaS",
          business_model: "B2B SaaS",
          target_geography: ["India"],
          target_customer_segments: ["Independent clinics"],
        },
        market_size: {
          currency: "USD",
          tam: {
            value: null,
            unit: null,
            currency: "USD",
            method: "unavailable",
            geography: "India",
            unavailable_reason: "No eligible global or target-geography market-size evidence was found.",
            source_ids: [],
          },
          sam: {
            value: null,
            unit: null,
            currency: "USD",
            method: "unavailable",
            geography: "India",
            unavailable_reason: "SAM cannot be computed without an eligible TAM baseline.",
            source_ids: [],
          },
          som: {
            value: null,
            unit: null,
            currency: "USD",
            method: "unavailable",
            geography: "India",
            unavailable_reason: "SOM cannot be computed without an eligible SAM baseline.",
            source_ids: [],
          },
          discrepancies: [
            "Excluded 10 UNVERIFIED market-size fact(s) from calculated estimates; retained as evidence only.",
            "Excluded target-geography market-size facts because no single explicit period and compatible market definition could be established; sources: SRC001.",
          ],
        },
        market_growth: { cagr: 15.0, historical_growth_rate: null, forecast_period: "2025-2030", trends: [], source_ids: ["SRC001"], discrepancies: [] },
        customer_analysis: { primary_segments: [], pain_points: [], demand_signals: [] },
        industry_opportunities: [{ title: "ABDM-compliant clinic billing", description: "Opportunity for unified GST + ABDM tooling.", category: "regulatory_tailwind", source_ids: ["SRC001"] }],
        geographic_opportunities: [],
        evidence: [
          {
            source_id: "SRC001",
            title: "India Healthcare Fintech Outlook",
            url: "https://research.example/india-health-fintech",
            claim: "Growing at 15% CAGR.",
            reliability: "unverified",
            numeric_facts: [{ metric_type: "market_size", value: 12.6, unit: "billion", currency: "USD", geography: "India", year: 2025, raw_excerpt: "$12.6 Bn in 2025" }],
          },
        ],
        limitations: ["TAM unavailable due to conflicting market scopes."],
        execution_metadata: {
          queries_planned: 10,
          queries_executed: 10,
          successful_queries: 10,
          failed_queries: 0,
          raw_results_count: 30,
          deduplicated_results_count: 30,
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
        idea: "AI-assisted GST invoicing SaaS for clinics in India",
        search_status: "succeeded",
        evidence_status: "insufficient",
        competitors: [],
        gap_analysis: [],
        market_gap_claims: [],
        summary: "Search retrieved candidate articles, but no profiles satisfied strict identity and offering attribution.",
        search_queries_used: ["GST invoicing software clinics India"],
        errors: [],
        sources: Array.from({ length: 24 }, (_, idx) => ({
          source_id: `A3-${idx + 1}`,
          url: `https://sources.example/clinic-billing-${idx + 1}`,
          title: `Clinic Software Article ${idx + 1}`,
          query: "GST invoicing software clinics India",
          category: "competitor_research",
          text: `Retrieved excerpt ${idx + 1} discussing clinic billing software in India.`,
          occurrences: [{ query: "GST invoicing software clinics India", category: "competitor_research" }],
        })),
        unavailable_information: ["Validated competitor profiles", "Verified pricing tiers"],
        unsupported_claims_count: 5,
      },
    },
  };
}

test("Consolidated report renders all 5 sections with zero internal agent terminology or Run ID", () => {
  const dom = setupDom();
  const response = fullOrchestrationFixture();
  renderOrchestrationResults(response, { mode: "LIVE" });

  const root = dom.get("#orchestration-results");
  const fullText = root.textContent;

  // All 5 consolidated report sections exist
  for (const title of [
    "Executive Overview",
    "Market Opportunity",
    "Competitive Landscape",
    "Idea Research",
    "Evidence & Confidence",
  ]) {
    assert.ok(fullText.includes(title), `expected report to include section ${title}`);
  }

  // Zero internal/developer jargon or Run ID leaked into customer-facing text
  assert.doesNotMatch(fullText, /\bAgent 1\b|\bAgent 2\b|\bAgent 3\b|Run ID|live-smoke-phase1-001|LangGraph|Sequential research workflow/i);
});

test("Idea Research and Evidence & Confidence render brief, plan, coverage, and packaged sources", () => {
  const dom = setupDom();
  renderOrchestrationResults(fullOrchestrationFixture(), { mode: "LIVE" });

  const root = dom.get("#orchestration-results");
  const ideaSection = findAll(root, (n) => n.attributes["data-section"] === "idea")[0];
  const evidenceSection = findAll(root, (n) => n.attributes["data-section"] === "evidence")[0];
  const ideaText = ideaSection.textContent;
  const evText = evidenceSection.textContent;

  assert.match(ideaText, /Submitted startup idea/);
  assert.match(ideaText, /Your Input/);
  assert.match(ideaText, /AI Interpretation/);
  assert.match(ideaText, /Partial Success/);
  assert.match(ideaText, /Unverified assumptions/);
  assert.match(ideaText, /Missing information & open questions/);
  assert.match(ideaText, /Inspect 2 research queries/);
  assert.match(ideaText, /medical practice software market size India/);
  assert.match(ideaText, /Uncovered research dimensions/);
  assert.match(ideaText, /backup analysis model was used/i);
  assert.match(ideaText, /80%/);

  assert.match(evText, /ev_001/);
  assert.match(evText, /Relevance: 0\.84/);
  assert.match(evText, /Published: 2025-02-01/);
  assert.match(evText, /SRC001/);
  assert.match(evText, /A3-24/);
});

test("Market Opportunity explains unavailable TAM/SAM/SOM transparently with missing inputs and impact", () => {
  const dom = setupDom();
  renderOrchestrationResults(fullOrchestrationFixture(), { mode: "LIVE" });

  const root = dom.get("#orchestration-results");
  const marketSection = findAll(root, (n) => n.attributes["data-section"] === "market")[0];
  const tables = findAll(marketSection, (n) => n.tagName === "table" && n.className === "market-size-table");
  assert.equal(tables.length, 1);
  assert.match(tables[0].textContent, /TAMUnavailable/);

  const text = marketSection.textContent;
  assert.match(text, /TAM — Unavailable/);
  assert.match(text, /Why it is unavailable/);
  assert.match(text, /What is missing/);
  assert.match(text, /What research found/);
  assert.match(text, /What would enable calculation/);
  assert.match(text, /Because TAM could not be established, SAM and SOM cannot be calculated/);
  assert.match(text, /Unavailable · Requires TAM/);
  assert.match(text, /Unavailable · Requires SAM/);
  assert.match(text, /SRC001/);
});

test("Competitive Landscape clearly explains 24 retrieved sources with zero validated competitors", () => {
  const dom = setupDom();
  renderOrchestrationResults(fullOrchestrationFixture(), { mode: "LIVE" });

  const root = dom.get("#orchestration-results");
  const compSection = findAll(root, (n) => n.attributes["data-section"] === "competitors")[0];
  const text = compSection.textContent;

  assert.match(text, /Evidence: Insufficient/);
  assert.match(text, /Search: Succeeded/);
  assert.match(text, /Search retrieved 24 public sources, but no competitor profiles met strict evidence-attribution requirements \(5 unsupported claims omitted\)/);
  assert.match(text, /This does not mean no competitors exist/);
});

test("Mode callout distinguishes DEMO vs LIVE and 6 report navigation tabs isolate sections", () => {
  const dom = setupDom();
  renderOrchestrationResults(fullOrchestrationFixture(), { mode: "DEMO" });
  const root = dom.get("#orchestration-results");
  assert.match(root.textContent, /Demo Preview — Simulated Data/);

  const tabs = findAll(root, (n) => n.tagName === "button" && n.className.includes("orchestration-filter-tab"));
  assert.equal(tabs.length, 6);
  const sections = findAll(root, (n) => Boolean(n.attributes["data-section"]));
  assert.equal(sections.length, 5);
  assert.deepEqual(sections.map((s) => s.hidden), [false, false, false, false, false]);

  // Click Competitive Landscape tab (index 3: all, overview, market, competitors, idea, evidence)
  tabs[3].click();
  assert.deepEqual(
    sections.map((s) => [s.attributes["data-section"], s.hidden]),
    [
      ["overview", true],
      ["market", true],
      ["competitors", false],
      ["idea", true],
      ["evidence", true],
    ],
  );
  assert.equal(tabs[3].attributes["aria-selected"], "true");

  // Click Full Report tab
  tabs[0].click();
  assert.deepEqual(sections.map((s) => s.hidden), [false, false, false, false, false]);
});

test("renderCombinedSummary reflects consolidated product labels for success and partial failure states", () => {
  const dom = setupDom();
  const state = createValidationState();
  state.health = { status: "online", mode: "DEMO", liveResearch: false, label: "DEMO MODE", error: null };
  const fixture = fullOrchestrationFixture();
  startNewSubmission(state, {
    idea: fixture.submission.idea,
    target_geography: fixture.submission.target_geography,
    target_customer: fixture.submission.target_customer,
  });
  storeOrchestrationResponse(state, fixture);

  const container = dom.get("#combined-summary-grid");
  renderCombinedSummary(container, state);
  const fullText = container.textContent;
  assert.match(fullText, /DEMO · Simulated/);
  assert.match(fullText, /Idea ResearchSucceeded/);
  assert.match(fullText, /Market AnalysisSucceeded/);
  assert.match(fullText, /Competitor IntelligenceSucceeded/);
  assert.match(fullText, /0 validated profiles · 24 retrieved sources · Evidence: Insufficient · Search: Succeeded/);
  assert.match(fullText, /Unavailable \(Competitor Intelligence\): Validated competitor profiles/);
  assert.doesNotMatch(fullText, /Agent 1|Agent 2|Agent 3|3-agent workflow/i);

  // Partial failure: Market Analysis failed, Idea Research preserved, Competitor Intelligence skipped
  storeOrchestrationResponse(state, {
    ...fixture,
    overall_status: "partial",
    agent2: { status: "failed", output: null, errors: [{ message: "Market provider timeout" }] },
    agent3: { status: "skipped", output: null, errors: [] },
  });
  renderCombinedSummary(container, state);
  const partialText = container.textContent;
  assert.match(partialText, /Idea ResearchSucceeded/);
  assert.match(partialText, /Market AnalysisFailed/);
  assert.match(partialText, /Competitor IntelligenceSkipped/);
  assert.match(partialText, /Market provider timeout/);
});
