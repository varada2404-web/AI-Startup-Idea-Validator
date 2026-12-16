import test from "node:test";
import assert from "node:assert/strict";

class TestElement {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.attributes = {};
    this.className = "";
    this._text = "";
  }
  append(...nodes) {
    for (const node of nodes) this.children.push(typeof node === "string" ? new TestText(node) : node);
  }
  replaceChildren(...nodes) { this.children = []; this._text = ""; this.append(...nodes); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  get childElementCount() { return this.children.filter((child) => child instanceof TestElement).length; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
}

class TestText {
  constructor(text) { this.textContent = text; }
}

function findAll(root, predicate) {
  const found = [];
  const visit = (node) => {
    if (node instanceof TestElement && predicate(node)) found.push(node);
    for (const child of node.children || []) visit(child);
  };
  visit(root);
  return found;
}

function setupDocument() {
  const nodes = new Map([
    ["#orchestration-results", new TestElement("div")],
    ["#orchestration-overall-status", new TestElement("span")],
    ["#orchestration-run-id", new TestElement("code")],
    ["#orchestration-notice", new TestElement("p")],
  ]);
  globalThis.document = {
    querySelector: (selector) => nodes.get(selector) || null,
    createElement: (tag) => new TestElement(tag),
  };
  return Object.fromEntries(nodes);
}

function profileFixture(name, competitorType = "direct", official = false) {
  const identityId = `identity-${name}`;
  const offeringId = `offering-${name}`;
  const identityUrl = `https://research.example/${encodeURIComponent(name)}`;
  const identityText = `${name} is a company that provides inventory management software.`;
  const offeringText = `${name} provides inventory management software for small retailers.`;
  const identity = {
    field: "competitor_identity", text: identityText, claim_type: "source_attributed",
    source_ids: [identityId],
    source_excerpts: [{ source_id: identityId, excerpt: identityText, source_url: identityUrl, source_title: `${name} company overview` }],
  };
  const offering = {
    field: "offering", text: offeringText, claim_type: "source_attributed",
    source_ids: [offeringId],
    source_excerpts: [{ source_id: offeringId, excerpt: offeringText, source_url: `https://catalog.example/${encodeURIComponent(name)}`, source_title: `${name} inventory product` }],
  };
  const inference = {
    field: "strength", text: "The offering may suit retailers seeking a combined inventory workflow.",
    claim_type: "inference", inference_basis: "Analytical inference: The cited product description presents an inventory workflow for small retailers.",
    source_ids: [offeringId],
    source_excerpts: [{ source_id: offeringId, excerpt: offeringText, source_url: offering.source_excerpts[0].source_url, source_title: offering.source_excerpts[0].source_title }],
  };
  const claims = [identity, offering, inference];
  const sources = [
    { source_id: identityId, url: identityUrl, title: `${name} company overview`, query: "inventory software companies", category: "competitor_research", text: identityText, occurrences: [{ query: "inventory software companies", category: "competitor_research" }] },
    { source_id: offeringId, url: offering.source_excerpts[0].source_url, title: offering.source_excerpts[0].source_title, query: "retail inventory software", category: "product_research", text: offeringText, occurrences: [{ query: "retail inventory software", category: "product_research" }] },
  ];
  if (official) {
    const officialId = `official-${name}`;
    const officialUrl = `https://${encodeURIComponent(name).toLowerCase()}.example`;
    const officialText = `${name} identifies ${officialUrl} as its official website.`;
    sources.push({ source_id: officialId, url: officialUrl, title: `${name} official website`, query: "official website", category: "official_source", text: officialText, occurrences: [] });
    claims.push({
      field: "official_website", text: officialText, claim_type: "source_attributed", source_ids: [officialId],
      source_excerpts: [{ source_id: officialId, excerpt: officialText, source_url: officialUrl, source_title: `${name} official website` }],
    });
  }
  const sourceIds = [...new Set(claims.flatMap((claim) => claim.source_ids))];
  const urls = sources.map((source) => source.url);
  return {
    profile: {
      name, url: identityUrl, official_url: official ? sources[2].url : null,
      competitor_type: competitorType,
      classification_basis: competitorType === "unknown" ? null : "Analytical inference: The described offering serves the same retail inventory workflow.",
      domain: "research.example", description: "", source_urls: urls,
      offerings: [`Source excerpt [${offeringId}]: "${offeringText}"`], strengths: [], weaknesses: [],
      source_ids: sourceIds, claims, evidence_quality: "multiple_sources", unavailable_fields: ["pricing"],
    },
    sources,
  };
}

function reportFixture(profiles = [profileFixture("Acme", "direct", true)]) {
  return {
    idea: "Inventory management software for independent retailers",
    competitors: profiles.map((item) => item.profile),
    gap_analysis: [], market_gap_claims: [],
    summary: "Retrieved excerpts describe candidate companies and their offerings; these are not independently verified facts.",
    search_queries_used: ["retail inventory software competitors"], errors: [],
    sources: profiles.flatMap((item) => item.sources),
    evidence_status: "partial", unavailable_information: ["pricing"], unsupported_claims_count: 2,
  };
}

const { renderOrchestrationResults } = await import("../js/render_orchestration.js");

function renderReport(report, status = "succeeded") {
  const nodes = setupDocument();
  renderOrchestrationResults({
    run_id: "test-run",
    overall_status: status === "failed" ? "partial" : "succeeded",
    agent1: { status: "succeeded", output: {} },
    agent2: { status: "succeeded", output: {} },
    agent3: { status, output: report, errors: [] },
  });
  return nodes;
}

test("renders all four classifications with inference clearly labeled", () => {
  const profiles = ["direct", "indirect", "substitute", "unknown"].map((type) => profileFixture(`${type} Co`, type));
  const root = renderReport(reportFixture(profiles))["#orchestration-results"];
  const text = root.textContent;
  for (const type of ["Direct", "Indirect", "Substitute", "Unknown"]) assert.match(text, new RegExp(type));
  assert.match(text, /Analytical inference/);
  assert.match(text, /Profile evidence quality/);
});

test("official website is separate, source-attributed, and omitted when absent", () => {
  const root = renderReport(reportFixture([profileFixture("Acme", "direct", true), profileFixture("Beta", "unknown")]))["#orchestration-results"];
  assert.match(root.textContent, /Source-attributed official website/);
  assert.match(root.textContent, /ownership was not independently verified/);
  assert.match(root.textContent, /Representative evidence source/);
  const officialLinks = findAll(root, (node) => node.tagName === "a" && node.textContent === "https://acme.example");
  assert.equal(officialLinks.length, 1);
  assert.equal(findAll(root, (node) => node.tagName === "a" && node.textContent === "https://beta.example").length, 0);
});

test("renders attributed claims, inference basis, resolved source IDs and exact source text", () => {
  const root = renderReport(reportFixture())["#orchestration-results"];
  assert.match(root.textContent, /Source-attributed/);
  assert.match(root.textContent, /Analytical inference/);
  assert.match(root.textContent, /Evidence basis/);
  assert.match(root.textContent, /View exact source excerpt/);
  assert.match(root.textContent, /Acme provides inventory management software for small retailers\./);
  assert.match(root.textContent, /View retrieved source text/);
  assert.match(root.textContent, /retail inventory software/);
  assert.match(root.textContent, /Unsupported claims omitted2/);
  const jumpLinks = findAll(root, (node) => node.tagName === "a" && node.className === "source-ref-chip");
  assert.ok(jumpLinks.some((node) => node.href.includes("agent3-evidence-")));
});

test("unavailable fields and unresolvable or mismatched citations are identified safely", () => {
  const report = reportFixture();
  const profile = report.competitors[0];
  profile.claims.push({
    field: "weakness", text: "An unsupported claim", claim_type: "source_attributed",
    source_ids: ["missing-source"],
    source_excerpts: [{ source_id: "missing-source", excerpt: "An unsupported claim" }],
  });
  profile.source_ids.push("missing-source");
  const root = renderReport(report)["#orchestration-results"];
  assert.match(root.textContent, /pricing/);
  assert.match(root.textContent, /missing-source · unavailable/);
  assert.match(root.textContent, /did not resolve to an identical excerpt/);
});

test("insufficient evidence stays distinct from successful execution and failure", () => {
  const insufficient = reportFixture([]);
  insufficient.evidence_status = "insufficient";
  insufficient.unavailable_information = ["competitor_profiles", "market_gaps"];
  const successNodes = renderReport(insufficient, "succeeded");
  const root = successNodes["#orchestration-results"];
  assert.match(successNodes["#orchestration-overall-status"].textContent, /COMPLETED/);
  assert.match(root.textContent, /Evidence: Insufficient/);
  assert.match(root.textContent, /profile-level competitor conclusions as insufficient/);

  const failureNodes = renderReport(null, "failed");
  const failureRoot = failureNodes["#orchestration-results"];
  assert.match(failureRoot.textContent, /This section could not be generated for this run/);
  assert.doesNotMatch(failureRoot.textContent, /profile-level competitor conclusions as insufficient/);
});

test("safe external links retain noopener noreferrer and reject unsafe protocols", () => {
  const report = reportFixture();
  report.competitors[0].official_url = "javascript:alert(1)";
  const root = renderReport(report)["#orchestration-results"];
  const links = findAll(root, (node) => node.tagName === "a" && node.target === "_blank");
  assert.ok(links.length > 0);
  for (const link of links) assert.equal(link.rel, "noopener noreferrer");
  assert.equal(links.some((link) => link.href.startsWith("javascript:")), false);
});
