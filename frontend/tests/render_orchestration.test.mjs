import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { renderOrchestrationResults } from "../js/render_orchestration.js";

class FakeElement {
  constructor(tagName) {
    this.tagName = tagName.toLowerCase();
    this.children = [];
    this.className = "";
    this.textContent = "";
    this.hidden = false;
  }

  append(...nodes) {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes) {
    this.children = [...nodes];
  }

  get childElementCount() {
    return this.children.length;
  }
}

let elements;

beforeEach(() => {
  elements = new Map([
    ["#orchestration-results", new FakeElement("div")],
    ["#orchestration-overall-status", new FakeElement("span")],
    ["#orchestration-run-id", new FakeElement("span")],
    ["#orchestration-notice", new FakeElement("p")],
  ]);
  globalThis.document = {
    createElement: (tagName) => new FakeElement(tagName),
    querySelector: (selector) => elements.get(selector) || null,
  };
});

function descendants(node) {
  return node.children.flatMap((child) => [child, ...descendants(child)]);
}

test("duplicate competitor records merge once and render each supporting URL once", () => {
  const response = {
    run_id: "render-dedupe-test",
    overall_status: "partial",
    agent1: { status: "succeeded", output: null, errors: [] },
    agent2: { status: "succeeded", output: null, errors: [] },
    agent3: {
      status: "partial",
      errors: [],
      output: {
        search_status: "partial",
        competitors: [
          {
            name: "Acme",
            url: "https://acme.example/",
            domain: "acme.example",
            description: "Workflow management for small teams.",
            offerings: ["Planning"],
            strengths: ["Fast setup"],
            weaknesses: [],
            source_urls: [
              "https://evidence.example/report#overview",
              "https://EVIDENCE.example:443/report#overview",
            ],
          },
          {
            name: "ACME",
            url: "https://www.acme.example/products",
            domain: "www.acme.example",
            description: "Adds evidence-backed planning tools.",
            offerings: ["Planning", "Analytics"],
            strengths: ["Fast setup"],
            weaknesses: ["Limited integrations"],
            source_urls: [
              "https://evidence.example/report#overview",
              "https://evidence.example/report#details",
              "https://evidence.example/pricing",
            ],
          },
          {
            name: "Other",
            url: "https://other.example/",
            domain: "other.example",
            source_urls: ["https://evidence.example/other"],
          },
        ],
        gap_analysis: [],
        summary: "Partial search coverage.",
      },
    },
  };

  renderOrchestrationResults(response);
  renderOrchestrationResults(response);

  const rendered = descendants(elements.get("#orchestration-results"));
  const competitorCards = rendered.filter((node) => node.className === "orchestration-detail-card");
  const sourceCards = rendered.filter((node) => node.className === "orchestration-source-card");
  const competitorHeadings = rendered.filter(
    (node) => node.tagName === "h4" && ["Acme", "ACME", "Other"].includes(node.textContent),
  );

  assert.equal(competitorCards.length, 2);
  assert.equal(competitorHeadings.length, 2);
  assert.equal(sourceCards.length, 4);
  assert.ok(rendered.some((node) => node.textContent.includes("evidence-backed planning tools.")));
  assert.ok(rendered.some((node) => node.textContent.includes("Analytics")));
  assert.ok(rendered.some((node) => node.textContent.includes("Limited integrations")));
});
