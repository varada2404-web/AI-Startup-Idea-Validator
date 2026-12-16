import test from "node:test";
import assert from "node:assert/strict";

import { explainUnavailableMarketSize } from "../js/render_orchestration.js";

test("parses missing quantitative inputs directly from backend unavailable_reason", () => {
  const breakdown = {
    currency: "USD",
    tam: {
      value: null,
      method: "unavailable",
      geography: "India",
      unavailable_reason:
        "Insufficient verified quantitative inputs to calculate TAM (published USD market size baselines, sourced target customer counts, sourced annual customer spending/ARPU or pricing hint).",
      source_ids: [],
    },
    sam: {
      value: null,
      method: "unavailable",
      geography: "India",
      unavailable_reason: "SAM cannot be computed because TAM baseline inputs are missing.",
      source_ids: [],
    },
    som: {
      value: null,
      method: "unavailable",
      geography: "India",
      unavailable_reason: "SOM cannot be computed because SAM baseline inputs are missing.",
      source_ids: [],
    },
    discrepancies: [],
  };
  const report = {
    status: "partial",
    evidence: [],
    limitations: [],
    execution_metadata: { queries_executed: 8, successful_queries: 8, evidence_items_count: 5 },
  };

  const tam = explainUnavailableMarketSize("tam", breakdown.tam, breakdown, report);
  assert.equal(tam.category, "insufficient_evidence");
  assert.equal(tam.statusBadge, "Unavailable · Insufficient Evidence");
  assert.deepEqual(tam.missingInputs, [
    "Published USD market size baselines",
    "Sourced target customer counts",
    "Sourced annual customer spending/ARPU or pricing hint",
  ]);
  assert.match(tam.downstreamImpact, /SAM and SOM cannot be calculated/);
  assert.ok(tam.attemptedNotes.some((n) => /Executed 8 of 8/.test(n)));

  const sam = explainUnavailableMarketSize("sam", breakdown.sam, breakdown, report);
  assert.equal(sam.category, "dependency_unavailable");
  assert.equal(sam.statusBadge, "Unavailable · Requires TAM");
  assert.match(sam.downstreamImpact, /SOM cannot be calculated/);

  const som = explainUnavailableMarketSize("som", breakdown.som, breakdown, report);
  assert.equal(som.category, "dependency_unavailable");
  assert.equal(som.statusBadge, "Unavailable · Requires SAM");
  assert.equal(som.downstreamImpact, "");
});

test("derives excluded unverified/incompatible evidence findings and preserves SRC IDs", () => {
  const breakdown = {
    currency: "USD",
    tam: {
      value: null,
      method: "unavailable",
      geography: "India",
      unavailable_reason: "No eligible global or target-geography market-size evidence was found.",
      source_ids: [],
    },
    sam: {
      value: null,
      method: "unavailable",
      geography: "India",
      unavailable_reason: "SAM cannot be computed without an eligible TAM baseline.",
      source_ids: [],
    },
    som: {
      value: null,
      method: "unavailable",
      geography: "India",
      unavailable_reason: "SOM cannot be computed without an eligible SAM baseline.",
      source_ids: [],
    },
    discrepancies: [
      "Excluded 10 UNVERIFIED market-size fact(s) from calculated estimates; retained as evidence only.",
      "Excluded target-geography market-size facts because no single explicit period and compatible market definition could be established; sources: SRC013, SRC016.",
    ],
  };
  const report = {
    status: "partial",
    evidence: [
      {
        source_id: "SRC013",
        reliability: "unverified",
        numeric_facts: [{ metric_type: "market_size", value: 10 }],
      },
      {
        source_id: "SRC016",
        reliability: "industry_report",
        numeric_facts: [{ metric_type: "market_size", value: 12 }],
      },
    ],
    limitations: [],
    execution_metadata: { queries_executed: 10, successful_queries: 10, evidence_items_count: 30 },
  };

  const tam = explainUnavailableMarketSize("tam", breakdown.tam, breakdown, report);
  assert.ok(tam.missingInputs.some((m) => /verifiable industry reports/i.test(m)));
  assert.ok(tam.missingInputs.some((m) => /reporting year\/period/i.test(m)));
  assert.ok(tam.attemptedNotes.some((n) => /Extracted 2 market-size figures.*1 from unverified/i.test(n)));
  assert.deepEqual(tam.relatedSourceIds, ["SRC013", "SRC016"]);
});

test("distinguishes scope conflict, research failure, and missing backend reason without fabrication", () => {
  // Scope conflict
  const conflict = explainUnavailableMarketSize(
    "sam",
    {
      value: null,
      method: "unavailable",
      geography: "India",
      unavailable_reason:
        "Retrieved target-geography market estimate exceeds retrieved TAM baseline; sources appear inconsistent in scope or definition.",
      source_ids: ["SRC005"],
    },
    { currency: "USD", discrepancies: [] },
    { status: "partial", evidence: [], limitations: [] },
  );
  assert.equal(conflict.category, "scope_conflict");
  assert.equal(conflict.statusBadge, "Unavailable · Scope Conflict");
  assert.deepEqual(conflict.relatedSourceIds, ["SRC005"]);

  // Research failure
  const failed = explainUnavailableMarketSize(
    "tam",
    { value: null, method: "unavailable", unavailable_reason: null, source_ids: [] },
    { currency: "USD", discrepancies: [] },
    {
      status: "failed",
      evidence: [],
      limitations: [],
      execution_metadata: { queries_executed: 6, successful_queries: 0 },
    },
  );
  assert.equal(failed.category, "calculation_failure");
  assert.equal(failed.statusBadge, "Unavailable · Research Failed");

  // Generic missing reason — never fabricates missing inputs
  const generic = explainUnavailableMarketSize(
    "som",
    { value: null, method: "unavailable", unavailable_reason: null, source_ids: [] },
    { currency: "USD", discrepancies: [] },
    { status: "completed", evidence: [], limitations: [] },
  );
  assert.equal(generic.category, "unavailable");
  assert.equal(generic.statusBadge, "Unavailable");
  assert.deepEqual(generic.missingInputs, []);
  assert.match(generic.why, /did not return a specific explanation/i);
});
