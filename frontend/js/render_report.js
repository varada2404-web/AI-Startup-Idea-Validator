/**
 * Master orchestrator renderer for FinalEvaluationResponse (POST /api/v2/evaluations).
 * Composes all 11 backend response sections into an editorial decision brief:
 *   1. Evaluation Metadata Strip
 *   2. Executive Overview (qualitative only — no synthetic viability score)
 *   3–5. Phase 1 Research Sections (Idea, Market, Competitors via render_research.js)
 *   6–8. Phase 2 Strategic Sections (SWOT/Risk, MVP, GTM via render_strategy.js)
 *   9. Cross-Agent Consistency
 *   10. Evidence & Confidence Library
 *   11. Execution & Limitations Diagnostics
 */

import {
  appendEvidenceRefs,
  appendField,
  appendLabeledList,
  appendList,
  clearChildren,
  createBadge,
  createEpistemicBadge,
  createExternalLink,
  el,
  formatLabel,
  formatScore,
  formatTimestamp,
  safeAddListener,
  safeSetAttr,
  statusBadgeVariant,
  statusDisplayLabel,
} from "./dom.js";
import {
  renderCompetitiveAssessmentSection,
  renderIdeaResearchSection,
  renderMarketAssessmentSection,
} from "./render_research.js";
import {
  renderGtmSection,
  renderMvpSection,
  renderSwotRiskSection,
} from "./render_strategy.js";

const NAV_TABS = Object.freeze([
  ["all", "Full Evaluation"],
  ["overview", "Executive Overview"],
  ["idea", "01 Idea"],
  ["market", "02 Market"],
  ["competitors", "03 Competitors"],
  ["swot", "04 SWOT & Risk"],
  ["mvp", "05 MVP"],
  ["gtm", "06 Go-to-Market"],
  ["consistency", "Consistency"],
  ["evidence", "Evidence Library"],
  ["diagnostics", "Diagnostics"],
]);

function createEvidenceResolvers(evidenceSection) {
  const evidence = evidenceSection || {};
  const sourceIds = new Set(
    (Array.isArray(evidence.canonical_sources) ? evidence.canonical_sources : [])
      .map((source) => source?.canonical_source_id || source?.source_id)
      .filter((id) => typeof id === "string" && id),
  );
  const originalToCanonical = new Map();
  const mappings = evidence.original_source_id_mappings;
  if (mappings && typeof mappings === "object" && !Array.isArray(mappings)) {
    for (const [originalId, canonicalId] of Object.entries(mappings)) {
      if (typeof originalId === "string" && sourceIds.has(canonicalId)) {
        originalToCanonical.set(originalId, canonicalId);
      }
    }
  } else if (Array.isArray(mappings)) {
    for (const mapping of mappings) {
      if (typeof mapping?.original_source_id === "string" && sourceIds.has(mapping?.canonical_source_id)) {
        originalToCanonical.set(mapping.original_source_id, mapping.canonical_source_id);
      }
    }
  }
  const claimIds = new Set(
    (Array.isArray(evidence.canonical_claims) ? evidence.canonical_claims : [])
      .map((claim) => claim?.claim_id)
      .filter((id) => typeof id === "string" && id),
  );
  return {
    resolveSourceId: (id) => sourceIds.has(id) ? id : originalToCanonical.get(id) || null,
    resolveClaimId: (id) => claimIds.has(id) ? id : null,
  };
}

// ---------------------------------------------------------------------------
// 1. Metadata Strip
// ---------------------------------------------------------------------------
export function renderEvaluationMetadataStrip(container, metadata) {
  if (!container) return;
  clearChildren(container);
  if (!metadata) {
    container.hidden = true;
    return;
  }
  container.hidden = false;

  const entries = [
    ["Evaluation ID", metadata.evaluation_id || "—"],
    ["Run ID", metadata.run_id || "—"],
    ["Overall Status", statusDisplayLabel(metadata.overall_workflow_status)],
    ["Phase 1 (Research)", statusDisplayLabel(metadata.phase1_status)],
    ["Phase 2 (Strategy)", statusDisplayLabel(metadata.phase2_status)],
    ["Completeness", formatLabel(metadata.completeness || "—")],
    [
      "Composer",
      `${statusDisplayLabel(metadata.composer_status)}${metadata.composer_version ? ` (v${metadata.composer_version})` : ""}`,
    ],
    ["Generated", formatTimestamp(metadata.generated_at)],
  ];

  for (const [label, value] of entries) {
    const item = el("div", "tp-meta-item");
    item.append(el("span", "tp-meta-label", label));
    item.append(el("span", "tp-meta-value", value));
    container.append(item);
  }
}

// ---------------------------------------------------------------------------
// 2. Executive Overview
// ---------------------------------------------------------------------------
function renderExecutiveOverviewSection(response) {
  const exec = response.executive_summary || {};
  const meta = response.metadata || {};
  const card = el("section", "report-section-card");
  card.id = "executive-overview";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "EXECUTIVE OVERVIEW · CONSOLIDATED DECISION BRIEF"));
  titleWrap.append(el("h3", "report-section-title", "Executive Summary & Strategic Snapshot"));
  header.append(titleWrap);

  const badges = el("div", "tp-badge-row");
  badges.append(
    createBadge(
      `Workflow: ${statusDisplayLabel(meta.overall_workflow_status)}`,
      statusBadgeVariant(meta.overall_workflow_status),
    ),
  );
  if (meta.completeness) {
    badges.append(createBadge(`Completeness: ${formatLabel(meta.completeness)}`, statusBadgeVariant(meta.completeness)));
  }
  header.append(badges);
  card.append(header);

  const noScoreBanner = el("div", "tp-callout tp-callout-info");
  noScoreBanner.append(
    el(
      "strong",
      "",
      "Qualitative Decision Brief (No Predictive Viability Score): ",
    ),
  );
  noScoreBanner.append(
    el(
      "span",
      "",
      exec.epistemic_note ||
        "PitchCheck intentionally avoids speculative numeric viability scores. Cited external evidence is separated from derived estimates, analytical syntheses, and unverified assumptions.",
    ),
  );
  card.append(noScoreBanner);

  // Core narrative blocks
  const narrativeGrid = el("div", "tp-grid-two");
  narrativeGrid.style.marginTop = "14px";
  const blocks = [
    ["Startup Proposal", exec.startup_proposal],
    ["Market Opportunity", exec.market_opportunity],
    ["Main Customer Problem", exec.main_customer_problem],
    ["Competitive Context", exec.competitive_context],
    ["Strategic Direction", exec.strategic_direction],
  ];
  for (const [label, text] of blocks) {
    const bCard = el("div", "tp-subcard");
    bCard.append(el("h4", "", label));
    bCard.append(el("p", "swot-finding-detail", text || "Insufficient data returned for this summary field."));
    narrativeGrid.append(bCard);
  }
  card.append(narrativeGrid);

  // Six-Agent Completion Matrix
  const matrixSub = el("div", "tp-subsection");
  matrixSub.append(el("h4", "tp-subsection-title", "Six-Agent Output & Execution Summary"));
  const matrixGrid = el("div", "tp-grid-three");
  const summaries = [
    ["01 Idea Research", response.idea_research],
    ["02 Market Assessment", response.market_assessment],
    ["03 Competitive Landscape", response.competitive_assessment],
    ["04 SWOT & Risk", response.swot_risk_assessment],
    ["05 MVP Plan", response.mvp_recommendation],
    ["06 Go-to-Market", response.gtm_strategy],
  ];
  for (const [title, section] of summaries) {
    const mCard = el("div", "tp-subcard");
    mCard.append(el("h4", "", title));
    const bRow = el("div", "tp-badge-row");
    bRow.append(
      createBadge(
        `Exec: ${statusDisplayLabel(section?.execution_status || "waiting")}`,
        statusBadgeVariant(section?.execution_status || "waiting"),
      ),
    );
    bRow.append(
      createBadge(
        `Output: ${statusDisplayLabel(section?.availability || "unavailable")}`,
        statusBadgeVariant(section?.availability || "unavailable"),
      ),
    );
    mCard.append(bRow);
    matrixGrid.append(mCard);
  }
  matrixSub.append(matrixGrid);
  card.append(matrixSub);

  // Supported Findings vs Strategic Interpretations vs Key Uncertainties
  const epSub = el("div", "tp-subsection");
  const epGrid = el("div", "tp-grid-three");

  const supCard = el("div", "tp-subcard");
  const supHead = el("div", "tp-badge-row");
  supHead.append(el("h4", "", "Source-Supported Findings"));
  supHead.append(createEpistemicBadge("source_attributed"));
  supCard.append(supHead);
  if (Array.isArray(exec.supported_findings) && exec.supported_findings.length > 0) {
    appendList(supCard, exec.supported_findings);
  } else {
    supCard.append(el("p", "empty-note", "No cross-section supported findings compiled."));
  }

  const intCard = el("div", "tp-subcard");
  const intHead = el("div", "tp-badge-row");
  intHead.append(el("h4", "", "Strategic Interpretations"));
  intHead.append(createEpistemicBadge("analytical_synthesis"));
  intCard.append(intHead);
  if (Array.isArray(exec.strategic_interpretations) && exec.strategic_interpretations.length > 0) {
    appendList(intCard, exec.strategic_interpretations);
  } else {
    intCard.append(el("p", "empty-note", "No strategic interpretations compiled."));
  }

  const uncCard = el("div", "tp-subcard");
  const uncHead = el("div", "tp-badge-row");
  uncHead.append(el("h4", "", "Key Uncertainties"));
  uncHead.append(createEpistemicBadge("insufficient_evidence"));
  uncCard.append(uncHead);
  if (Array.isArray(exec.key_uncertainties) && exec.key_uncertainties.length > 0) {
    appendList(uncCard, exec.key_uncertainties);
  } else {
    uncCard.append(el("p", "empty-note", "No major uncertainties listed."));
  }

  epGrid.append(supCard, intCard, uncCard);
  epSub.append(epGrid);
  card.append(epSub);

  return card;
}

// ---------------------------------------------------------------------------
// 9. Cross-Agent Consistency
// ---------------------------------------------------------------------------
function renderCrossAgentConsistencySection(consistency, { onJumpToEvidence = null } = {}) {
  const cc = consistency || {};
  const card = el("section", "report-section-card");
  card.id = "cross-agent-consistency";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "SECTION 09 · DETERMINISTIC AUDIT"));
  titleWrap.append(el("h3", "report-section-title", "Cross-Agent Consistency & Alignment"));
  titleWrap.append(
    el(
      "p",
      "tp-section-lead",
      "Verifies coherence across customer segments, geographies, pricing assumptions, market sizing, and strategic recommendations.",
    ),
  );
  header.append(titleWrap);
  card.append(header);

  // Classification counts
  const counts = cc.counts_by_classification || {};
  if (Object.keys(counts).length > 0) {
    const countRow = el("div", "tp-badge-row");
    for (const [cls, count] of Object.entries(counts)) {
      countRow.append(createBadge(`${formatLabel(cls)}: ${count}`, statusBadgeVariant(cls)));
    }
    card.append(countRow);
  }

  if (Array.isArray(cc.comparisons_performed) && cc.comparisons_performed.length > 0) {
    const compSub = el("div", "tp-subsection");
    appendLabeledList(compSub, "Comparisons Performed", cc.comparisons_performed);
    card.append(compSub);
  }

  const issues = Array.isArray(cc.issues) ? cc.issues : [];
  const issueSub = el("div", "tp-subsection");
  issueSub.append(el("h4", "tp-subsection-title", `Detected Consistency Issues (${issues.length})`));
  if (issues.length === 0) {
    issueSub.append(el("p", "empty-note", "No cross-agent conflicts or unsupported mismatches detected."));
  } else {
    const grid = el("div", "tp-grid-two");
    for (const issue of issues) {
      const iCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (issue.issue_id) top.append(createBadge(issue.issue_id, "neutral"));
      if (issue.classification) {
        top.append(createBadge(formatLabel(issue.classification), statusBadgeVariant(issue.classification)));
      }
      if (issue.severity) top.append(createBadge(`Severity: ${formatLabel(issue.severity)}`, statusBadgeVariant(issue.severity)));
      if (issue.resolution_status) top.append(createBadge(formatLabel(issue.resolution_status), "model"));
      iCard.append(top);
      iCard.append(el("h4", "", formatLabel(issue.category || "Consistency Check")));
      iCard.append(el("p", "swot-finding-detail", issue.description || ""));
      if (Array.isArray(issue.agents_involved) && issue.agents_involved.length > 0) {
        appendField(iCard, "Agents Involved", issue.agents_involved.map(formatLabel).join(", "));
      }
      if (Array.isArray(issue.finding_references) && issue.finding_references.length > 0) {
        appendField(iCard, "Finding References", issue.finding_references.join(", "));
      }
      appendField(iCard, "Uncertainty Explanation", issue.uncertainty_explanation);
      appendEvidenceRefs(iCard, issue.evidence_references, { onJump: onJumpToEvidence });
      grid.append(iCard);
    }
    issueSub.append(grid);
  }
  card.append(issueSub);

  const undet = Array.isArray(cc.undetermined_comparisons) ? cc.undetermined_comparisons : [];
  if (undet.length > 0) {
    const uSub = el("div", "tp-subsection");
    uSub.append(el("h4", "tp-subsection-title", `Undetermined Comparisons (${undet.length})`));
    const grid = el("div", "tp-grid-two");
    for (const u of undet) {
      const uCard = el("div", "tp-subcard");
      uCard.append(el("h4", "", formatLabel(u.comparison_name || "Undetermined Check")));
      if (Array.isArray(u.agents_involved) && u.agents_involved.length > 0) {
        appendField(uCard, "Agents", u.agents_involved.map(formatLabel).join(", "));
      }
      appendField(uCard, "Reason", u.reason);
      appendLabeledList(uCard, "Missing Inputs", u.missing_inputs);
      grid.append(uCard);
    }
    uSub.append(grid);
    card.append(uSub);
  }

  return card;
}

// ---------------------------------------------------------------------------
// 10. Evidence & Confidence Library
// ---------------------------------------------------------------------------
function renderEvidenceConfidenceSection(evidenceSection, evidenceOptions = {}) {
  const ec = evidenceSection || {};
  const card = el("section", "report-section-card");
  card.id = "evidence-confidence";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "SECTION 10 · CANONICAL PROVENANCE & CONFIDENCE"));
  titleWrap.append(el("h3", "report-section-title", "Evidence Library & Confidence Audit"));
  titleWrap.append(
    el(
      "p",
      "tp-section-lead",
      "Deduplicated canonical source registry, extracted claims and numeric facts, rejected ungrounded findings, and per-agent native confidence assessments.",
    ),
  );
  header.append(titleWrap);
  card.append(header);

  // Qualitative & Per-Agent Confidence
  if (ec.qualitative_confidence) {
    const qc = ec.qualitative_confidence;
    const qcBox = el("div", "tp-subcard");
    const qHead = el("div", "tp-badge-row");
    qHead.append(el("h4", "", "Qualitative Evidence Confidence Summary"));
    if (qc.level) {
      qHead.append(createBadge(`Overall Level: ${formatLabel(qc.level)}`, statusBadgeVariant(qc.level === "high" ? "succeeded" : qc.level === "low" ? "failed" : "partial")));
    }
    qcBox.append(qHead);
    if (qc.rationale) qcBox.append(el("p", "swot-finding-detail", qc.rationale));
    if (qc.aggregation_note) appendField(qcBox, "Aggregation note", qc.aggregation_note);
    appendLabeledList(qcBox, "Key limitations", qc.key_limitations);
    card.append(qcBox);
  }

  if (Array.isArray(ec.per_agent_confidence) && ec.per_agent_confidence.length > 0) {
    const paSub = el("div", "tp-subsection");
    paSub.append(el("h4", "tp-subsection-title", "Per-Agent Native Confidence & Epistemic Distribution"));
    const grid = el("div", "tp-grid-three");
    for (const entry of ec.per_agent_confidence) {
      const pCard = el("div", "tp-subcard");
      pCard.append(el("h4", "", formatLabel(entry.agent || "Agent")));
      if (entry.native_metric_name) appendField(pCard, "Native metric", entry.native_metric_name);
      if (entry.native_value != null) appendField(pCard, "Native value", entry.native_value);
      if (entry.scale_description) appendField(pCard, "Scale", entry.scale_description);
      if (entry.availability) appendField(pCard, "Availability", formatLabel(entry.availability));
      grid.append(pCard);
    }
    paSub.append(grid);
    if (ec.epistemic_distribution && Object.keys(ec.epistemic_distribution).length > 0) {
      const distRow = el("div", "tp-badge-row");
      distRow.style.marginTop = "12px";
      for (const [k, v] of Object.entries(ec.epistemic_distribution)) {
        distRow.append(createBadge(`${formatLabel(k)}: ${v}`, "neutral"));
      }
      paSub.append(distRow);
    }
    card.append(paSub);
  }

  // Canonical Sources
  const sources = Array.isArray(ec.canonical_sources) ? ec.canonical_sources : [];
  const srcSub = el("div", "tp-subsection");
  srcSub.append(el("h4", "tp-subsection-title", `Canonical Sources (${sources.length})`));
  if (sources.length === 0) {
    srcSub.append(el("p", "empty-note", "No canonical external sources recorded for this evaluation."));
  } else {
    const grid = el("div", "tp-grid-two");
    for (const src of sources) {
      const srcId = src.canonical_source_id || src.source_id || "SRC";
      const sCard = el("article", "tp-subcard");
      sCard.id = `eval-source-${encodeURIComponent(srcId)}`;
      const top = el("div", "tp-badge-row");
      top.append(createBadge(srcId, "user"));
      if (src.domain) top.append(createBadge(src.domain, "neutral"));
      if (src.published_date) top.append(createBadge(src.published_date, "neutral"));
      if (src.reliability) top.append(createBadge(`Reliability: ${formatLabel(src.reliability)}`, "model"));
      sCard.append(top);
      sCard.append(el("h4", "", src.title || src.url || srcId));
      const sourceUrl = src.canonical_url || src.url;
      if (sourceUrl) {
        sCard.append(createExternalLink(sourceUrl, sourceUrl, "source-url"));
      }
      if (src.publisher) appendField(sCard, "Publisher", src.publisher);
      if (Array.isArray(src.snippets) && src.snippets.length > 0) {
        const snippets = src.snippets.map((snippet) => `${snippet.agent || "Source"}: ${snippet.text || ""}${snippet.is_truncated ? " (excerpt truncated)" : ""}`);
        appendLabeledList(sCard, "Retrieved excerpts", snippets);
      }
      if (Array.isArray(src.origins) && src.origins.length > 0) {
        const originNotes = src.origins.map((origin) => {
          const details = [
            origin.agent,
            origin.original_source_id,
            ...(Array.isArray(origin.categories) && origin.categories.length
              ? [`Categories: ${origin.categories.join(", ")}`]
              : []),
            ...(Array.isArray(origin.queries) && origin.queries.length
              ? [`Queries: ${origin.queries.join("; ")}`]
              : []),
          ].filter(Boolean);
          return details.join(" · ");
        });
        appendLabeledList(sCard, "Provenance", originNotes);
      }
      if (src.duplicate_count > 0) appendField(sCard, "Merged duplicate records", src.duplicate_count);
      if (Array.isArray(src.contributing_agents) && src.contributing_agents.length > 0) {
        appendField(sCard, "Contributing Agents", src.contributing_agents.map(formatLabel).join(", "));
      }
      grid.append(sCard);
    }
    srcSub.append(grid);
  }
  card.append(srcSub);

  // Original ID Mappings
  const mappings = ec.original_source_id_mappings;
  const mappingEntries = mappings && typeof mappings === "object" && !Array.isArray(mappings)
    ? Object.entries(mappings)
    : Array.isArray(mappings)
      ? mappings.map((mapping) => [mapping.original_source_id, mapping.canonical_source_id, mapping])
      : [];
  if (mappingEntries.length > 0) {
    const mapSub = el("div", "tp-subsection");
    mapSub.append(el("h4", "tp-subsection-title", "Original Source ID Mappings"));
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Agent", "Original ID", "Canonical ID", "URL"]) hr.append(el("th", "", h));
    thead.append(hr);
    table.append(thead);
    const tbody = el("tbody");
    for (const entry of mappingEntries) {
      const [originalId, canonicalId, legacyMapping] = entry;
      const tr = el("tr");
      const urlCell = el("td");
      const origin = (sources.find((source) => source.canonical_source_id === canonicalId)?.origins || [])
        .find((candidate) => `${candidate.agent}:${candidate.original_source_id}` === originalId);
      const mappedUrl = legacyMapping?.url || origin?.original_url;
      if (mappedUrl) urlCell.append(createExternalLink(mappedUrl, mappedUrl, "source-url"));
      else urlCell.textContent = "—";
      tr.append(
        el("td", "", formatLabel(legacyMapping?.agent || origin?.agent || String(originalId || "").split(":")[0] || "—")),
        el("td", "", legacyMapping?.original_source_id || originalId || "—"),
        el("td", "", legacyMapping?.canonical_source_id || canonicalId || "—"),
        urlCell,
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    mapSub.append(wrap);
    card.append(mapSub);
  }

  // Canonical Claims & Numeric Facts
  if (Array.isArray(ec.canonical_claims) && ec.canonical_claims.length > 0) {
    const clSub = el("div", "tp-subsection");
    clSub.append(el("h4", "tp-subsection-title", `Canonical Claims (${ec.canonical_claims.length})`));
    const grid = el("div", "tp-grid-two");
    for (const cl of ec.canonical_claims) {
      const cCard = el("div", "tp-subcard");
      if (cl.claim_id) cCard.id = `eval-claim-${encodeURIComponent(cl.claim_id)}`;
      const top = el("div", "tp-badge-row");
      if (cl.claim_id) top.append(createBadge(cl.claim_id, "neutral"));
      if (cl.epistemic_type) top.append(createEpistemicBadge(cl.epistemic_type));
      cCard.append(top);
      cCard.append(el("p", "swot-finding-text", cl.text || cl.claim || cl.statement || ""));
      appendField(cCard, "Subject", cl.subject);
      appendField(cCard, "Geography", cl.geography);
      appendField(cCard, "Reporting period", cl.reporting_period);
      if (cl.inference_basis) appendField(cCard, "Inference basis", cl.inference_basis);
      appendLabeledList(cCard, "Assumptions", cl.assumptions);
      if (Array.isArray(cl.supporting_excerpts) && cl.supporting_excerpts.length > 0) {
        appendLabeledList(cCard, "Supporting excerpts", cl.supporting_excerpts.map((ref) => `${ref.source_title || ref.canonical_source_id}: ${ref.excerpt || ""}`));
      }
      appendEvidenceRefs(cCard, cl.canonical_source_ids || cl.source_ids, evidenceOptions);
      grid.append(cCard);
    }
    clSub.append(grid);
    card.append(clSub);
  }

  if (Array.isArray(ec.numeric_facts) && ec.numeric_facts.length > 0) {
    const nfSub = el("div", "tp-subsection");
    nfSub.append(el("h4", "tp-subsection-title", `Aggregated Numeric Facts (${ec.numeric_facts.length})`));
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Metric", "Value", "Unit / Currency", "Geography", "Period", "Evidence References", "Raw Excerpt"]) {
      hr.append(el("th", "", h));
    }
    thead.append(hr);
    table.append(thead);
    const tbody = el("tbody");
    for (const nf of ec.numeric_facts) {
      const fact = nf.fact || nf;
      const tr = el("tr");
      const evidenceCell = el("td");
      const sourceRefs = [nf.canonical_source_id, nf.original_source_id].filter(
        (id, index, values) => typeof id === "string" && id && values.indexOf(id) === index,
      );
      const claimRefs = typeof nf.claim_id === "string" && nf.claim_id ? [nf.claim_id] : [];
      if (sourceRefs.length || claimRefs.length) {
        appendEvidenceRefs(evidenceCell, {
          canonical_source_ids: typeof nf.canonical_source_id === "string" && nf.canonical_source_id
            ? [nf.canonical_source_id]
            : [],
          original_source_ids: typeof nf.original_source_id === "string" && nf.original_source_id
            ? [nf.original_source_id]
            : [],
          claim_ids: claimRefs,
        }, evidenceOptions);
      } else {
        evidenceCell.textContent = "No source or claim reference provided.";
      }
      tr.append(
        el("td", "", formatLabel(fact.metric_type || fact.label || "Metric")),
        el("td", "", fact.value ?? "—"),
        el("td", "", [fact.currency, fact.unit].filter(Boolean).join(" ") || "—"),
        el("td", "", fact.geography || "—"),
        el("td", "", fact.year || fact.forecast_period || "—"),
        evidenceCell,
        el("td", "", fact.raw_excerpt || "—"),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    nfSub.append(wrap);
    card.append(nfSub);
  }

  // Provenance Safeguards: Conflicts, Invalid Refs, Rejected Strategic Findings, Coverage Limitations
  const hasSafeguards =
    (ec.unresolved_evidence_conflicts && ec.unresolved_evidence_conflicts.length > 0) ||
    (ec.unknown_or_invalid_references && ec.unknown_or_invalid_references.length > 0) ||
    (ec.rejected_strategic_findings && ec.rejected_strategic_findings.length > 0) ||
    (ec.evidence_coverage_limitations && ec.evidence_coverage_limitations.length > 0);

  if (hasSafeguards) {
    const sgSub = el("div", "tp-subsection");
    sgSub.append(el("h4", "tp-subsection-title", "Provenance Audit & Rejected Findings"));

    if (Array.isArray(ec.rejected_strategic_findings) && ec.rejected_strategic_findings.length > 0) {
      const rejBox = el("div", "tp-callout tp-callout-danger");
      rejBox.append(
        el(
          "strong",
          "",
          `Rejected Strategic Findings (${ec.rejected_strategic_findings.length}) — Excluded for Unverified References`,
        ),
      );
      const ul = el("ul", "editorial-list");
      for (const rf of ec.rejected_strategic_findings) {
        if (typeof rf === "string") ul.append(el("li", "", rf));
        else if (rf && typeof rf === "object") {
          ul.append(
            el(
              "li",
              "",
              `${rf.agent ? `[${formatLabel(rf.agent)}] ` : ""}${rf.finding_reference || rf.title || rf.statement || "Finding"} — ${rf.reason || rf.rejection_reason || "Invalid citation"}`,
            ),
          );
        }
      }
      rejBox.append(ul);
      sgSub.append(rejBox);
    }

    if (Array.isArray(ec.unresolved_evidence_conflicts) && ec.unresolved_evidence_conflicts.length > 0) {
      const confBox = el("div", "tp-callout tp-callout-warn");
      confBox.append(el("strong", "", `Unresolved Evidence Conflicts (${ec.unresolved_evidence_conflicts.length})`));
      const ul = el("ul", "editorial-list");
      for (const cf of ec.unresolved_evidence_conflicts) {
        ul.append(
          el(
            "li",
            "",
            typeof cf === "string"
              ? cf
              : `${cf.topic || cf.metric_type || "Conflict"}: ${cf.summary || cf.description || JSON.stringify(cf)}`,
          ),
        );
      }
      confBox.append(ul);
      sgSub.append(confBox);
    }

    if (Array.isArray(ec.unknown_or_invalid_references) && ec.unknown_or_invalid_references.length > 0) {
      appendLabeledList(
        sgSub,
        "Unknown or Invalid Citation References",
        ec.unknown_or_invalid_references.map((item) =>
          typeof item === "string" ? item : `${item.agent || "agent"}: ${item.reference || JSON.stringify(item)}`,
        ),
      );
    }

    appendLabeledList(sgSub, "Evidence Coverage Limitations", ec.evidence_coverage_limitations);
    card.append(sgSub);
  }

  return card;
}

// ---------------------------------------------------------------------------
// 11. Execution & Limitations Diagnostics
// ---------------------------------------------------------------------------
function renderDiagnosticsSection(diagnostics) {
  const diag = diagnostics || {};
  const card = el("section", "report-section-card");
  card.id = "execution-diagnostics";

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", "SECTION 11 · EXECUTION TELEMETRY & LIMITATIONS"));
  titleWrap.append(el("h3", "report-section-title", "Execution & Limitations Diagnostics"));
  titleWrap.append(
    el(
      "p",
      "tp-section-lead",
      "Per-agent execution status, attempts, retries, latencies, skipped or degraded nodes, and composer errors.",
    ),
  );
  header.append(titleWrap);
  card.append(header);

  // Summary status groups
  const buckets = [
    ["Timed Out / Budget Exhausted", diag.timed_out_or_budget_exhausted_nodes],
    ["Failed Agents", diag.failed_agents],
    ["Partial Agents", diag.partial_agents],
    ["Insufficient Evidence Agents", diag.insufficient_evidence_agents],
    ["Skipped Agents", diag.skipped_agents],
    ["Malformed / Missing Outputs", diag.malformed_or_missing_outputs],
  ].filter(([, list]) => Array.isArray(list) && list.length > 0);

  if (buckets.length > 0) {
    const bRow = el("div", "tp-grid-three");
    for (const [label, list] of buckets) {
      const box = el("div", "tp-subcard");
      box.append(el("h4", "", label));
      appendList(box, list.map(formatLabel));
      bRow.append(box);
    }
    card.append(bRow);
  }

  // Per-Agent Records Table
  const records = Array.isArray(diag.agent_records) ? diag.agent_records : [];
  if (records.length > 0) {
    const tSub = el("div", "tp-subsection");
    tSub.append(el("h4", "tp-subsection-title", "Agent Execution Records"));
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Agent", "Phase", "Status", "Availability", "Attempts / Retries", "Duration", "Errors / Limitations"]) {
      hr.append(el("th", "", h));
    }
    thead.append(hr);
    table.append(thead);
    const tbody = el("tbody");
    for (const rec of records) {
      const tr = el("tr");
      const notes = [
        ...(Array.isArray(rec.errors) ? rec.errors : []),
        ...(Array.isArray(rec.limitations) ? rec.limitations : []),
      ];
      tr.append(
        el("td", "", formatLabel(rec.agent || "—")),
        el("td", "", rec.phase ? `Phase ${rec.phase}` : "—"),
        el("td", "", statusDisplayLabel(rec.status)),
        el("td", "", statusDisplayLabel(rec.availability)),
        el("td", "", `${rec.attempts ?? 1} / ${rec.retries ?? 0}`),
        el("td", "", typeof rec.timing_ms === "number" ? `${Math.round(rec.timing_ms)} ms` : "—"),
        el("td", "", notes.length > 0 ? notes.join("; ") : "None"),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    tSub.append(wrap);
    card.append(tSub);
  }

  if (Array.isArray(diag.provider_and_execution_limitations) && diag.provider_and_execution_limitations.length > 0) {
    const pSub = el("div", "tp-subsection");
    appendLabeledList(pSub, "Provider & Execution Limitations", diag.provider_and_execution_limitations);
    card.append(pSub);
  }

  if (Array.isArray(diag.composer_errors) && diag.composer_errors.length > 0) {
    const cSub = el("div", "tp-subsection");
    const cBox = el("div", "tp-callout tp-callout-danger");
    cBox.append(el("strong", "", `Composer Errors (${diag.composer_errors.length})`));
    const ul = el("ul", "editorial-list");
    for (const err of diag.composer_errors) {
      ul.append(
        el(
          "li",
          "",
          typeof err === "string" ? err : `[${err.code || "error"}] ${err.section ? `${err.section}: ` : ""}${err.message || ""}`,
        ),
      );
    }
    cBox.append(ul);
    cSub.append(cBox);
    card.append(cSub);
  }

  return card;
}

// ---------------------------------------------------------------------------
// Unified Top-Level FinalEvaluationResponse Renderer
// ---------------------------------------------------------------------------
export function renderFinalEvaluationReport(
  response,
  {
    mode = null,
    preservedNotice = null,
    metaContainer = null,
    preservedBanner = null,
    modeCallout = null,
    navWrap = null,
    root = null,
  } = {},
) {
  const metaNode = metaContainer || document.querySelector("#evaluation-meta-strip");
  const preservedNode = preservedBanner || document.querySelector("#evaluation-preserved-banner");
  const modeNode = modeCallout || document.querySelector("#evaluation-mode-callout");
  const navNode = navWrap || document.querySelector("#evaluation-nav-wrap");
  const reportRoot = root || document.querySelector("#evaluation-report-root");

  if (!reportRoot) return;

  clearChildren(reportRoot);
  if (navNode) clearChildren(navNode);

  if (preservedNode) {
    if (preservedNotice) {
      preservedNode.textContent = preservedNotice;
      preservedNode.hidden = false;
    } else {
      preservedNode.textContent = "";
      preservedNode.hidden = true;
    }
  }

  if (!response) {
    if (metaNode) metaNode.hidden = true;
    if (modeNode) modeNode.hidden = true;
    return;
  }

  renderEvaluationMetadataStrip(metaNode, response.metadata);

  if (modeNode) {
    if (mode === "DEMO") {
      modeNode.className = "orchestration-mode-callout orchestration-mode-demo";
      modeNode.textContent =
        "Demo Preview — Simulated Data: Backend is operating in DEMO mode with deterministic fixture data. Figures, competitors, and sources are illustrative placeholders.";
      modeNode.hidden = false;
    } else if (mode === "LIVE") {
      modeNode.className = "orchestration-mode-callout orchestration-mode-live";
      modeNode.textContent =
        "Live Research — External web excerpts were retrieved live and synthesized across six agents. Retrieved sources are not independently audited facts.";
      modeNode.hidden = false;
    } else {
      modeNode.hidden = true;
    }
  }

  const filterButtons = [];
  const sectionCards = new Map();

  const selectSection = (targetKey) => {
    for (const [key, btn] of filterButtons) {
      const active = key === targetKey;
      btn.className = `orchestration-filter-tab${active ? " is-active" : ""}`;
      safeSetAttr(btn, "aria-selected", active ? "true" : "false");
    }
    for (const [key, cardNode] of sectionCards.entries()) {
      cardNode.hidden = targetKey !== "all" && targetKey !== key;
    }
  };

  const jumpToEvidence = () => {
    const evCard = sectionCards.get("evidence");
    if (evCard && evCard.hidden) selectSection("evidence");
  };
  const evidenceOptions = createEvidenceResolvers(response.evidence_and_confidence);

  if (navNode) {
    const navBar = el("div", "report-nav-bar");
    safeSetAttr(navBar, "role", "tablist");
    safeSetAttr(navBar, "aria-label", "Evaluation report sections");

    for (const [key, label] of NAV_TABS) {
      const btn = el("button", `orchestration-filter-tab${key === "all" ? " is-active" : ""}`, label);
      btn.type = "button";
      safeSetAttr(btn, "role", "tab");
      safeSetAttr(btn, "aria-selected", key === "all" ? "true" : "false");
      safeAddListener(btn, "click", () => selectSection(key));
      filterButtons.push([key, btn]);
      navBar.append(btn);
    }
    navNode.append(navBar);
  }

  const overviewCard = renderExecutiveOverviewSection(response);
  const ideaCard = renderIdeaResearchSection(response.idea_research, response.metadata, { onJumpToEvidence: jumpToEvidence });
  const marketCard = renderMarketAssessmentSection(response.market_assessment, { onJumpToEvidence: jumpToEvidence });
  const compCard = renderCompetitiveAssessmentSection(response.competitive_assessment, { onJumpToEvidence: jumpToEvidence });
  const swotCard = renderSwotRiskSection(response.swot_risk_assessment, { onJumpToEvidence: jumpToEvidence, evidenceOptions });
  const mvpCard = renderMvpSection(response.mvp_recommendation, { onJumpToEvidence: jumpToEvidence, evidenceOptions });
  const gtmCard = renderGtmSection(response.gtm_strategy, { onJumpToEvidence: jumpToEvidence, evidenceOptions });
  const consistencyCard = renderCrossAgentConsistencySection(response.cross_agent_consistency, { onJumpToEvidence: jumpToEvidence });
  const evidenceCard = renderEvidenceConfidenceSection(response.evidence_and_confidence, evidenceOptions);
  const diagnosticsCard = renderDiagnosticsSection(response.execution_and_limitations);

  const orderedPairs = [
    ["overview", overviewCard],
    ["idea", ideaCard],
    ["market", marketCard],
    ["competitors", compCard],
    ["swot", swotCard],
    ["mvp", mvpCard],
    ["gtm", gtmCard],
    ["consistency", consistencyCard],
    ["evidence", evidenceCard],
    ["diagnostics", diagnosticsCard],
  ];

  for (const [key, sectionCard] of orderedPairs) {
    sectionCards.set(key, sectionCard);
    reportRoot.append(sectionCard);
  }
}
