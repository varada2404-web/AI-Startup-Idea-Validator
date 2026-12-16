/**
 * Consolidated customer-facing Validation Report renderer for PitchCheck.
 * Renders Executive Overview, Market Opportunity, Competitive Landscape,
 * Idea Research, and Evidence & Confidence without exposing internal
 * orchestration or agent implementation terminology.
 */

import { CATEGORY_LABELS } from "./config.js";
import {
  clearChildren,
  createBadge,
  createExternalLink,
  createSourceRefChip,
  el,
  formatGrowthRate,
  formatLabel,
  formatMarketSizeValue,
  formatPercent,
  formatScore,
  toBaseMonetaryValue,
} from "./dom.js";
import { normalizeAgentStatus } from "./state.js";

const STAGE_DISPLAY_STATUS = Object.freeze({
  idle: "Pending",
  waiting: "Pending",
  running: "In Progress",
  succeeded: "Completed",
  completed: "Completed",
  partial: "Partial",
  failed: "Unavailable",
  skipped: "Skipped",
  cancelled: "Cancelled",
  not_started: "Ready",
});

function stageStatusLabel(status) {
  return STAGE_DISPLAY_STATUS[status] || formatLabel(status);
}

function safeSetAttr(node, name, value) {
  if (node && typeof node.setAttribute === "function") {
    node.setAttribute(name, String(value));
  }
}

function safeAddListener(node, eventName, handler) {
  if (node && typeof node.addEventListener === "function") {
    node.addEventListener(eventName, handler);
  }
}

function appendList(container, values, className = "editorial-list") {
  if (!Array.isArray(values) || values.length === 0) return;
  const list = el("ul", className);
  for (const value of values) {
    if (typeof value === "string" && value.trim()) list.append(el("li", "", value));
  }
  if (list.childElementCount) container.append(list);
}

function appendLabeledList(container, label, values, className) {
  if (!Array.isArray(values) || values.length === 0) return;
  const list = el("div", "agent3-labeled-list");
  list.append(el("p", "orchestration-field-label", label));
  appendList(list, values, className);
  if (list.childElementCount > 1) container.append(list);
}

function appendField(container, label, value) {
  if (value === null || value === undefined || value === "") return;
  if (Array.isArray(value) && value.length === 0) return;
  const row = el("div", "orchestration-field");
  row.append(el("span", "orchestration-field-label", label));
  row.append(el("span", "orchestration-field-value", Array.isArray(value) ? value.join(", ") : value));
  container.append(row);
}

function extractSourceIdsFromText(lines) {
  const found = [];
  const seen = new Set();
  for (const line of Array.isArray(lines) ? lines : []) {
    if (typeof line !== "string") continue;
    for (const match of line.matchAll(/\bSRC\d{3,}\b/g)) {
      if (!seen.has(match[0])) {
        seen.add(match[0]);
        found.push(match[0]);
      }
    }
  }
  return found;
}

/**
 * Derive a structured, transparent explanation for an unavailable TAM, SAM, or SOM
 * metric strictly from actual backend response fields (never fabricating figures
 * or inventing unverified claims).
 */
export function explainUnavailableMarketSize(metricKey, estimate, marketSize, report) {
  const key = String(metricKey || "").toLowerCase();
  const metricUpper = key.toUpperCase();
  const rawReason =
    typeof estimate?.unavailable_reason === "string" && estimate.unavailable_reason.trim()
      ? estimate.unavailable_reason.trim()
      : "";
  const lowerReason = rawReason.toLowerCase();
  const discrepancies = Array.isArray(marketSize?.discrepancies)
    ? marketSize.discrepancies.filter((line) => typeof line === "string" && line.trim())
    : [];
  const limitations = Array.isArray(report?.limitations)
    ? report.limitations.filter((line) => typeof line === "string" && line.trim())
    : [];
  const evidence = Array.isArray(report?.evidence) ? report.evidence : [];
  const execution = report?.execution_metadata || null;

  const isFailedResearch =
    report?.status === "failed" ||
    (execution &&
      typeof execution.queries_executed === "number" &&
      execution.queries_executed > 0 &&
      execution.successful_queries === 0);

  const dependsOnTam =
    key === "sam" &&
    (lowerReason.includes("without an eligible tam") ||
      lowerReason.includes("tam baseline inputs are missing") ||
      lowerReason.includes("without a valid tam"));
  const dependsOnSam =
    key === "som" &&
    (lowerReason.includes("without an eligible sam") ||
      lowerReason.includes("sam baseline inputs are missing") ||
      lowerReason.includes("without a valid sam"));
  const isScopeConflict =
    lowerReason.includes("exceeds") ||
    lowerReason.includes("inconsistent") ||
    lowerReason.includes("scope or definition");

  let category = "unavailable";
  let statusBadge = "Unavailable";
  if (isFailedResearch) {
    category = "calculation_failure";
    statusBadge = "Unavailable · Research Failed";
  } else if (dependsOnTam) {
    category = "dependency_unavailable";
    statusBadge = "Unavailable · Requires TAM";
  } else if (dependsOnSam) {
    category = "dependency_unavailable";
    statusBadge = "Unavailable · Requires SAM";
  } else if (isScopeConflict) {
    category = "scope_conflict";
    statusBadge = "Unavailable · Scope Conflict";
  } else if (rawReason) {
    category = "insufficient_evidence";
    statusBadge = "Unavailable · Insufficient Evidence";
  }

  const why =
    rawReason ||
    "The market analysis did not return a specific explanation for why this estimate could not be calculated.";

  // Derive missing inputs strictly from the backend's actual reason & discrepancies
  const missingInputs = [];
  const addMissing = (item) => {
    const cleaned = String(item || "").trim();
    if (cleaned && !missingInputs.some((existing) => existing.toLowerCase() === cleaned.toLowerCase())) {
      missingInputs.push(cleaned);
    }
  };

  const parenMatch = rawReason.match(/\(([^)]+)\)\s*\.?$/);
  if (parenMatch && lowerReason.includes("insufficient")) {
    for (const part of parenMatch[1].split(",")) {
      const cleaned = part.trim();
      if (cleaned) addMissing(cleaned.charAt(0).toUpperCase() + cleaned.slice(1));
    }
  } else if (dependsOnTam) {
    addMissing("A verified Total Addressable Market (TAM) baseline");
  } else if (dependsOnSam) {
    addMissing("A defensible Serviceable Available Market (SAM) baseline");
    addMissing("A grounded obtainable market-capture assumption");
  } else if (isScopeConflict) {
    addMissing("Market baselines with consistent geographic and category definitions where SAM does not exceed TAM");
  } else if (key === "sam" && (lowerReason.includes("separate") || lowerReason.includes("segment share"))) {
    addMissing(`A separate ${estimate?.geography || "target-geography"} market baseline or sourced serviceable segment share`);
  } else if (key === "som" && (lowerReason.includes("obtainable") || lowerReason.includes("capture"))) {
    addMissing("A sourced or explicitly declared obtainable market share (% of SAM)");
  } else if (lowerReason.includes("no eligible") || lowerReason.includes("no reliable") || lowerReason.includes("no sourced")) {
    if (discrepancies.some((d) => /unverified/i.test(d))) {
      addMissing("Market-size figures from verifiable industry reports or official statistics (unverified pages were excluded)");
    }
    if (discrepancies.some((d) => /unscoped/i.test(d))) {
      addMissing("Market-size figures with an explicit geographic scope");
    }
    if (discrepancies.some((d) => /explicit period|compatible market definition/i.test(d))) {
      addMissing("Figures sharing a clear reporting year/period and compatible market definition");
    }
    if (!missingInputs.length) {
      if (key === "tam") {
        addMissing("A dated, geographically scoped market-size baseline—or both a sourced customer count and annual customer spend (ARPU)");
      } else if (key === "sam") {
        addMissing("A serviceable geography baseline or sourced addressable segment share");
      } else if (key === "som") {
        addMissing("A grounded near-term obtainable share assumption");
      }
    }
  }

  // Summarize what the backend actually searched and retrieved
  const attemptedNotes = [];
  if (execution && typeof execution.queries_executed === "number" && execution.queries_executed > 0) {
    attemptedNotes.push(
      `Executed ${execution.successful_queries ?? 0} of ${execution.queries_executed} targeted market research queries (${execution.evidence_items_count ?? evidence.length} evidence records reviewed).`,
    );
  }
  const marketSizeFacts = evidence.flatMap((item) =>
    (Array.isArray(item?.numeric_facts) ? item.numeric_facts : [])
      .filter((fact) => fact?.metric_type === "market_size")
      .map((fact) => ({ fact, reliability: item.reliability, source_id: item.source_id })),
  );
  if (key === "tam" && marketSizeFacts.length > 0) {
    const unverifiedCount = marketSizeFacts.filter((entry) => entry.reliability === "unverified").length;
    if (unverifiedCount > 0) {
      attemptedNotes.push(
        `Extracted ${marketSizeFacts.length} market-size figure${marketSizeFacts.length === 1 ? "" : "s"} from retrieved pages, including ${unverifiedCount} from unverified sources that could not be used as a formal baseline.`,
      );
    } else {
      attemptedNotes.push(
        `Reviewed ${marketSizeFacts.length} extracted market-size figure${marketSizeFacts.length === 1 ? "" : "s"}, none of which formed a compatible single-period baseline.`,
      );
    }
  }
  const relevantDiscrepancies = discrepancies.filter((line) => {
    if (key === "tam") return /tam|market-size|unverified|unscoped|definition|global|target-geography/i.test(line);
    if (key === "sam") return /sam|share|exceeds|target-geography/i.test(line);
    return /som|obtainable|share/i.test(line);
  });
  for (const line of relevantDiscrepancies.slice(0, 2)) {
    attemptedNotes.push(line);
  }

  // What information would enable this calculation
  let whatWouldEnable = "";
  if (key === "tam") {
    whatWouldEnable =
      "Provide or confirm a dated industry/official market-size report for this geography, or pair a verified target customer count with an annual revenue per customer (ARPU) assumption.";
  } else if (key === "sam") {
    whatWouldEnable = dependsOnTam
      ? "Establish a defensible TAM baseline first, then apply a target-geography baseline or sourced serviceable segment share."
      : "Add a target-geography market report or a sourced serviceable-segment percentage of TAM.";
  } else {
    whatWouldEnable = dependsOnSam
      ? "Establish a defensible SAM baseline first, then specify a realistic obtainable capture share based on distribution capacity."
      : "Specify a realistic near-term obtainable market share (% of SAM) grounded in go-to-market capacity or early traction.";
  }

  // Downstream impact on other metrics (derived strictly from actual SAM/SOM unavailability)
  let downstreamImpact = "";
  if (key === "tam") {
    const samUnavail = marketSize?.sam?.method === "unavailable" || marketSize?.sam?.value == null;
    const somUnavail = marketSize?.som?.method === "unavailable" || marketSize?.som?.value == null;
    if (samUnavail && somUnavail) {
      downstreamImpact =
        "Because TAM could not be established, SAM and SOM cannot be calculated deterministically.";
    } else if (samUnavail) {
      downstreamImpact = "Because TAM could not be established, SAM cannot be calculated deterministically.";
    }
  } else if (key === "sam") {
    const somUnavail = marketSize?.som?.method === "unavailable" || marketSize?.som?.value == null;
    if (somUnavail) {
      downstreamImpact = "Because SAM is unavailable, SOM cannot be calculated deterministically.";
    }
  }

  // Collect related source IDs from the estimate and matching discrepancies/limitations
  const sourceIdSet = new Set(Array.isArray(estimate?.source_ids) ? estimate.source_ids : []);
  for (const id of extractSourceIdsFromText([...relevantDiscrepancies, ...limitations.filter((l) => new RegExp(`\\b${metricUpper}\\b`, "i").test(l))])) {
    sourceIdSet.add(id);
  }

  return {
    metric: metricUpper,
    category,
    statusBadge,
    why,
    missingInputs,
    attemptedNotes,
    whatWouldEnable,
    downstreamImpact,
    relatedSourceIds: [...sourceIdSet],
  };
}

function renderSources(container, sources) {
  if (!Array.isArray(sources) || sources.length === 0) return;
  const list = el("div", "orchestration-source-list");
  sources.forEach((source) => {
    if (!source || typeof source !== "object") return;
    const card = el("article", "orchestration-source-card");
    const url = source.url || source.canonical_url || "";
    const title = source.title || url || "Source";
    const sourceId = source.source_id || source.evidence_id || "";
    const heading = el("div", "orchestration-source-head");
    heading.append(createExternalLink(url, title, "source-title-link"));
    if (sourceId) heading.append(createBadge(sourceId, "neutral"));
    card.append(heading);
    const categoryRaw = source.research_category || source.category;
    const categoryLabel =
      typeof categoryRaw === "string" && categoryRaw.trim()
        ? CATEGORY_LABELS[categoryRaw] || formatLabel(categoryRaw)
        : null;
    const relevance = formatScore(source.relevance_score);
    const meta = [
      source.domain,
      categoryLabel,
      source.reliability ? formatLabel(source.reliability) : null,
      source.published_date ? `Published: ${source.published_date}` : null,
      relevance ? `Relevance: ${relevance}` : null,
    ].filter((item) => typeof item === "string" && item.trim());
    meta.push("Retrieved public source · not independently verified");
    card.append(el("p", "source-meta", meta.join(" · ")));
    const matchedQueries = source.originating_queries || source.matched_queries;
    if (Array.isArray(matchedQueries) && matchedQueries.length) {
      card.append(el("p", "source-meta", `Search queries: ${matchedQueries.join(" · ")}`));
    }
    const snippet = source.content_snippet || source.content || source.snippet || source.claim;
    if (typeof snippet === "string" && snippet.trim()) {
      const details = document.createElement("details");
      details.className = "orchestration-source-details";
      const summary = document.createElement("summary");
      summary.textContent = "View source excerpt";
      details.append(summary, el("p", "source-snippet-preview", snippet));
      card.append(details);
    }
    list.append(card);
  });
  if (list.childElementCount) container.append(list);
}

/* ==========================================================================
   SECTION A: EXECUTIVE OVERVIEW
   ========================================================================== */
function renderExecutiveOverview(response, { cancelled = false } = {}) {
  const section = el("section", "report-section-card");
  safeSetAttr(section, "data-section", "overview");

  const a1Out = response?.agent1?.output || null;
  const a2Out = response?.agent2?.output || null;
  const a3Out = response?.agent3?.output || null;
  const sub = response?.submission || null;

  const overallStatus = cancelled ? "cancelled" : response?.overall_status || "not_started";
  const head = el("div", "report-section-head");
  const titleWrap = el("div");
  titleWrap.append(
    el("h3", "", "Executive Overview"),
    el("p", "report-section-subtitle", "Consolidated findings, key assumptions, and research limitations—without a synthetic validation score."),
  );
  head.append(titleWrap, createBadge(stageStatusLabel(overallStatus), `status-${overallStatus}`));
  section.append(head);

  // KPI summary row
  const kpiGrid = el("div", "overview-kpi-grid");

  const tamEstimate = a2Out?.market_size?.tam;
  const tamFormatted = tamEstimate ? formatMarketSizeValue(tamEstimate, a2Out.market_size?.currency || "USD") : null;
  const tamCard = el("article", "overview-kpi-card");
  tamCard.append(
    el("span", "overview-kpi-label", "Total Addressable Market"),
    el("span", "overview-kpi-value", tamFormatted && tamEstimate?.method !== "unavailable" ? tamFormatted : "Unavailable"),
    el("span", "overview-kpi-sub", tamFormatted && tamEstimate?.method !== "unavailable" ? `${formatLabel(tamEstimate.method)} · ${tamEstimate.geography || "Market"}` : "See Market Opportunity for why"),
  );

  const cagrFormatted = formatGrowthRate(a2Out?.market_growth?.cagr);
  const growthCard = el("article", "overview-kpi-card");
  growthCard.append(
    el("span", "overview-kpi-label", "Projected Growth (CAGR)"),
    el("span", "overview-kpi-value", cagrFormatted || "Not Available"),
    el("span", "overview-kpi-sub", a2Out?.market_growth?.forecast_period ? `Period: ${a2Out.market_growth.forecast_period}` : "No sourced CAGR baseline"),
  );

  const compCount = Array.isArray(a3Out?.competitors) ? a3Out.competitors.length : 0;
  const compSources = Array.isArray(a3Out?.sources) ? a3Out.sources.length : 0;
  const compCard = el("article", "overview-kpi-card");
  compCard.append(
    el("span", "overview-kpi-label", "Validated Competitors"),
    el("span", "overview-kpi-value", a3Out ? `${compCount} profile${compCount === 1 ? "" : "s"}` : stageStatusLabel(normalizeAgentStatus(response?.agent3?.status))),
    el("span", "overview-kpi-sub", a3Out ? `${compSources} source${compSources === 1 ? "" : "s"} · Evidence: ${formatLabel(a3Out.evidence_status || "insufficient")}` : "Competitor research not completed"),
  );

  const a1SourcesCount = a1Out?.evidence_package?.unique_sources ?? a1Out?.search_report?.unique_sources_count ?? 0;
  const a2SourcesCount = a2Out?.evidence?.length ?? a2Out?.execution_metadata?.evidence_items_count ?? 0;
  const totalSources = a1SourcesCount + a2SourcesCount + compSources;
  const srcCard = el("article", "overview-kpi-card");
  srcCard.append(
    el("span", "overview-kpi-label", "Supporting Sources"),
    el("span", "overview-kpi-value", `${totalSources} retrieved`),
    el("span", "overview-kpi-sub", a2Out?.overall_confidence ? `Market confidence: ${formatLabel(a2Out.overall_confidence)}` : "Public web excerpts · unverified"),
  );

  kpiGrid.append(tamCard, growthCard, compCard, srcCard);
  section.append(kpiGrid);

  // Two-column overview details
  const twoCol = el("div", "overview-two-col");

  // Left card: Startup Idea & Key Findings
  const summaryCard = el("article", "overview-subcard");
  summaryCard.append(el("h4", "overview-subcard-title", "Opportunity Snapshot"));
  const fields = el("div", "orchestration-fields");
  appendField(fields, "Startup idea", sub?.idea);
  appendField(fields, "Target geography", sub?.target_geography || a1Out?.idea_brief?.target_geography);
  appendField(
    fields,
    "Target customer",
    sub?.target_customer || a1Out?.idea_brief?.target_customers,
  );
  appendField(
    fields,
    "Industry",
    a2Out?.market_overview?.industry || a1Out?.idea_brief?.industry,
  );
  appendField(
    fields,
    "Business model",
    a2Out?.market_overview?.business_model || a1Out?.idea_brief?.business_model,
  );
  if (fields.childElementCount) summaryCard.append(fields);

  const keyFindings = [];
  if (a2Out?.industry_opportunities?.length) {
    keyFindings.push(`Opportunity: ${a2Out.industry_opportunities[0].title}`);
  }
  if (a2Out?.customer_analysis?.demand_signals?.length) {
    keyFindings.push(`Demand signal: ${a2Out.customer_analysis.demand_signals[0].signal}`);
  }
  if (a3Out?.summary) {
    keyFindings.push(`Competitive landscape: ${a3Out.summary}`);
  }
  if (keyFindings.length) {
    appendLabeledList(summaryCard, "Key findings", keyFindings, "editorial-list");
  }

  // Right card: Assumptions & Main Limitations
  const limitsCard = el("article", "overview-subcard");
  limitsCard.append(el("h4", "overview-subcard-title", "Key Assumptions & Research Limitations"));
  const assumptions = Array.isArray(a1Out?.idea_brief?.assumptions) ? a1Out.idea_brief.assumptions.slice(0, 3) : [];
  const missingInfo = Array.isArray(a1Out?.idea_brief?.missing_information) ? a1Out.idea_brief.missing_information.slice(0, 3) : [];
  const marketLimits = Array.isArray(a2Out?.limitations) ? a2Out.limitations.slice(0, 3) : [];
  const compUnavailable = Array.isArray(a3Out?.unavailable_information) ? a3Out.unavailable_information.slice(0, 2) : [];

  appendLabeledList(limitsCard, "Unverified assumptions", assumptions, "editorial-list");
  appendLabeledList(limitsCard, "Missing information", missingInfo, "editorial-list editorial-list-warn");
  appendLabeledList(limitsCard, "Research limitations", [...marketLimits, ...compUnavailable], "editorial-list editorial-list-warn");
  if (limitsCard.childElementCount === 1) {
    limitsCard.append(el("p", "empty-inline", "No additional assumptions or limitations were reported."));
  }

  twoCol.append(summaryCard, limitsCard);
  section.append(twoCol);
  return section;
}

/* ==========================================================================
   SECTION D: IDEA RESEARCH
   ========================================================================== */
function renderIdeaResearchBody(container, output, submission = null) {
  const brief = output?.idea_brief;
  const metadata = output?.execution_metadata;

  if (metadata?.overall_status) {
    const statusHead = el("div", "agent1-orchestration-report-head");
    statusHead.append(el("span", "orchestration-field-label", "Idea research coverage"));
    statusHead.append(
      createBadge(
        formatLabel(metadata.overall_status),
        metadata.overall_status === "success"
          ? "user"
          : metadata.overall_status === "partial_success"
            ? "warn"
            : "missing",
      ),
    );
    container.append(statusHead);
  }

  if (submission?.idea) {
    const originalCard = el("div", "orchestration-original-idea");
    const originalHead = el("div", "orchestration-inline-head");
    originalHead.append(
      el("span", "orchestration-field-label", "Submitted startup idea"),
      createBadge("Your Input", "user"),
    );
    originalCard.append(originalHead, el("p", "orchestration-original-idea-text", submission.idea));
    container.append(originalCard);
  }

  if (!brief) {
    container.append(el("p", "empty-note", "Idea research returned no structured idea brief."));
    return;
  }

  const briefPanel = el("section", "agent1-orchestration-panel");
  const briefHead = el("div", "orchestration-inline-head");
  briefHead.append(
    el("h4", "orchestration-subtitle", "Structured idea brief"),
    createBadge("AI Interpretation", "model"),
  );
  briefPanel.append(briefHead);

  const fields = el("div", "orchestration-fields");
  appendField(fields, "Problem", brief.problem);
  appendField(fields, "Solution", brief.solution);
  appendField(fields, "Industry", brief.industry);
  appendField(fields, "Business model", brief.business_model);
  appendField(fields, "Target customers", brief.target_customers);
  appendField(fields, "Target geography", brief.target_geography);
  if (fields.childElementCount) briefPanel.append(fields);
  appendLabeledList(briefPanel, "Unverified assumptions", brief.assumptions, "editorial-list");
  appendLabeledList(
    briefPanel,
    "Missing information & open questions",
    brief.missing_information,
    "editorial-list editorial-list-warn",
  );
  container.append(briefPanel);

  const research = output.research_plan;
  if (research) {
    const planPanel = el("section", "agent1-orchestration-panel");
    planPanel.append(el("h4", "orchestration-subtitle", "Research strategy & open gaps"));
    const queries = Array.isArray(research.queries) ? research.queries : [];
    const planFields = el("div", "orchestration-fields");
    appendField(planFields, "Research queries explored", queries.length);
    appendField(planFields, "Industry focus", research.industry);
    appendField(planFields, "Geographic focus", research.target_geography);
    if (planFields.childElementCount) planPanel.append(planFields);

    if (queries.length) {
      const details = document.createElement("details");
      details.className = "agent3-collapsible";
      details.append(
        el("summary", "", `Inspect ${queries.length} research ${queries.length === 1 ? "query" : "queries"}`),
      );
      const queryList = el("div", "agent1-query-list");
      for (const item of queries) {
        if (!item || typeof item !== "object") continue;
        const row = el("article", "agent1-query-item");
        const rowHead = el("div", "orchestration-inline-head");
        const catLabel = CATEGORY_LABELS[item.category] || formatLabel(item.category || "general");
        rowHead.append(createBadge(catLabel, "accent"));
        if (item.priority) {
          rowHead.append(createBadge(`Priority: ${formatLabel(item.priority)}`, item.priority === "high" ? "warn" : "neutral"));
        }
        row.append(rowHead);
        if (item.query) row.append(el("p", "agent1-query-text", item.query));
        if (item.rationale) row.append(el("p", "source-meta", item.rationale));
        queryList.append(row);
      }
      if (queryList.childElementCount) details.append(queryList);
      planPanel.append(details);
    }

    appendLabeledList(planPanel, "Research gaps", research.research_gaps, "editorial-list");
    appendLabeledList(
      planPanel,
      "Assumptions to validate",
      research.assumptions_to_validate,
      "editorial-list editorial-list-warn",
    );
    container.append(planPanel);
  }

  const searchReport = output.search_report;
  const evidencePkg = output.evidence_package;
  if (searchReport || evidencePkg || metadata) {
    const covPanel = el("section", "agent1-orchestration-panel");
    covPanel.append(el("h4", "orchestration-subtitle", "Research dimension coverage"));
    const statsFields = el("div", "orchestration-fields");
    if (searchReport) {
      appendField(statsFields, "Completed searches", `${searchReport.successful_queries ?? 0}`);
      if (searchReport.failed_queries) appendField(statsFields, "Unanswered searches", searchReport.failed_queries);
      appendField(statsFields, "Unique sources retrieved", searchReport.unique_sources_count);
    }
    if (evidencePkg) {
      appendField(statsFields, "Organized sources", evidencePkg.unique_sources);
      const avgComp = evidencePkg.metadata_quality_summary?.average_completeness;
      if (typeof avgComp === "number") {
        appendField(statsFields, "Source metadata completeness", formatPercent(avgComp));
      }
    }
    if (statsFields.childElementCount) covPanel.append(statsFields);

    const categories = Array.isArray(evidencePkg?.categories) ? evidencePkg.categories : [];
    if (categories.length) {
      const covGrid = el("div", "agent1-coverage-grid");
      for (const group of categories) {
        if (!group || typeof group !== "object") continue;
        const tile = el("article", "agent1-coverage-card");
        const covStatus = group.coverage_status || "none";
        const head = el("div", "orchestration-inline-head");
        head.append(
          el("span", "orchestration-field-label", CATEGORY_LABELS[group.category] || formatLabel(group.category)),
          createBadge(
            formatLabel(covStatus),
            covStatus === "broad" ? "user" : covStatus === "moderate" ? "accent" : covStatus === "limited" ? "warn" : "missing",
          ),
        );
        tile.append(head);
        const itemCount = group.total_evidence ?? group.evidence_items?.length ?? 0;
        const domainCount = Array.isArray(group.unique_domains) ? group.unique_domains.length : 0;
        tile.append(el("p", "source-meta", `${itemCount} source${itemCount === 1 ? "" : "s"} · ${domainCount} domain${domainCount === 1 ? "" : "s"}`));
        covGrid.append(tile);
      }
      if (covGrid.childElementCount) covPanel.append(covGrid);
    }

    const uncovered = evidencePkg?.uncovered_categories || metadata?.uncovered_categories || [];
    if (Array.isArray(uncovered) && uncovered.length) {
      appendLabeledList(
        covPanel,
        "Uncovered research dimensions",
        uncovered.map((cat) => CATEGORY_LABELS[cat] || formatLabel(cat)),
        "editorial-list editorial-list-warn",
      );
    }
    appendLabeledList(covPanel, "Search notes", searchReport?.errors, "editorial-list editorial-list-warn");
    appendLabeledList(covPanel, "Source organization notes", evidencePkg?.packaging_errors, "editorial-list editorial-list-warn");
    appendLabeledList(covPanel, "Research notes", metadata?.errors, "editorial-list editorial-list-warn");
    if (metadata?.idea_analysis_fallback_used || metadata?.query_planning_fallback_used) {
      covPanel.append(
        el("p", "orchestration-fallback-note", "A backup analysis model was used to complete part of the idea research."),
      );
    }
    container.append(covPanel);
  }
}

/* ==========================================================================
   SECTION B: MARKET OPPORTUNITY
   ========================================================================== */
function buildMarketSourceIndex(evidence) {
  const sourceMap = new Map();
  const duplicateIds = new Set();
  for (const item of evidence) {
    if (!item || typeof item.source_id !== "string" || !item.source_id) continue;
    if (sourceMap.has(item.source_id)) duplicateIds.add(item.source_id);
    else sourceMap.set(item.source_id, item);
  }
  for (const id of duplicateIds) sourceMap.delete(id);
  return { sourceMap, duplicateIds };
}

function renderMarketOpportunityBody(container, output, onJumpToEvidence = null) {
  const report = output && typeof output === "object" ? output : {};
  const evidence = Array.isArray(report.evidence) ? report.evidence : [];
  const { sourceMap, duplicateIds } = buildMarketSourceIndex(evidence);

  const reportStatus = report.status || "unavailable";
  const reportHead = el("div", "agent2-orchestration-report-head");
  reportHead.append(el("span", "orchestration-field-label", "Market analysis status"));
  reportHead.append(createBadge(
    formatLabel(reportStatus),
    reportStatus === "completed" ? "user" : reportStatus === "partial" ? "warn" : "missing",
  ));
  container.append(reportHead);
  if (reportStatus === "partial" || reportStatus === "failed") {
    container.append(
      el(
        "p",
        "orchestration-fallback-note",
        `Market analysis completed with ${formatLabel(reportStatus).toLowerCase()} coverage. Review available findings alongside the limitations below.`,
      ),
    );
  }

  const overview = report.market_overview;
  if (overview) {
    const panel = el("section", "agent2-market-panel");
    panel.append(el("h4", "orchestration-subtitle", "Market overview"));
    const fields = el("div", "orchestration-fields");
    appendField(fields, "Industry", overview.industry);
    appendField(fields, "Sub-industry", overview.sub_industry);
    appendField(fields, "Business model", overview.business_model);
    appendField(fields, "Target geography", overview.target_geography);
    appendField(fields, "Customer segments", overview.target_customer_segments);
    appendField(fields, "Overall evidence confidence", report.overall_confidence ? formatLabel(report.overall_confidence) : null);
    if (fields.childElementCount) panel.append(fields);
    if (report.overall_confidence) {
      panel.append(
        el(
          "p",
          "agent2-market-caveat",
          "Confidence reflects evidence breadth and numerical consistency; it is not a guarantee of factual accuracy or commercial success.",
        ),
      );
    }
    container.append(panel);
  }

  renderOrchestrationMarketSize(container, report.market_size, report, sourceMap, duplicateIds, onJumpToEvidence);
  renderOrchestrationMarketGrowth(container, report.market_growth, sourceMap, duplicateIds, onJumpToEvidence);
  renderOrchestrationCustomers(container, report.customer_analysis, sourceMap, duplicateIds, onJumpToEvidence);
  renderOrchestrationOpportunities(
    container,
    report.industry_opportunities,
    report.geographic_opportunities,
    sourceMap,
    duplicateIds,
    onJumpToEvidence,
  );

  const execution = report.execution_metadata;
  if (execution && (execution.llm_degraded || execution.search_degraded)) {
    container.append(
      el(
        "p",
        "orchestration-fallback-note",
        `Limited research coverage: ${[
          execution.llm_degraded ? "automated synthesis" : null,
          execution.search_degraded ? "web search" : null,
        ].filter(Boolean).join(" and ")} returned partial data.`,
      ),
    );
  }

  appendLabeledList(container, "Market analysis limitations", report.limitations, "editorial-list editorial-list-warn");
}

function renderOrchestrationMarketSize(container, marketSize, report, sourceMap, duplicateIds, onJumpToEvidence) {
  if (!marketSize) return;
  const section = el("section", "agent2-market-panel");
  const heading = el("div", "agent2-market-section-head");
  heading.append(el("h4", "orchestration-subtitle", "TAM · SAM · SOM market sizing"));
  if (marketSize.currency) heading.append(createBadge(`Currency: ${marketSize.currency}`, "neutral"));
  section.append(heading);

  const sizeEntries = [
    ["tam", "Total Addressable Market"],
    ["sam", "Serviceable Available Market"],
    ["som", "Serviceable Obtainable Market"],
  ].filter(([key]) => marketSize[key] && typeof marketSize[key] === "object");

  if (sizeEntries.length) {
    const tableWrap = el("div", "market-size-table-wrap");
    const table = el("table", "market-size-table");
    const thead = el("thead");
    const headRow = el("tr");
    for (const col of ["Metric", "Estimate", "Methodology", "Geography", "Year", "Sources"]) {
      headRow.append(el("th", "", col));
    }
    thead.append(headRow);
    table.append(thead);
    const tbody = el("tbody");
    for (const [key] of sizeEntries) {
      const estimate = marketSize[key];
      const formatted = formatMarketSizeValue(estimate, marketSize.currency || "USD");
      const unavailable =
        estimate.method === "unavailable" ||
        estimate.value === null ||
        estimate.value === undefined ||
        formatted === null;
      const row = el("tr");
      row.append(
        el("td", "market-size-table-metric", key.toUpperCase()),
        el("td", unavailable ? "market-size-table-unavailable" : "market-size-table-value", unavailable ? "Unavailable" : formatted),
        el("td", "", formatLabel(estimate.method || "unavailable")),
        el("td", "", estimate.geography || "Not specified"),
        el("td", "", estimate.year ?? "Not specified"),
        el("td", "", Array.isArray(estimate.source_ids) && estimate.source_ids.length ? estimate.source_ids.join(", ") : "None"),
      );
      tbody.append(row);
    }
    table.append(tbody);
    tableWrap.append(table);
    section.append(tableWrap);
  }

  const grid = el("div", "agent2-orchestration-size-grid");
  for (const [key, title] of sizeEntries) {
    const estimate = marketSize[key];
    const value = formatMarketSizeValue(estimate, marketSize.currency || "USD");
    const unavailable =
      estimate.method === "unavailable" ||
      estimate.value === null ||
      estimate.value === undefined ||
      value === null;
    const card = el("article", `market-size-card agent2-size-card${unavailable ? " market-size-card-unavailable" : ""}`);
    const head = el("div", "market-size-head");
    head.append(el("span", "market-size-kicker", `${key.toUpperCase()} · ${title}`));

    if (unavailable) {
      const explanation = explainUnavailableMarketSize(key, estimate, marketSize, report);
      head.append(createBadge(explanation.statusBadge, "warn"));
      card.append(head);
      card.append(el("p", "market-size-number-unavailable", `${key.toUpperCase()} — Unavailable`));

      const meta = el("div", "market-size-submeta");
      meta.append(el("span", "", `Geography: ${estimate.geography || "Not specified"}`));
      if (estimate.currency || marketSize.currency) {
        meta.append(el("span", "", `Currency: ${estimate.currency || marketSize.currency}`));
      }
      card.append(meta);

      const explainer = el("div", "sizing-explainer");

      const whyBlock = el("div", "sizing-explainer-block");
      whyBlock.append(
        el("span", "sizing-explainer-heading", "Why it is unavailable"),
        el("p", "sizing-explainer-text", explanation.why),
      );
      explainer.append(whyBlock);

      if (explanation.missingInputs.length) {
        const missingBlock = el("div", "sizing-explainer-block");
        missingBlock.append(el("span", "sizing-explainer-heading", "What is missing"));
        const ul = el("ul", "sizing-explainer-list");
        for (const item of explanation.missingInputs) ul.append(el("li", "", item));
        missingBlock.append(ul);
        explainer.append(missingBlock);
      }

      if (explanation.attemptedNotes.length) {
        const foundBlock = el("div", "sizing-explainer-block");
        foundBlock.append(el("span", "sizing-explainer-heading", "What research found"));
        const ul = el("ul", "sizing-explainer-list");
        for (const item of explanation.attemptedNotes) ul.append(el("li", "", item));
        foundBlock.append(ul);
        explainer.append(foundBlock);
      }

      if (explanation.whatWouldEnable) {
        const enableBlock = el("div", "sizing-explainer-block");
        enableBlock.append(
          el("span", "sizing-explainer-heading", "What would enable calculation"),
          el("p", "sizing-explainer-text", explanation.whatWouldEnable),
        );
        explainer.append(enableBlock);
      }

      if (explanation.downstreamImpact) {
        explainer.append(el("p", "sizing-explainer-impact", explanation.downstreamImpact));
      }

      card.append(explainer);
      if (Array.isArray(estimate.assumptions) && estimate.assumptions.length) {
        appendLabeledList(card, "Assumptions", estimate.assumptions, "market-size-assumptions");
      }
      renderMarketSourceRefs(card, explanation.relatedSourceIds, sourceMap, duplicateIds, onJumpToEvidence);
    } else {
      head.append(createBadge(formatLabel(estimate.method || "unavailable"), "accent"));
      card.append(head);
      card.append(el("p", "market-size-number", value));

      const meta = el("div", "market-size-submeta");
      meta.append(el("span", "", `Geography: ${estimate.geography || "Not specified"}`));
      meta.append(el("span", "", `Year: ${estimate.year ?? "Not specified"}`));
      if (estimate.currency || marketSize.currency) {
        meta.append(el("span", "", `Currency: ${estimate.currency || marketSize.currency}`));
      }
      if (estimate.unit) meta.append(el("span", "", `Unit: ${estimate.unit}`));
      card.append(meta);

      if (estimate.calculation || (Array.isArray(estimate.assumptions) && estimate.assumptions.length)) {
        const details = document.createElement("details");
        details.className = "agent2-estimate-details";
        details.append(el("summary", "", "Calculation and assumptions"));
        if (estimate.calculation) details.append(el("p", "market-size-formula", estimate.calculation));
        appendLabeledList(details, "Assumptions", estimate.assumptions, "market-size-assumptions");
        card.append(details);
      }
      renderMarketSourceRefs(card, estimate.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
    }
    grid.append(card);
  }
  if (grid.childElementCount) section.append(grid);
  renderOrchestrationMarketSizeChart(section, marketSize);
  appendLabeledList(section, "Sizing discrepancies", marketSize.discrepancies, "editorial-list editorial-list-warn");
  if (section.childElementCount > 1) container.append(section);
}

function renderOrchestrationMarketSizeChart(container, marketSize) {
  const baseCurrency = (marketSize.currency || "USD").toUpperCase();
  const candidates = ["tam", "sam", "som"].map((key) => {
    const estimate = marketSize[key];
    const currency = (estimate?.currency || baseCurrency).toUpperCase();
    return {
      label: key.toUpperCase(),
      value: currency === baseCurrency ? toBaseMonetaryValue(estimate) : null,
      formatted: formatMarketSizeValue(estimate, baseCurrency),
    };
  }).filter((item) => item.value !== null && item.value > 0 && item.formatted);
  if (candidates.length < 2) return;

  const maxValue = Math.max(...candidates.map((item) => item.value));
  const figure = el("figure", "metric-visual-card agent2-size-comparison");
  safeSetAttr(figure, "aria-label", `Relative scale comparison of available estimates in ${baseCurrency}`);
  figure.append(el("figcaption", "metric-visual-title", `Relative scale · available estimates only (${baseCurrency})`));
  const rows = el("div", "bar-compare-list");
  for (const item of candidates) {
    const row = el("div", "bar-compare-row");
    const track = el("div", "bar-compare-track");
    const fill = el("div", "bar-compare-fill");
    if (fill.style) {
      fill.style.width = `${Math.max(2, Math.min(100, (item.value / maxValue) * 100)).toFixed(1)}%`;
    }
    track.append(fill);
    row.append(el("span", "bar-compare-label", item.label), track, el("span", "bar-compare-value", item.formatted));
    rows.append(row);
  }
  figure.append(rows);
  container.append(figure);
}

function renderOrchestrationMarketGrowth(container, growth, sourceMap, duplicateIds, onJumpToEvidence) {
  if (!growth) return;
  const section = el("section", "agent2-market-panel");
  section.append(el("h4", "orchestration-subtitle", "Market growth & trends"));
  const grid = el("div", "agent2-growth-grid");
  for (const [label, rate, fallback] of [
    ["Projected CAGR", growth.cagr, "No sourced CAGR was available."],
    ["Historical annual growth", growth.historical_growth_rate, "No sourced historical growth figure was available."],
  ]) {
    const card = el("article", "growth-stat-card");
    const formatted = formatGrowthRate(rate);
    card.append(el("span", "growth-stat-label", label));
    card.append(el("span", "growth-stat-value", formatted ?? "Not available"));
    card.append(el("span", "growth-stat-note", formatted ? "Reported from retrieved market evidence; not independently audited." : fallback));
    if (formatted) renderMarketSourceRefs(card, growth.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
    grid.append(card);
  }
  const period = el("article", "growth-stat-card");
  period.append(el("span", "growth-stat-label", "Forecast / reporting period"));
  period.append(el("span", "growth-stat-value", growth.forecast_period || "Not specified"));
  if (growth.source_ids?.length) renderMarketSourceRefs(period, growth.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
  grid.append(period);
  section.append(grid);

  const trends = Array.isArray(growth.trends) ? growth.trends : [];
  if (trends.length) {
    section.append(el("h5", "agent2-market-subheading", "Market trends"));
    const trendGrid = el("div", "agent2-intelligence-grid");
    for (const trend of trends) {
      const card = el("article", "insight-card");
      card.append(el("h5", "insight-card-title", trend.trend || "Market trend"));
      card.append(el("p", "insight-card-body", trend.description || ""));
      renderMarketSourceRefs(card, trend.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
      trendGrid.append(card);
    }
    section.append(trendGrid);
  } else {
    section.append(el("p", "empty-note", "No evidence-backed market trends were returned."));
  }
  appendLabeledList(section, "Growth discrepancies", growth.discrepancies, "editorial-list editorial-list-warn");
  container.append(section);
}

function renderOrchestrationCustomers(container, analysis, sourceMap, duplicateIds, onJumpToEvidence) {
  if (!analysis) return;
  const section = el("section", "agent2-market-panel");
  section.append(el("h4", "orchestration-subtitle", "Customer segments, demand & pain points"));
  const groups = [
    ["Customer segments", analysis.primary_segments, (item) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", item.name || "Customer segment"));
      if (item.description) card.append(el("p", "customer-item-body", item.description));
      const meta = [item.geography, item.estimated_size_note].filter(Boolean).join(" · ");
      if (meta) card.append(el("p", "customer-item-meta", meta));
      renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
      return card;
    }],
    ["Demand signals", analysis.demand_signals, (item) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", item.signal || "Demand signal"));
      if (item.signal_type) card.append(createBadge(formatLabel(item.signal_type), "accent"));
      if (item.evidence_summary) card.append(el("p", "customer-item-body", item.evidence_summary));
      renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
      return card;
    }],
    ["Customer pain points", analysis.pain_points, (item) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", item.pain_point || "Pain point"));
      if (item.affected_segment) card.append(el("p", "customer-item-meta", `Affected segment: ${item.affected_segment}`));
      if (item.evidence_summary) card.append(el("p", "customer-item-body", item.evidence_summary));
      renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
      return card;
    }],
  ];
  const grid = el("div", "agent2-customer-grid");
  for (const [title, items, renderItem] of groups) {
    const column = el("section", "agent2-customer-column");
    column.append(el("h5", "agent2-market-subheading", title));
    if (Array.isArray(items) && items.length) {
      for (const item of items) if (item && typeof item === "object") column.append(renderItem(item));
    } else {
      column.append(el("p", "empty-inline", `No ${title.toLowerCase()} were identified in the returned analysis.`));
    }
    grid.append(column);
  }
  section.append(grid);
  container.append(section);
}

function renderOrchestrationOpportunities(container, industry, geographic, sourceMap, duplicateIds, onJumpToEvidence) {
  const hasIndustry = Array.isArray(industry) && industry.length > 0;
  const hasGeographic = Array.isArray(geographic) && geographic.length > 0;
  if (!Array.isArray(industry) && !Array.isArray(geographic)) return;
  const section = el("section", "agent2-market-panel");
  section.append(el("h4", "orchestration-subtitle", "Industry & geographic opportunities"));
  const grid = el("div", "agent2-intelligence-grid");
  if (!hasIndustry) grid.append(el("p", "empty-note", "No evidence-backed industry opportunities were returned."));
  for (const item of Array.isArray(industry) ? industry : []) {
    if (!item || typeof item !== "object") continue;
    const card = el("article", "insight-card");
    card.append(el("h5", "insight-card-title", item.title || "Industry opportunity"));
    if (item.category) card.append(createBadge(formatLabel(item.category), "accent"));
    if (item.description) card.append(el("p", "insight-card-body", item.description));
    renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
    grid.append(card);
  }
  for (const item of Array.isArray(geographic) ? geographic : []) {
    if (!item || typeof item !== "object") continue;
    const card = el("article", "insight-card");
    card.append(el("h5", "insight-card-title", item.geography || "Geographic opportunity"));
    if (item.maturity_signal) card.append(createBadge(item.maturity_signal, "user"));
    if (item.rationale) card.append(el("p", "insight-card-body", item.rationale));
    renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds, onJumpToEvidence);
    grid.append(card);
  }
  if (!hasGeographic) grid.append(el("p", "empty-note", "No evidence-backed geographic opportunities were returned."));
  section.append(grid);
  container.append(section);
}

function renderMarketSourceRefs(container, sourceIds, sourceMap, duplicateIds, onJumpToEvidence = null) {
  if (!Array.isArray(sourceIds) || sourceIds.length === 0) return;
  const refs = el("div", "source-id-row agent2-source-refs");
  refs.append(el("span", "customer-item-meta", "Evidence:"));
  for (const sourceId of sourceIds) {
    if (sourceMap.has(sourceId)) {
      const chip = createSourceRefChip(sourceId, "orchestration-agent2-source-");
      if (typeof onJumpToEvidence === "function") {
        safeAddListener(chip, "click", onJumpToEvidence);
      }
      refs.append(chip);
    } else {
      refs.append(createBadge(duplicateIds.has(sourceId) ? `${sourceId} · duplicate` : `${sourceId} · unresolved`, "missing"));
    }
  }
  container.append(refs);
}

function renderOrchestrationMarketEvidence(item, duplicateIds) {
  const card = el("article", "orchestration-source-card agent2-market-evidence-card");
  if (item.source_id && !duplicateIds.has(item.source_id)) {
    card.id = `orchestration-agent2-source-${encodeURIComponent(item.source_id)}`;
  }
  const head = el("div", "orchestration-source-head");
  head.append(createExternalLink(item.url, item.title || item.url || "Market evidence source", "source-title-link"));
  if (item.source_id) head.append(createBadge(item.source_id, duplicateIds.has(item.source_id) ? "missing" : "neutral"));
  card.append(head);
  if (item.claim) card.append(el("p", "agent2-evidence-claim", `Retrieved claim · ${item.claim}`));
  const evidenceMeta = [item.evidence_type, item.reliability].filter(Boolean).map(formatLabel);
  if (evidenceMeta.length) card.append(el("p", "source-meta", evidenceMeta.join(" · ")));
  if (item.reliability_note) card.append(el("p", "reliability-note-text", item.reliability_note));

  const facts = Array.isArray(item.numeric_facts) ? item.numeric_facts : [];
  if (facts.length) {
    const factDetails = document.createElement("details");
    factDetails.className = "agent2-evidence-details";
    factDetails.append(el("summary", "", `Inspect ${facts.length} extracted numeric fact${facts.length === 1 ? "" : "s"}`));
    for (const fact of facts) {
      const factCard = el("div", "agent2-numeric-fact");
      factCard.append(el("p", "", `${formatLabel(fact.metric_type || "metric")}: ${fact.value}${fact.unit === "percent" ? "%" : fact.unit ? ` ${fact.unit}` : ""}`));
      const meta = [fact.currency, fact.geography, fact.year, fact.forecast_period].filter((value) => value !== null && value !== undefined && value !== "");
      if (meta.length) factCard.append(el("p", "source-meta", meta.join(" · ")));
      if (fact.raw_excerpt) factCard.append(el("blockquote", "", fact.raw_excerpt));
      factDetails.append(factCard);
    }
    card.append(factDetails);
  }

  const detail = document.createElement("details");
  detail.className = "agent2-evidence-details";
  detail.append(el("summary", "", "Source metadata"));
  const fields = el("div", "orchestration-fields");
  appendField(fields, "Publisher", item.publisher || "Not identified");
  appendField(fields, "Published date", item.published_date);
  appendField(fields, "Geography", item.geography);
  appendField(fields, "Currency", item.currency);
  appendField(fields, "Unit", item.unit);
  appendField(fields, "Reporting period", item.reporting_period);
  appendField(fields, "Search queries", item.matched_queries);
  appendField(fields, "Research categories", (item.matched_categories || []).map(formatLabel));
  if (typeof item.relevance_score === "number") appendField(fields, "Relevance score", item.relevance_score);
  detail.append(fields);
  card.append(detail);
  return card;
}

/* ==========================================================================
   SECTION C: COMPETITIVE LANDSCAPE
   ========================================================================== */
function normalizeCompetitorDomain(competitor) {
  const candidate = competitor?.domain || competitor?.url;
  if (typeof candidate !== "string" || !candidate.trim()) return "";
  try {
    const hasScheme = /^[a-z][a-z\d+.-]*:\/\//i.test(candidate);
    const url = new URL(hasScheme ? candidate : `https://${candidate}`);
    return url.hostname.toLowerCase().replace(/^www\./, "");
  } catch {
    return "";
  }
}

function normalizeSourceIdentity(value) {
  if (typeof value !== "string" || !value.trim()) return "";
  try {
    const url = new URL(value.trim());
    return url.href;
  } catch {
    return value.trim();
  }
}

function uniqueValues(values) {
  const result = [];
  const seen = new Set();
  for (const value of values) {
    if (typeof value !== "string" || !value.trim()) continue;
    const normalized = value.trim().toLowerCase();
    if (seen.has(normalized)) continue;
    seen.add(normalized);
    result.push(value.trim());
  }
  return result;
}

function uniqueSourceUrls(values) {
  const seen = new Set();
  return values.filter((value) => {
    const key = normalizeSourceIdentity(value);
    if (!key || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function isStructuredCompetitorProfile(record) {
  if (!record || typeof record !== "object") return false;
  return (
    (Array.isArray(record.claims) && record.claims.length > 0) ||
    (Array.isArray(record.source_ids) && record.source_ids.length > 0) ||
    typeof record.competitor_type === "string" ||
    typeof record.official_url === "string" ||
    typeof record.evidence_quality === "string"
  );
}

function mergeCompetitorRecords(records) {
  const merged = new Map();
  records.forEach((record, index) => {
    if (!record || typeof record !== "object") return;
    const structured = isStructuredCompetitorProfile(record);
    const domain = normalizeCompetitorDomain(record);
    const name = typeof record.name === "string" ? record.name.trim() : "";
    const normalizedName = name.toLowerCase().replace(/\s+/g, " ");
    const identity = structured
      ? normalizedName
        ? `structured:${normalizedName}`
        : `structured-anon:${index}`
      : domain
        ? `domain:${domain}`
        : normalizedName
          ? `name:${normalizedName}`
          : `anonymous:${index}`;

    const existing = merged.get(identity);
    if (!existing) {
      merged.set(identity, {
        ...record,
        source_urls: uniqueSourceUrls(
          Array.isArray(record.source_urls) ? record.source_urls : [],
        ),
        offerings: Array.isArray(record.offerings)
          ? uniqueValues(record.offerings)
          : record.offerings,
        strengths: Array.isArray(record.strengths)
          ? uniqueValues(record.strengths)
          : record.strengths,
        weaknesses: Array.isArray(record.weaknesses)
          ? uniqueValues(record.weaknesses)
          : record.weaknesses,
      });
      return;
    }

    for (const field of ["name", "description"]) {
      const values = uniqueValues([existing[field], record[field]]);
      if (values.length) existing[field] = values.join(" · ");
    }
    for (const field of ["offerings", "strengths", "weaknesses", "source_urls"]) {
      const previous = Array.isArray(existing[field]) ? existing[field] : [existing[field]];
      const incoming = Array.isArray(record[field]) ? record[field] : [record[field]];
      const values = [...previous, ...incoming].filter(
        (value) => typeof value === "string" && value.trim(),
      );
      if (field === "source_urls") {
        existing[field] = uniqueSourceUrls(values);
      } else {
        existing[field] = uniqueValues(values);
      }
    }
    if (!existing.url && record.url) existing.url = record.url;
    if (!existing.domain && record.domain) existing.domain = record.domain;
    if (!existing.official_url && record.official_url) existing.official_url = record.official_url;
  });
  return [...merged.values()];
}

function buildCompetitorSourceIndex(sources) {
  const sourceMap = new Map();
  const duplicateSourceIds = new Set();
  for (const source of sources) {
    if (!source || typeof source.source_id !== "string" || !source.source_id) continue;
    if (sourceMap.has(source.source_id)) duplicateSourceIds.add(source.source_id);
    else sourceMap.set(source.source_id, source);
  }
  for (const sourceId of duplicateSourceIds) sourceMap.delete(sourceId);
  const sourceDomIds = new Map();
  sources.forEach((source, index) => {
    if (source && typeof source.source_id === "string" && !duplicateSourceIds.has(source.source_id)) {
      sourceDomIds.set(source.source_id, `agent3-evidence-${index}`);
    }
  });
  return { sourceMap, duplicateSourceIds, sourceDomIds };
}

function renderCompetitiveLandscapeBody(container, output, onJumpToEvidence = null) {
  const report = output && typeof output === "object" ? output : {};
  const searchStatus = typeof report.search_status === "string" && report.search_status
    ? report.search_status
    : "unknown";
  const competitors = mergeCompetitorRecords(
    Array.isArray(report.competitors) ? report.competitors : [],
  );
  const sources = Array.isArray(report.sources) ? report.sources : [];
  const { sourceMap, duplicateSourceIds, sourceDomIds } = buildCompetitorSourceIndex(sources);

  const reportHeading = el("div", "agent3-evidence-heading");
  reportHeading.append(el("span", "orchestration-field-label", "Competitor evidence"));
  const badgeCluster = el("div", "inline-chip-cluster");
  badgeCluster.append(createBadge(
    `Evidence: ${formatLabel(report.evidence_status || "insufficient")}`,
    report.evidence_status === "source_attributed" ? "user" :
      report.evidence_status === "insufficient" || report.evidence_status === "degraded" ? "missing" : "warn",
  ));
  if (searchStatus !== "unknown") {
    badgeCluster.append(createBadge(
      `Search: ${formatLabel(searchStatus)}`,
      searchStatus === "succeeded" ? "user" : searchStatus === "partial" ? "warn" : "missing",
    ));
  }
  reportHeading.append(badgeCluster);
  container.append(reportHeading);

  if (searchStatus === "failed") {
    container.append(
      el(
        "p",
        "orchestration-error-list",
        "Competitor search could not complete. No conclusion about the competitive landscape can be drawn.",
      ),
    );
  } else if (searchStatus === "partial") {
    container.append(
      el(
        "p",
        "orchestration-fallback-note",
        "Competitor search coverage was partial. Available profiles are limited to retrieved results and may omit relevant alternatives.",
      ),
    );
  }

  if (report.summary) container.append(el("p", "agent3-report-summary", report.summary));

  if (!competitors.length) {
    let emptyMessage;
    let emptyClass = "agent3-insufficient-note";
    if (searchStatus === "failed") {
      emptyMessage =
        "No competitor result is available because the search stage failed. Treat profile-level competitor conclusions as insufficient, regardless of overall report status.";
    } else if (sources.length > 0) {
      const omitted =
        typeof report.unsupported_claims_count === "number" && report.unsupported_claims_count > 0
          ? ` (${report.unsupported_claims_count} unsupported claim${report.unsupported_claims_count === 1 ? "" : "s"} omitted)`
          : "";
      emptyMessage =
        `Search retrieved ${sources.length} public source${sources.length === 1 ? "" : "s"}, but no competitor profiles met strict evidence-attribution requirements${omitted}. This does not mean no competitors exist—treat profile-level competitor conclusions as insufficient and inspect the retrieved sources in Evidence & Confidence.`;
      emptyClass = "agent3-insufficient-note agent3-zero-validated-banner";
    } else {
      emptyMessage =
        "No competitor profiles met the evidence requirements. Treat profile-level competitor conclusions as insufficient—unavailable evidence does not mean no competitors exist.";
    }
    container.append(el("p", emptyClass, emptyMessage));
  }

  for (const [index, competitor] of competitors.entries()) {
    if (!competitor || typeof competitor !== "object") continue;
    if (isStructuredCompetitorProfile(competitor)) {
      container.append(
        renderCompetitorProfile(competitor, index, sourceMap, sourceDomIds, duplicateSourceIds, onJumpToEvidence),
      );
    } else {
      container.append(renderLegacyCompetitorProfile(competitor));
    }
  }

  renderAgent3Claims(container, "Market gap evidence", report.market_gap_claims, sourceMap, sourceDomIds, duplicateSourceIds, onJumpToEvidence);
  appendLabeledList(container, "Market gap summary", report.gap_analysis, "editorial-list");
  appendLabeledList(container, "Unavailable report information", report.unavailable_information, "editorial-list editorial-list-warn");
  appendField(container, "Unsupported claims omitted", report.unsupported_claims_count);
  appendLabeledList(container, "Research issues", report.errors, "editorial-list editorial-list-warn");

  if (Array.isArray(report.search_queries_used) && report.search_queries_used.length) {
    const queries = document.createElement("details");
    queries.className = "agent3-collapsible";
    queries.append(el("summary", "", "Research queries used"));
    appendList(queries, report.search_queries_used, "editorial-list");
    container.append(queries);
  }
}

function renderLegacyCompetitorProfile(competitor) {
  const card = el("article", "orchestration-detail-card");
  card.append(el("h4", "orchestration-subtitle", competitor.name || "Competitor profile"));
  if (competitor.url) {
    const website = el("p", "orchestration-website");
    website.append(el("span", "orchestration-field-label", "Competitor website (not supporting evidence): "));
    website.append(createExternalLink(competitor.url, competitor.url));
    card.append(website);
  }
  appendField(card, "Domain", competitor.domain);
  appendField(card, "Description", competitor.description);
  appendField(card, "Offerings", competitor.offerings);
  appendField(card, "Strengths", competitor.strengths);
  appendField(card, "Weaknesses", competitor.weaknesses);
  const sourceUrls = Array.isArray(competitor.source_urls) ? competitor.source_urls : [];
  if (sourceUrls.length) {
    card.append(el("h5", "orchestration-subtitle", "Supporting sources from retrieved evidence"));
    renderSources(card, sourceUrls.map((url) => ({ url, title: url })));
  } else {
    card.append(
      el(
        "p",
        "orchestration-fallback-note",
        "No supporting URL matched retrieved evidence. Treat this profile as an unverified lead.",
      ),
    );
  }
  return card;
}

function renderCompetitorProfile(profile, index, sourceMap, sourceDomIds, duplicateSourceIds, onJumpToEvidence) {
  const card = el("article", "orchestration-detail-card agent3-competitor-card");
  const heading = el("div", "agent3-profile-heading");
  heading.append(el("h4", "agent3-competitor-name", profile.name || `Competitor ${index + 1}`));
  const type = ["direct", "indirect", "substitute", "unknown"].includes(profile.competitor_type)
    ? profile.competitor_type : "unknown";
  heading.append(createBadge(formatLabel(type), type === "unknown" ? "neutral" : "accent"));
  card.append(heading);

  if (profile.classification_basis) {
    card.append(el("p", "agent3-inference-label", "Analytical inference · competitor classification"));
    card.append(el("p", "agent3-inference-basis", profile.classification_basis));
  }
  if (profile.evidence_quality) {
    appendField(card, "Profile evidence quality", formatLabel(profile.evidence_quality));
  }

  if (profile.official_url) {
    const official = el("div", "agent3-official-url");
    official.append(el("span", "orchestration-field-label", "Source-attributed official website"));
    official.append(createExternalLink(profile.official_url, profile.official_url, "source-url"));
    official.append(el("p", "agent3-evidence-disclaimer", "The retrieved source attributes this URL to the competitor; website ownership was not independently verified."));
    card.append(official);
  }
  if (profile.url) {
    const representative = el("div", "agent3-representative-source");
    representative.append(el("span", "orchestration-field-label", "Representative evidence source"));
    representative.append(createExternalLink(profile.url, profile.url, "source-url"));
    if (profile.domain) representative.append(el("span", "agent3-source-domain", `Evidence source domain: ${profile.domain}`));
    card.append(representative);
  }

  if (typeof profile.description === "string" && profile.description.trim()) {
    appendField(card, "Summary description", profile.description.trim());
  }
  appendLabeledList(card, "Attributed offerings", profile.offerings, "editorial-list");
  appendLabeledList(card, "Reported strengths", profile.strengths, "editorial-list");
  appendLabeledList(card, "Reported weaknesses", profile.weaknesses, "editorial-list editorial-list-warn");

  renderAgent3Claims(card, "Profile claims", profile.claims, sourceMap, sourceDomIds, duplicateSourceIds, onJumpToEvidence);
  appendLabeledList(card, "Unavailable profile fields", profile.unavailable_fields, "editorial-list editorial-list-warn");
  return card;
}

function renderAgent3Claims(container, heading, claims, sourceMap, sourceDomIds, duplicateSourceIds, onJumpToEvidence) {
  if (!Array.isArray(claims) || claims.length === 0) return;
  const section = el("section", "agent3-claims-section");
  safeSetAttr(section, "aria-label", heading);
  section.append(el("h5", "agent3-claims-heading", heading));
  for (const claim of claims) {
    if (!claim || typeof claim !== "object") continue;
    const card = el("article", `agent3-claim-card ${claim.claim_type === "inference" ? "agent3-claim-inference" : "agent3-claim-sourced"}`);
    const fieldName = formatLabel(claim.field || "claim");
    const isInference = claim.claim_type === "inference";
    card.append(el("div", "agent3-claim-label", `${fieldName} · ${isInference ? "Analytical inference" : "Source-attributed"}`));
    if (claim.text) card.append(el("p", isInference ? "agent3-claim-text" : "agent3-claim-excerpt-text", claim.text));
    if (isInference && claim.inference_basis) {
      card.append(el("p", "agent3-inference-label", "Evidence basis"));
      card.append(el("p", "agent3-inference-basis", claim.inference_basis));
    }

    const citedIds = Array.isArray(claim.source_ids) ? claim.source_ids : [];
    const citationList = el("div", "agent3-source-refs");
    citationList.append(el("span", "orchestration-field-label", "Source IDs"));
    for (const sourceId of citedIds) {
      const anchorId = sourceDomIds.get(sourceId);
      if (anchorId) {
        const link = el("a", "source-ref-chip", sourceId);
        link.href = `#${anchorId}`;
        link.title = `Jump to retrieved source ${sourceId}`;
        if (typeof onJumpToEvidence === "function") safeAddListener(link, "click", onJumpToEvidence);
        citationList.append(link);
      } else {
        citationList.append(createBadge(duplicateSourceIds.has(sourceId) ? `${sourceId} · duplicate ID` : `${sourceId} · unavailable`, "missing"));
      }
    }
    if (citedIds.length) card.append(citationList);

    const excerpts = Array.isArray(claim.source_excerpts) ? claim.source_excerpts : [];
    for (const citation of excerpts) {
      if (!citation || typeof citation !== "object") continue;
      const source = sourceMap.get(citation.source_id);
      const exactMatch = source && typeof source.text === "string" && citation.excerpt === source.text;
      const details = document.createElement("details");
      details.className = "agent3-exact-excerpt";
      const summary = document.createElement("summary");
      summary.textContent = exactMatch ? `View exact source excerpt · ${citation.source_id}` : `Unavailable or mismatched excerpt · ${citation.source_id || "unknown source"}`;
      details.append(summary);
      if (exactMatch) details.append(el("blockquote", "", citation.excerpt));
      else details.append(el("p", "agent3-unresolved-note", "This citation did not resolve to an identical excerpt in the report source collection."));
      card.append(details);
    }
    section.append(card);
  }
  if (section.childElementCount) container.append(section);
}

function renderAgent3Source(source, index, duplicateSourceIds) {
  const card = el("article", "orchestration-source-card agent3-source-card");
  const isDuplicate = duplicateSourceIds.has(source.source_id);
  if (!isDuplicate && source.source_id) card.id = `agent3-evidence-${index}`;
  const heading = el("div", "orchestration-source-head");
  heading.append(createExternalLink(source.url, source.title || source.url || "Retrieved source", "source-title-link"));
  if (source.source_id) heading.append(createBadge(source.source_id, isDuplicate ? "missing" : "neutral"));
  card.append(heading);

  const metadata = [];
  if (source.category) metadata.push(`Category: ${source.category}`);
  if (source.query) metadata.push(`First query: ${source.query}`);
  if (Array.isArray(source.occurrences)) {
    for (const occurrence of source.occurrences) {
      const label = [occurrence?.category, occurrence?.query].filter(Boolean).join(" · ");
      if (label) metadata.push(`Occurrence: ${label}`);
    }
  }
  if (metadata.length) card.append(el("p", "source-meta", metadata.join(" · ")));

  const details = document.createElement("details");
  details.className = "orchestration-source-details agent3-source-text";
  details.append(el("summary", "", "View retrieved source text"));
  details.append(el("p", "source-snippet-preview", typeof source.text === "string" ? source.text : "No source text was returned."));
  card.append(details);
  return card;
}

/* ==========================================================================
   SECTION E: EVIDENCE & CONFIDENCE
   ========================================================================== */
function renderEvidenceAndConfidence(response) {
  const section = el("section", "report-section-card");
  safeSetAttr(section, "data-section", "evidence");

  const a1Out = response?.agent1?.output || null;
  const a2Out = response?.agent2?.output || null;
  const a3Out = response?.agent3?.output || null;

  const head = el("div", "report-section-head");
  const titleWrap = el("div");
  titleWrap.append(
    el("h3", "", "Evidence & Confidence"),
    el("p", "report-section-subtitle", "Traceable sources, confidence indicators, and research limitations across all report sections."),
  );
  head.append(titleWrap, createBadge("Source Provenance", "user"));
  section.append(head);

  // Confidence & coverage summary panel
  const summaryPanel = el("section", "report-panel");
  summaryPanel.append(el("h4", "overview-subcard-title", "Evidence quality & coverage"));
  const fields = el("div", "orchestration-fields");
  if (a2Out?.overall_confidence) {
    appendField(fields, "Market evidence confidence", formatLabel(a2Out.overall_confidence));
  }
  if (a2Out?.execution_metadata) {
    const ex = a2Out.execution_metadata;
    appendField(fields, "Market searches completed", `${ex.successful_queries ?? "—"} / ${ex.queries_executed ?? "—"}`);
    appendField(fields, "Market evidence records", ex.evidence_items_count ?? a2Out.evidence?.length ?? 0);
  }
  if (a3Out) {
    appendField(fields, "Competitor evidence status", formatLabel(a3Out.evidence_status || "insufficient"));
    if (a3Out.search_status) appendField(fields, "Competitor search coverage", formatLabel(a3Out.search_status));
    if (typeof a3Out.unsupported_claims_count === "number") {
      appendField(fields, "Unsupported competitor claims omitted", a3Out.unsupported_claims_count);
    }
  }
  if (a1Out?.evidence_package?.metadata_quality_summary?.average_completeness !== undefined) {
    appendField(
      fields,
      "Idea research metadata completeness",
      formatPercent(a1Out.evidence_package.metadata_quality_summary.average_completeness),
    );
  }
  if (fields.childElementCount) summaryPanel.append(fields);
  summaryPanel.append(
    el(
      "p",
      "agent3-evidence-disclaimer",
      "Source excerpts reproduce retrieved public web text; they are not independent factual verification.",
    ),
  );
  section.append(summaryPanel);

  // 1. Market Analysis Sources (canonical anchor #orchestration-agent2-source-<ID>)
  const marketEvidence = Array.isArray(a2Out?.evidence) ? a2Out.evidence : [];
  if (marketEvidence.length) {
    const marketPanel = el("section", "report-panel");
    marketPanel.append(el("h4", "overview-subcard-title", `Market Analysis Sources (${marketEvidence.length})`));
    const { duplicateIds } = buildMarketSourceIndex(marketEvidence);
    const list = el("div", "orchestration-source-list agent2-evidence-list");
    for (const item of marketEvidence) {
      if (item && typeof item === "object") list.append(renderOrchestrationMarketEvidence(item, duplicateIds));
    }
    marketPanel.append(list);
    section.append(marketPanel);
  }

  // 2. Competitor Intelligence Sources (canonical anchor #agent3-evidence-<index>)
  const compSources = Array.isArray(a3Out?.sources) ? a3Out.sources : [];
  if (compSources.length) {
    const compPanel = el("section", "report-panel agent3-evidence-panel");
    safeSetAttr(compPanel, "aria-label", "Competitor evidence sources");
    compPanel.append(el("h4", "overview-subcard-title", `Competitor Intelligence Sources (${compSources.length})`));
    const { duplicateSourceIds } = buildCompetitorSourceIndex(compSources);
    const list = el("div", "orchestration-source-list");
    for (const [index, source] of compSources.entries()) {
      if (source && typeof source === "object") list.append(renderAgent3Source(source, index, duplicateSourceIds));
    }
    compPanel.append(list);
    section.append(compPanel);
  }

  // 3. Idea Research Sources
  const packagedItems =
    a1Out?.evidence_package?.categories?.flatMap((group) => group.evidence_items || []) || [];
  const ideaSources = packagedItems.length ? packagedItems : a1Out?.search_report?.sources || [];
  if (ideaSources.length) {
    const ideaPanel = el("section", "report-panel");
    ideaPanel.append(el("h4", "overview-subcard-title", `Idea Research Sources (${ideaSources.length})`));
    renderSources(ideaPanel, ideaSources);
    section.append(ideaPanel);
  }

  if (!marketEvidence.length && !compSources.length && !ideaSources.length) {
    section.append(el("p", "empty-note", "No external evidence sources were returned for this validation report."));
  }

  return section;
}

/* ==========================================================================
   STAGE SECTION WRAPPER & TOP-LEVEL RENDERER
   ========================================================================== */
const SECTION_META = Object.freeze({
  agent1: {
    key: "idea",
    title: "Idea Research",
    subtitle: "Structured problem framing, customer profile, assumptions, and research gaps.",
  },
  agent2: {
    key: "market",
    title: "Market Opportunity",
    subtitle: "Market sizing (TAM, SAM, SOM), growth rates, customer demand, and emerging opportunities.",
  },
  agent3: {
    key: "competitors",
    title: "Competitive Landscape",
    subtitle: "Source-attributed competitor profiles, classifications, and market gaps.",
  },
});

function renderStageSection(root, name, result, bodyRenderer, { submission = null, onJumpToEvidence = null } = {}) {
  const status = normalizeAgentStatus(result?.status);
  const meta = SECTION_META[name];
  const card = el("section", "orchestration-agent-result");
  safeSetAttr(card, "data-section", meta.key);

  const header = el("div", "orchestration-agent-result-head");
  const titleWrap = el("div");
  titleWrap.append(
    el("h3", "", meta.title),
    el("p", "orchestration-agent-role", meta.subtitle),
  );
  header.append(titleWrap, createBadge(stageStatusLabel(status), `status-${status}`));
  card.append(header);

  if (result?.output) {
    bodyRenderer(card, result.output, name === "agent1" ? submission : onJumpToEvidence);
  } else if (status === "skipped") {
    card.append(el("p", "empty-note", "Skipped because an earlier research stage could not be completed."));
  } else if (status === "failed") {
    card.append(el("p", "empty-note", "This section could not be generated for this run."));
  } else if (status === "running") {
    card.append(el("p", "empty-note", "Research is currently in progress."));
  } else if (name === "agent2" && status === "succeeded") {
    card.append(el("p", "empty-note", "Market analysis finished, but no market report was returned."));
  } else {
    card.append(el("p", "empty-note", "No findings are available for this section yet."));
  }

  const errors = Array.isArray(result?.errors) ? result.errors : [];
  if (errors.length) {
    const box = el("div", "orchestration-error-list");
    for (const error of errors) {
      if (error?.message) box.append(el("p", "", error.message));
    }
    if (box.childElementCount) card.append(box);
  }

  root.append(card);
  return card;
}

export function renderOrchestrationResults(
  response,
  {
    loading = false,
    requestError = null,
    cancelled = false,
    cancelMessage = "",
    mode = null,
  } = {},
) {
  const root = document.querySelector("#orchestration-results");
  const overall = document.querySelector("#orchestration-overall-status");
  const notice = document.querySelector("#orchestration-notice");
  if (!root) return;
  clearChildren(root);

  if (overall) {
    const status = loading
      ? "running"
      : cancelled
        ? "cancelled"
        : response?.overall_status || (requestError ? "failed" : "not_started");
    const labelMap = {
      not_started: "READY",
      running: "IN PROGRESS",
      succeeded: "COMPLETED",
      partial: "PARTIAL RESULTS",
      cancelled: "CANCELLED",
      failed: "UNABLE TO COMPLETE",
    };
    overall.textContent = labelMap[status] || formatLabel(status).toUpperCase();
    overall.className = `status-pill status-pill-${status}`;
  }

  if (notice) {
    notice.textContent = loading
      ? ""
      : cancelled
        ? cancelMessage ||
          "Validation request was cancelled in the browser before a response was returned. Background research may still finish on the server."
        : requestError || "";
    notice.className = cancelled
      ? "status-callout orchestration-notice-cancelled"
      : requestError
        ? "status-callout status-callout-error"
        : "status-callout";
    notice.hidden = !notice.textContent;
  }

  if (loading || requestError) return;
  if (!response) return;

  if (mode === "DEMO") {
    root.append(
      el(
        "div",
        "orchestration-mode-callout orchestration-mode-demo",
        "Demo Preview — Simulated Data: Backend is running with local sample data. Displayed figures, competitors, and sources are illustrative placeholders and must not be used for real investment or business decisions.",
      ),
    );
  } else if (mode === "LIVE") {
    root.append(
      el(
        "div",
        "orchestration-mode-callout orchestration-mode-live",
        "Live Research — Findings were compiled from public web sources and automated analysis. Retrieved excerpts and summaries are not independently audited facts.",
      ),
    );
  }

  const navBar = el("div", "report-nav-bar");
  safeSetAttr(navBar, "role", "tablist");
  safeSetAttr(navBar, "aria-label", "Validation report sections");

  const filterButtons = [];
  const sectionCards = new Map();

  const selectSection = (targetKey) => {
    for (const [key, btn] of filterButtons) {
      const active = key === targetKey;
      btn.className = `orchestration-filter-tab${active ? " is-active" : ""}`;
      safeSetAttr(btn, "aria-selected", active ? "true" : "false");
    }
    for (const [sectionKey, card] of sectionCards.entries()) {
      card.hidden = targetKey !== "all" && targetKey !== sectionKey;
    }
  };

  const jumpToEvidence = () => {
    const evidenceCard = sectionCards.get("evidence");
    if (evidenceCard && evidenceCard.hidden) {
      selectSection("evidence");
    }
  };

  const tabDefs = [
    ["all", "Full Report"],
    ["overview", "Executive Overview"],
    ["market", "Market Opportunity"],
    ["competitors", "Competitive Landscape"],
    ["idea", "Idea Research"],
    ["evidence", "Evidence & Confidence"],
  ];

  for (const [key, label] of tabDefs) {
    const btn = el("button", `orchestration-filter-tab${key === "all" ? " is-active" : ""}`, label);
    btn.type = "button";
    safeSetAttr(btn, "role", "tab");
    safeSetAttr(btn, "aria-selected", key === "all" ? "true" : "false");
    safeAddListener(btn, "click", () => selectSection(key));
    filterButtons.push([key, btn]);
    navBar.append(btn);
  }
  root.append(navBar);

  // Order: Executive Overview → Market Opportunity → Competitive Landscape → Idea Research → Evidence & Confidence
  const overviewCard = renderExecutiveOverview(response, { cancelled });
  root.append(overviewCard);
  sectionCards.set("overview", overviewCard);

  const marketCard = renderStageSection(root, "agent2", response.agent2, renderMarketOpportunityBody, {
    onJumpToEvidence: jumpToEvidence,
  });
  sectionCards.set("market", marketCard);

  const competitorCard = renderStageSection(root, "agent3", response.agent3, renderCompetitiveLandscapeBody, {
    onJumpToEvidence: jumpToEvidence,
  });
  sectionCards.set("competitors", competitorCard);

  const ideaCard = renderStageSection(root, "agent1", response.agent1, renderIdeaResearchBody, {
    submission: response.submission || null,
  });
  sectionCards.set("idea", ideaCard);

  const evidenceCard = renderEvidenceAndConfidence(response);
  root.append(evidenceCard);
  sectionCards.set("evidence", evidenceCard);
}
