/** Render complete orchestration results without inferring missing agent data. */

import { clearChildren, createBadge, createExternalLink, el, formatLabel } from "./dom.js";

function appendList(container, values, className = "editorial-list") {
  if (!Array.isArray(values) || values.length === 0) return;
  const list = el("ul", className);
  for (const value of values) {
    if (typeof value === "string" && value.trim()) list.append(el("li", "", value));
  }
  if (list.childElementCount) container.append(list);
}

function appendField(container, label, value) {
  if (value === null || value === undefined || value === "") return;
  const row = el("div", "orchestration-field");
  row.append(el("span", "orchestration-field-label", label));
  row.append(el("span", "orchestration-field-value", Array.isArray(value) ? value.join(", ") : value));
  container.append(row);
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
    const meta = [source.domain, source.category, source.reliability]
      .filter((item) => typeof item === "string" && item.trim());
    meta.push("Retrieved source · not independently verified");
    card.append(el("p", "source-meta", meta.join(" · ")));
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

function renderAgent1(container, output) {
  const brief = output?.idea_brief;
  if (!brief) {
    container.append(el("p", "empty-note", "Agent 1 returned no idea brief."));
    return;
  }
  const fields = el("div", "orchestration-fields");
  appendField(fields, "Problem", brief.problem);
  appendField(fields, "Solution", brief.solution);
  appendField(fields, "Industry", brief.industry);
  appendField(fields, "Business model", brief.business_model);
  appendField(fields, "Target customers", brief.target_customers);
  appendField(fields, "Geography", brief.target_geography);
  if (fields.childElementCount) container.append(fields);
  appendList(container, brief.assumptions, "editorial-list");
  appendList(container, brief.missing_information, "editorial-list editorial-list-warn");

  const research = output.research_plan;
  if (research) {
    container.append(el("h4", "orchestration-subtitle", "Research summary"));
    appendField(container, "Planned queries", Array.isArray(research.queries) ? research.queries.length : null);
    appendList(container, research.research_gaps, "editorial-list");
    appendList(container, research.assumptions_to_validate, "editorial-list editorial-list-warn");
  }
  const searchReport = output.search_report;
  if (searchReport) {
    const fields = el("div", "orchestration-fields");
    appendField(fields, "Successful queries", searchReport.successful_queries);
    appendField(fields, "Failed queries", searchReport.failed_queries);
    appendField(fields, "Unique sources", searchReport.unique_sources_count);
    if (fields.childElementCount) container.append(fields);
  }
  const metadata = output.execution_metadata;
  if (metadata?.idea_analysis_fallback_used || metadata?.query_planning_fallback_used) {
    container.append(el("p", "orchestration-fallback-note", "A fallback language model was used for part of Agent 1."));
  }
  const evidence = output.evidence_package?.categories?.flatMap((group) => group.evidence_items || []) || [];
  const sources = output.search_report?.sources || evidence;
  container.append(el("h4", "orchestration-subtitle", "Evidence and sources"));
  renderSources(container, sources);
  if (!sources.length) container.append(el("p", "empty-note", "Agent 1 returned no source records."));
}

function renderAgent2(container, output) {
  const overview = output?.market_overview;
  if (overview) {
    const fields = el("div", "orchestration-fields");
    appendField(fields, "Industry", overview.industry);
    appendField(fields, "Sub-industry", overview.sub_industry);
    appendField(fields, "Business model", overview.business_model);
    appendField(fields, "Target geography", overview.target_geography);
    appendField(fields, "Customer segments", overview.target_customer_segments);
    appendField(fields, "Confidence", output.overall_confidence);
    container.append(fields);
  }

  const size = output?.market_size;
  if (size) {
    const fields = el("div", "orchestration-fields");
    for (const key of ["tam", "sam", "som"]) {
      const item = size[key];
      if (item && item.value !== null && item.value !== undefined) {
        appendField(fields, key.toUpperCase(), `${item.currency || ""} ${item.value} ${item.unit || ""}`.trim());
      }
    }
    if (fields.childElementCount) {
      container.append(el("h4", "orchestration-subtitle", "Market sizing"), fields);
    }
  }
  if (output?.market_growth) {
    const growth = output.market_growth;
    const fields = el("div", "orchestration-fields");
    appendField(fields, "CAGR", growth.cagr === null || growth.cagr === undefined ? null : `${growth.cagr}%`);
    appendField(fields, "Forecast period", growth.forecast_period);
    if (fields.childElementCount) container.append(el("h4", "orchestration-subtitle", "Market growth"), fields);
  }
  const customer = output?.customer_analysis;
  if (customer) {
    const segments = customer.segments || customer.primary_segments || [];
    if (Array.isArray(segments) && segments.length) {
      container.append(el("h4", "orchestration-subtitle", "Customer segmentation"));
      for (const segment of segments) {
        const card = el("article", "orchestration-detail-card");
        card.append(el("h5", "", segment.name || segment.segment || "Customer segment"));
        if (segment.description) card.append(el("p", "", segment.description));
        container.append(card);
      }
    }
  }
  const evidence = Array.isArray(output?.evidence) ? output.evidence : [];
  const execution = output?.execution_metadata;
  if (execution?.llm_degraded || execution?.search_degraded) {
    container.append(
      el(
        "p",
        "orchestration-fallback-note",
        `Agent 2 reported degraded processing${execution.llm_degraded ? " (language model fallback or issue)" : ""}${execution.search_degraded ? " (some searches failed)" : ""}.`,
      ),
    );
  }
  container.append(el("h4", "orchestration-subtitle", "Evidence and limitations"));
  renderSources(container, evidence);
  appendList(container, output?.limitations, "editorial-list editorial-list-warn");
  if (!evidence.length) container.append(el("p", "empty-note", "Agent 2 returned no evidence records."));
}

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

function mergeCompetitorRecords(records) {
  const merged = new Map();
  records.forEach((record, index) => {
    if (!record || typeof record !== "object") return;
    const domain = normalizeCompetitorDomain(record);
    const name = typeof record.name === "string" ? record.name.trim() : "";
    const identity = domain
      ? `domain:${domain}`
      : name
        ? `name:${name.toLowerCase().replace(/\s+/g, " ")}`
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
  });
  return [...merged.values()];
}

function renderAgent3(container, output) {
  const searchStatus = output?.search_status || "unknown";
  if (searchStatus === "failed") {
    container.append(
      el(
        "p",
        "orchestration-error-list",
        "Competitor search failed. No conclusion about the competitive landscape can be drawn.",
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

  const competitors = mergeCompetitorRecords(
    Array.isArray(output?.competitors) ? output.competitors : [],
  );
  if (!competitors.length) {
    const emptyMessage = {
      succeeded: "Searches completed, but no usable competitor evidence was found. This does not establish that competitors are absent.",
      partial: "Some searches failed and no usable competitor evidence was returned. The competitive landscape remains unassessed.",
      failed: "No competitor result is available because the search stage failed.",
      unknown: "No competitor profiles were returned; there is not enough information to assess the competitive landscape.",
    }[searchStatus] || "No competitor profiles were returned; the competitive landscape remains unassessed.";
    container.append(el("p", "empty-note", emptyMessage));
  }
  for (const competitor of competitors) {
    if (!competitor || typeof competitor !== "object") continue;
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
    container.append(card);
  }
  if (Array.isArray(output?.gap_analysis) && output.gap_analysis.length) {
    container.append(el("h4", "orchestration-subtitle", "Observed gaps"));
    appendList(container, output.gap_analysis, "editorial-list");
  }
  if (output?.summary) container.append(el("p", "agent-chapter-lead", output.summary));
  if (Array.isArray(output?.search_queries_used) && output.search_queries_used.length) {
    appendField(container, "Queries used", output.search_queries_used);
  }
}

function renderAgentSection(root, name, result, renderer) {
  const card = el("section", "orchestration-agent-result");
  const header = el("div", "orchestration-agent-result-head");
  header.append(el("h3", "", `Agent ${name.slice(-1)}`));
  header.append(createBadge(formatLabel(result?.status || "not_started"), `status-${result?.status || "not_started"}`));
  card.append(header);
  if (result?.output) renderer(card, result.output);
  else if (result?.status === "skipped") card.append(el("p", "empty-note", "Skipped because a required upstream agent did not complete."));
  else if (result?.status === "failed") card.append(el("p", "empty-note", "This agent did not return an output."));
  else if (result?.status === "running") card.append(el("p", "empty-note", "This agent is currently running."));
  else card.append(el("p", "empty-note", "No result is available for this agent yet."));
  const errors = Array.isArray(result?.errors) ? result.errors : [];
  if (errors.length) {
    const box = el("div", "orchestration-error-list");
    for (const error of errors) {
      if (error?.message) box.append(el("p", "", error.message));
    }
    if (box.childElementCount) card.append(box);
  }
  root.append(card);
}

export function renderOrchestrationResults(
  response,
  { loading = false, requestError = null, currentRunId = "" } = {},
) {
  const root = document.querySelector("#orchestration-results");
  const overall = document.querySelector("#orchestration-overall-status");
  const runId = document.querySelector("#orchestration-run-id");
  const notice = document.querySelector("#orchestration-notice");
  if (!root) return;
  clearChildren(root);
  if (overall) {
    const status = loading ? "running" : response?.overall_status || (requestError ? "failed" : "not_started");
    overall.textContent = `WORKFLOW: ${formatLabel(status).toUpperCase()}`;
    overall.className = `status-pill status-pill-${status}`;
  }
  if (runId) runId.textContent = response?.run_id || currentRunId || "";
  if (notice) {
    notice.textContent = loading
      ? "Running the three agents in sequence. Individual outputs and statuses will appear when the server returns the aggregate response."
      : requestError || "";
    notice.hidden = !notice.textContent;
  }
  if (loading || requestError) return;
  if (!response) return;
  const renderers = { agent1: renderAgent1, agent2: renderAgent2, agent3: renderAgent3 };
  for (const name of ["agent1", "agent2", "agent3"]) {
    renderAgentSection(root, name, response[name], renderers[name]);
  }
}
