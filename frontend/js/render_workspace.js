/**
 * Renders the Two-Phase Six-Agent LangGraph execution workspace.
 * Explicitly represents parallel Phase 1 research, the aggregation barrier,
 * parallel Phase 2 strategic synthesis, and final evaluation composition.
 */

import { PHASE1_AGENTS, PHASE2_AGENTS } from "./config.js";
import {
  clearChildren,
  el,
  statusBadgeVariant,
  statusDisplayLabel,
} from "./dom.js";

function stepVisualClass(status) {
  if (status === "running") return "step-active";
  if (status === "succeeded" || status === "completed") return "step-completed";
  if (status === "partial" || status === "insufficient_evidence" || status === "cancelled") {
    return "step-partial";
  }
  if (status === "failed") return "step-failed";
  return "step-pending";
}

function summarizeAgentDetail(agentDef, evalState, record) {
  if (evalState.isRunning) {
    return "Part of this parallel phase; individual progress is not streamed by the API.";
  }
  if (evalState.cancelled && !evalState.response) {
    return "Evaluation cancelled in the browser before results returned.";
  }
  if (record) {
    const bits = [];
    if (record.availability) bits.push(`Coverage: ${statusDisplayLabel(record.availability)}`);
    if (typeof record.timing_ms === "number") bits.push(`${Math.round(record.timing_ms)} ms`);
    if (typeof record.attempts === "number" && record.attempts > 1) {
      bits.push(`${record.attempts} attempts`);
    }
    if (Array.isArray(record.errors) && record.errors.length > 0) {
      bits.push(record.errors[0]);
    } else if (Array.isArray(record.limitations) && record.limitations.length > 0) {
      bits.push(record.limitations[0]);
    }
    if (bits.length > 0) return bits.join(" · ");
  }
  return agentDef.defaultDetail;
}

function buildAgentCard(agentDef, status, evalState, record) {
  const card = el("article", `tp-agent-card ${stepVisualClass(status)}`);
  card.id = `agent-card-${agentDef.key}`;

  const top = el("div", "tp-agent-card-top");
  top.append(el("span", "tp-agent-num", agentDef.number));

  const pill = el("span", `pill-tag pill-${statusBadgeVariant(status)}`, statusDisplayLabel(status));
  pill.id = `agent-status-${agentDef.key}`;
  top.append(pill);

  card.append(top);
  card.append(el("h3", "tp-agent-title", agentDef.title));

  const detail = el("p", "tp-agent-detail", summarizeAgentDetail(agentDef, evalState, record));
  detail.id = `agent-detail-${agentDef.key}`;
  card.append(detail);

  return card;
}

function findAgentRecord(response, agentKey) {
  const records = response?.execution_and_limitations?.agent_records;
  if (!Array.isArray(records)) return null;
  return records.find((item) => item?.agent === agentKey) || null;
}

export function renderTwoPhaseWorkspace(container, evalState) {
  if (!container || !evalState) return;
  clearChildren(container);

  const response = evalState.response;

  // Phase 1 Group — Parallel Research
  const phase1Group = el("div", "tp-phase-group");
  const p1Header = el("div", "tp-phase-header");
  const p1TitleWrap = el("div", "tp-phase-title-group");
  p1TitleWrap.append(el("span", "tp-phase-kicker", "PHASE 1 · PARALLEL EXECUTION"));
  p1TitleWrap.append(el("h3", "tp-phase-title", "Independent Research Agents"));
  p1Header.append(p1TitleWrap);

  const p1Status = response?.metadata?.phase1_status || "waiting";
  const p1Badge = el("span", `status-pill status-pill-${p1Status}`, statusDisplayLabel(p1Status).toUpperCase());
  p1Badge.id = "phase1-status-badge";
  p1Header.append(p1Badge);
  phase1Group.append(p1Header);

  const p1Grid = el("div", "tp-phase-grid");
  for (const agentDef of PHASE1_AGENTS) {
    const status = response ? evalState.agents?.[agentDef.key] || "waiting" : "waiting";
    const record = findAgentRecord(response, agentDef.key);
    p1Grid.append(buildAgentCard(agentDef, status, evalState, record));
  }
  phase1Group.append(p1Grid);
  container.append(phase1Group);

  // Aggregation Barrier Node
  const barrier = el("div", "tp-barrier-node");
  barrier.id = "aggregation-node";
  const barrierCopy = el("div", "tp-barrier-copy");
  barrierCopy.append(el("p", "tp-barrier-title", "Research Aggregation & Canonical Provenance Handoff"));
  const canonicalSourcesCount = response?.evidence_and_confidence?.canonical_sources?.length ?? 0;
  const canonicalClaimsCount = response?.evidence_and_confidence?.canonical_claims?.length ?? 0;
  const barrierDetailText = response
      ? `Normalized ${canonicalSourcesCount} canonical source${canonicalSourcesCount === 1 ? "" : "s"} and ${canonicalClaimsCount} claim${canonicalClaimsCount === 1 ? "" : "s"} into Phase 2 context.`
      : evalState.isRunning
        ? "The backend performs a research aggregation and evidence handoff; intermediate results are not streamed to this page."
      : "Deduplicates Phase 1 sources, assigns canonical SRC IDs, and prepares grounded Phase 2 inputs.";
  const barrierDetail = el("p", "tp-barrier-detail", barrierDetailText);
  barrierDetail.id = "aggregation-detail";
  barrierCopy.append(barrierDetail);

  const barrierStatus = response
      ? response.metadata?.phase1_status === "failed"
        ? "failed"
        : "succeeded"
      : evalState.isRunning
        ? "waiting"
      : evalState.cancelled
        ? "cancelled"
        : "waiting";
  const barrierPill = el(
    "span",
    `pill-tag pill-${statusBadgeVariant(barrierStatus)}`,
    statusDisplayLabel(barrierStatus),
  );
  barrierPill.id = "aggregation-status";
  barrier.append(barrierCopy, barrierPill);
  container.append(barrier);

  // Phase 2 Group — Parallel Strategic Synthesis
  const phase2Group = el("div", "tp-phase-group");
  const p2Header = el("div", "tp-phase-header");
  const p2TitleWrap = el("div", "tp-phase-title-group");
  p2TitleWrap.append(el("span", "tp-phase-kicker", "PHASE 2 · PARALLEL EXECUTION"));
  p2TitleWrap.append(el("h3", "tp-phase-title", "Strategic Synthesis Agents"));
  p2Header.append(p2TitleWrap);

  const p2Status = response?.metadata?.phase2_status || "waiting";
  const p2Badge = el("span", `status-pill status-pill-${p2Status}`, statusDisplayLabel(p2Status).toUpperCase());
  p2Badge.id = "phase2-status-badge";
  p2Header.append(p2Badge);
  phase2Group.append(p2Header);

  const p2Grid = el("div", "tp-phase-grid");
  for (const agentDef of PHASE2_AGENTS) {
    const status = response ? evalState.agents?.[agentDef.key] || "waiting" : "waiting";
    const record = findAgentRecord(response, agentDef.key);
    p2Grid.append(buildAgentCard(agentDef, status, evalState, record));
  }
  phase2Group.append(p2Grid);
  container.append(phase2Group);

  // Final Evaluation Composer Node
  const composerNode = el("div", "tp-barrier-node");
  composerNode.id = "composer-node";
  const composerCopy = el("div", "tp-barrier-copy");
  composerCopy.append(el("p", "tp-barrier-title", "Final Evaluation Composer"));

  const issueCount = response?.cross_agent_consistency?.issues?.length ?? 0;
  const rejectedCount = response?.evidence_and_confidence?.rejected_strategic_findings?.length ?? 0;
  const completenessLabel = response?.metadata?.completeness
    ? statusDisplayLabel(response.metadata.completeness)
    : null;
  const composerVersion = response?.metadata?.composer_version || "";
  const composerSummary = response
      ? [
          completenessLabel ? `Completeness: ${completenessLabel}` : null,
          `${issueCount} consistency issue${issueCount === 1 ? "" : "s"}`,
          `${rejectedCount} rejected finding${rejectedCount === 1 ? "" : "s"}`,
          composerVersion ? `v${composerVersion}` : null,
          typeof evalState.elapsedSeconds === "number" && evalState.elapsedSeconds > 0
            ? `${evalState.elapsedSeconds}s total`
            : null,
        ]
          .filter(Boolean)
          .join(" · ")
      : evalState.isRunning
        ? "The final composer checks provenance and consistency after strategic analysis; its status is shown when the response arrives."
      : "Audits cross-agent consistency, filters unsupported claims, and compiles the final evaluation brief.";
  const composerDetail = el("p", "tp-barrier-detail", composerSummary);
  composerDetail.id = "composer-detail";
  composerCopy.append(composerDetail);

  const compStatus = response?.metadata?.composer_status || "waiting";
  const compPill = el(
    "span",
    `pill-tag pill-${statusBadgeVariant(compStatus)}`,
    statusDisplayLabel(compStatus),
  );
  compPill.id = "composer-status";
  composerNode.append(composerCopy, compPill);
  container.append(composerNode);
}
