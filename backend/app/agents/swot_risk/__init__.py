"""Phase 2 SWOT & Risk Analysis Agent package.

Uses PEP 562 lazy attribute resolution so importing legacy `RiskItem` from
`app.agents.swot_risk.schemas` inside `app.graph.contracts` never triggers a
circular import with `app.graph.*`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent import (
        DEFAULT_SWOT_PROMPT_PATH,
        SWOTRiskAgent,
        build_swot_research_digest,
        classify_risk_priority_tier,
        load_swot_system_prompt,
        prioritize_risks,
    )
    from .schemas import (
        PRIORITIZATION_METHODOLOGY,
        EvidenceConfidence,
        PrioritizedRiskEntry,
        RejectedFindingRecord,
        RiskCategory,
        RiskImpact,
        RiskItem,
        RiskLevel,
        RiskLikelihood,
        RiskMitigation,
        RiskPriorityTier,
        StrategicAnalysisStatus,
        StrategicAssumption,
        StrategicEpistemicType,
        StrategicEvidenceRef,
        SWOTExecutionMetadata,
        SWOTExecutionMode,
        SWOTExecutionStatus,
        SWOTFinding,
        SWOTReport,
        SWOTRiskAnalysisResponse,
        SWOTRiskAssessment,
        SWOTRiskLLMOutput,
    )

_AGENT_EXPORTS = frozenset(
    {
        "DEFAULT_SWOT_PROMPT_PATH",
        "SWOTRiskAgent",
        "build_swot_research_digest",
        "classify_risk_priority_tier",
        "load_swot_system_prompt",
        "prioritize_risks",
    }
)

_SCHEMA_EXPORTS = frozenset(
    {
        "PRIORITIZATION_METHODOLOGY",
        "EvidenceConfidence",
        "PrioritizedRiskEntry",
        "RejectedFindingRecord",
        "RiskCategory",
        "RiskImpact",
        "RiskItem",
        "RiskLevel",
        "RiskLikelihood",
        "RiskMitigation",
        "RiskPriorityTier",
        "SWOTExecutionMetadata",
        "SWOTExecutionMode",
        "SWOTExecutionStatus",
        "SWOTFinding",
        "SWOTReport",
        "SWOTRiskAnalysisResponse",
        "SWOTRiskAssessment",
        "SWOTRiskLLMOutput",
        "StrategicAnalysisStatus",
        "StrategicAssumption",
        "StrategicEpistemicType",
        "StrategicEvidenceRef",
    }
)


def __getattr__(name: str) -> Any:
    if name in _AGENT_EXPORTS:
        module = importlib.import_module("app.agents.swot_risk.agent")
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _SCHEMA_EXPORTS:
        module = importlib.import_module("app.agents.swot_risk.schemas")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _AGENT_EXPORTS | _SCHEMA_EXPORTS)


__all__ = [
    "DEFAULT_SWOT_PROMPT_PATH",
    "PRIORITIZATION_METHODOLOGY",
    "EvidenceConfidence",
    "PrioritizedRiskEntry",
    "RejectedFindingRecord",
    "RiskCategory",
    "RiskImpact",
    "RiskItem",
    "RiskLevel",
    "RiskLikelihood",
    "RiskMitigation",
    "RiskPriorityTier",
    "SWOTExecutionMetadata",
    "SWOTExecutionMode",
    "SWOTExecutionStatus",
    "SWOTFinding",
    "SWOTReport",
    "SWOTRiskAgent",
    "SWOTRiskAnalysisResponse",
    "SWOTRiskAssessment",
    "SWOTRiskLLMOutput",
    "StrategicAnalysisStatus",
    "StrategicAssumption",
    "StrategicEpistemicType",
    "StrategicEvidenceRef",
    "build_swot_research_digest",
    "classify_risk_priority_tier",
    "load_swot_system_prompt",
    "prioritize_risks",
]
