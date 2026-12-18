"""Pydantic schemas for the Phase 2 SWOT & Risk Analysis Agent.

Defines deprecated legacy compatibility models (`RiskItem`, `SWOTReport`)
eagerly with zero `app.graph.*` imports so untouched Phase 1 contracts
(`app.graph.contracts.ProvisionalSWOTOutput`) can import `RiskItem` without
creating a circular import.

All Phase 2 SWOT & Risk models (`SWOTFinding`, `SWOTRiskAssessment`,
`SWOTRiskAnalysisResponse`, etc.) are re-exported transparently via PEP 562
lazy module attributes from `_phase2_schemas`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from app.agents.swot_risk._phase2_schemas import (
        PRIORITIZATION_METHODOLOGY,
        EvidenceConfidence,
        PrioritizedRiskEntry,
        RejectedFindingRecord,
        RiskCategory,
        RiskImpact,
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
        SWOTRiskAnalysisResponse,
        SWOTRiskAssessment,
        SWOTRiskLLMOutput,
    )


class RiskItem(BaseModel):
    """DEPRECATED legacy risk item retained for `ProvisionalSWOTOutput` compatibility."""

    title: str
    description: str
    severity: Literal["low", "medium", "high"] = "medium"
    mitigation: str = ""


class SWOTReport(BaseModel):
    """DEPRECATED legacy SWOT report retained only for backwards import compatibility."""

    idea: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)
    threats: list[str] = Field(default_factory=list)
    risks: list[RiskItem] = Field(default_factory=list)
    summary: str = ""
    errors: list[str] = Field(default_factory=list)


_PHASE2_EXPORTS = frozenset(
    {
        "PRIORITIZATION_METHODOLOGY",
        "EvidenceConfidence",
        "PrioritizedRiskEntry",
        "RejectedFindingRecord",
        "RiskCategory",
        "RiskImpact",
        "RiskLevel",
        "RiskLikelihood",
        "RiskMitigation",
        "RiskPriorityTier",
        "SWOTExecutionMetadata",
        "SWOTExecutionMode",
        "SWOTExecutionStatus",
        "SWOTFinding",
        "SWOTRiskAnalysisResponse",
        "SWOTRiskAssessment",
        "SWOTRiskLLMOutput",
        "StrategicAnalysisStatus",
        "StrategicAssumption",
        "StrategicEpistemicType",
        "StrategicEvidenceRef",
        "_LLMProposedFinding",
        "_LLMProposedMitigation",
        "_LLMProposedRisk",
    }
)


def __getattr__(name: str) -> Any:
    if name in _PHASE2_EXPORTS:
        module = importlib.import_module("app.agents.swot_risk._phase2_schemas")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _PHASE2_EXPORTS)


__all__ = [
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
]
