"""Pydantic schemas for SWOT and Risk Analysis Agent (Milestone 3)."""

from typing import Literal

from pydantic import BaseModel, Field


class RiskItem(BaseModel):
    """A single identified risk with severity and mitigation."""

    title: str
    description: str
    severity: Literal["low", "medium", "high"] = "medium"
    mitigation: str = ""


class SWOTReport(BaseModel):
    """Full SWOT and Risk Analysis output."""

    idea: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)
    threats: list[str] = Field(default_factory=list)
    risks: list[RiskItem] = Field(default_factory=list)
    summary: str = ""
    errors: list[str] = Field(default_factory=list)
