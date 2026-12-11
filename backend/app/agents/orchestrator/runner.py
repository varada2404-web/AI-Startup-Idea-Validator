"""Sequential orchestration for Agent 1, 2, 3, and 4 (SWOT) interfaces."""

from __future__ import annotations

import asyncio

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent
from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.agent import MarketAnalysisAgent
from app.agents.market_analysis.schemas import MarketAnalysisRequest, MarketAnalysisStatus
from app.agents.orchestrator.schemas import (
    Agent3Context,
    AgentError,
    AgentName,
    AgentResult,
    AgentStatus,
    OrchestrationResponse,
    OrchestrationStatus,
    StartupSubmission,
    evidence_from_agent1,
    evidence_from_agent2,
)
from app.agents.swot_risk.agent import SWOTRiskAgent
from app.agents.swot_risk.schemas import SWOTReport
from app.agents.web_search.agent1_runner import Agent1Runner
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.idea import StartupIdeaInput


class SequentialAgentOrchestrator:
    """Run Agent 1 → Agent 2 → Agent 3 → Agent 4 (SWOT) while preserving typed results."""

    def __init__(
        self,
        *,
        agent1_runner: Agent1Runner,
        agent2_agent: MarketAnalysisAgent,
        agent3_agent: CompetitorDiscoveryAgent,
        agent4_agent: SWOTRiskAgent | None = None,
    ) -> None:
        self._agent1 = agent1_runner
        self._agent2 = agent2_agent
        self._agent3 = agent3_agent
        self._agent4 = agent4_agent

    async def run(
        self, submission: StartupSubmission | dict[str, object]
    ) -> OrchestrationResponse:
        """Execute all agents in sequence, stopping downstream work after hard failures."""
        original = (
            submission
            if isinstance(submission, StartupSubmission)
            else StartupSubmission.model_validate(submission)
        )
        agent1_result: AgentResult[Agent1RunResponse]
        agent2_result: AgentResult
        agent3_result: AgentResult

        try:
            a1_output = await asyncio.to_thread(
                self._agent1.run,
                StartupIdeaInput(
                    idea=original.idea,
                    target_geography=original.target_geography,
                ),
            )
        except Exception as exc:
            agent1_result = self._failed_result(AgentName.AGENT1, exc)
            agent2_result = self._skipped_result(AgentName.AGENT2, AgentName.AGENT1)
            agent3_result = self._skipped_result(AgentName.AGENT3, AgentName.AGENT1)
            return self._response(original, agent1_result, agent2_result, agent3_result, None)

        a1_status = (
            AgentStatus.SUCCEEDED
            if a1_output.execution_metadata.overall_status == Agent1OverallStatus.SUCCESS
            else AgentStatus.PARTIAL
        )
        agent1_result = AgentResult[Agent1RunResponse](status=a1_status, output=a1_output)

        target_customer = self._target_customer(original, a1_output)
        a2_request = MarketAnalysisRequest(
            idea_id=original.run_id,
            idea=original.idea,
            target_geography=original.target_geography,
            target_customer=target_customer,
            industry_hint=a1_output.idea_brief.industry,
            business_model_hint=a1_output.idea_brief.business_model,
        )
        try:
            a2_output = await asyncio.to_thread(self._agent2.run, a2_request)
        except Exception as exc:
            agent2_result = self._failed_result(AgentName.AGENT2, exc)
            agent3_result = self._skipped_result(AgentName.AGENT3, AgentName.AGENT2)
            return self._response(original, agent1_result, agent2_result, agent3_result)

        if a2_output.status == MarketAnalysisStatus.COMPLETED:
            a2_status = AgentStatus.SUCCEEDED
        elif a2_output.status == MarketAnalysisStatus.PARTIAL:
            a2_status = AgentStatus.PARTIAL
        else:
            # Preserve the typed failure output, but do not treat it as a usable
            # dependency for Agent 3.
            a2_status = AgentStatus.FAILED
        agent2_result = AgentResult(status=a2_status, output=a2_output)
        if a2_status == AgentStatus.FAILED:
            agent3_result = self._skipped_result(AgentName.AGENT3, AgentName.AGENT2)
            return self._response(original, agent1_result, agent2_result, agent3_result, None)

        context = self._build_agent3_context(original, a1_output, a2_output, target_customer)
        try:
            a3_output = await self._agent3.run(original.idea, context=context)
        except Exception as exc:
            agent3_result = self._failed_result(AgentName.AGENT3, exc)
            return self._response(original, agent1_result, agent2_result, agent3_result, None)

        # The existing Agent 3 response stores provider exceptions as strings.
        # Replace those strings at the orchestration boundary before returning it.
        a3_has_errors = bool(a3_output.errors)
        safe_a3_output = a3_output.model_copy(
            update={
                "errors": (
                    ["Some competitor research operations failed; available results are retained."]
                    if a3_has_errors
                    else []
                )
            }
        )
        if not a3_output.search_queries_used and a3_has_errors:
            a3_status = AgentStatus.FAILED
        elif a3_has_errors:
            a3_status = AgentStatus.PARTIAL
        else:
            a3_status = AgentStatus.SUCCEEDED
        agent3_result = AgentResult[CompetitorReport](
            status=a3_status,
            output=safe_a3_output,
            errors=(
                [self._safe_error(AgentName.AGENT3, "partial_execution")]
                if a3_status in {AgentStatus.PARTIAL, AgentStatus.FAILED}
                else []
            ),
        )

        # Agent 4 — SWOT and Risk Analysis (optional, runs after Agent 3)
        agent4_result: AgentResult[SWOTReport] | None = None
        if self._agent4 is not None:
            if a3_status == AgentStatus.FAILED:
                agent4_result = self._skipped_result(AgentName.AGENT4, AgentName.AGENT3)
            else:
                try:
                    a4_output = await self._agent4.run(
                        idea=original.idea,
                        competitor_report=safe_a3_output,
                        market_report=a2_output,
                    )
                    a4_has_errors = bool(a4_output.errors)
                    a4_status = AgentStatus.SUCCEEDED if not a4_has_errors else AgentStatus.PARTIAL
                    agent4_result = AgentResult[SWOTReport](
                        status=a4_status,
                        output=a4_output,
                        errors=(
                            [self._safe_error(AgentName.AGENT4, "partial_execution")]
                            if a4_status == AgentStatus.PARTIAL
                            else []
                        ),
                    )
                except Exception as exc:
                    agent4_result = self._failed_result(AgentName.AGENT4, exc)

        return self._response(original, agent1_result, agent2_result, agent3_result, agent4_result)

    @staticmethod
    def _target_customer(
        submission: StartupSubmission, agent1: Agent1RunResponse
    ) -> str | None:
        if submission.target_customer:
            return submission.target_customer
        inferred = agent1.idea_brief.target_customers[:3]
        if not inferred:
            return None
        return ", ".join(inferred)[:300].strip() or None

    @staticmethod
    def _build_agent3_context(
        submission: StartupSubmission,
        agent1: Agent1RunResponse,
        agent2,
        target_customer: str | None,
    ) -> Agent3Context:
        agent1_refs = []
        seen_ids: set[str] = set()
        for group in agent1.evidence_package.categories:
            for item in group.evidence_items:
                if item.evidence_id not in seen_ids:
                    agent1_refs.append(evidence_from_agent1(item))
                    seen_ids.add(item.evidence_id)

        return Agent3Context(
            run_id=submission.run_id,
            original_idea=submission.idea,
            target_geography=submission.target_geography,
            target_customer=target_customer,
            idea_brief=agent1.idea_brief,
            agent1_evidence=agent1_refs,
            market_overview=agent2.market_overview,
            agent2_evidence=[evidence_from_agent2(item) for item in agent2.evidence],
        )

    @staticmethod
    def _safe_error(agent: AgentName, code: str) -> AgentError:
        messages = {
            AgentName.AGENT1: "Agent 1 could not complete. Retry using this run ID.",
            AgentName.AGENT2: "Agent 2 could not complete. Retry using this run ID.",
            AgentName.AGENT3: "Agent 3 could not complete. Retry using this run ID.",
            AgentName.AGENT4: "Agent 4 (SWOT) could not complete. Retry using this run ID.",
        }
        safe_code = "timeout" if code == "timeout" else "agent_execution_failed"
        return AgentError(agent=agent, code=safe_code, message=messages[agent])

    @classmethod
    def _failed_result(cls, agent: AgentName, exc: Exception) -> AgentResult:
        # Exception messages can contain credentials, prompts, or raw provider
        # payloads. Only classify a timeout; never serialize the exception.
        code = "timeout" if isinstance(exc, TimeoutError) else "execution_failed"
        return AgentResult(status=AgentStatus.FAILED, errors=[cls._safe_error(agent, code)])

    @classmethod
    def _skipped_result(cls, agent: AgentName, dependency: AgentName) -> AgentResult:
        dependency_label = {
            AgentName.AGENT1: "Agent 1",
            AgentName.AGENT2: "Agent 2",
            AgentName.AGENT3: "Agent 3",
        }.get(dependency, "a required upstream agent")
        agent_label = {
            AgentName.AGENT2: "Agent 2",
            AgentName.AGENT3: "Agent 3",
            AgentName.AGENT4: "Agent 4 (SWOT)",
        }.get(agent, str(agent))
        message = f"{agent_label} was skipped because {dependency_label} did not complete."
        return AgentResult(
            status=AgentStatus.SKIPPED,
            errors=[
                AgentError(
                    agent=agent,
                    code="upstream_dependency_failed",
                    message=message,
                )
            ],
        )

    @staticmethod
    def _response(
        submission: StartupSubmission,
        agent1: AgentResult[Agent1RunResponse],
        agent2: AgentResult,
        agent3: AgentResult,
        agent4: AgentResult[SWOTReport] | None = None,
    ) -> OrchestrationResponse:
        if agent1.status == AgentStatus.FAILED:
            overall = OrchestrationStatus.FAILED
        elif all(
            result.status == AgentStatus.SUCCEEDED
            for result in [agent1, agent2, agent3]
            + ([agent4] if agent4 is not None else [])
        ):
            overall = OrchestrationStatus.SUCCEEDED
        else:
            overall = OrchestrationStatus.PARTIAL
        return OrchestrationResponse(
            run_id=submission.run_id,
            submission=submission,
            agent1=agent1,
            agent2=agent2,
            agent3=agent3,
            agent4=agent4,
            overall_status=overall,
        )
