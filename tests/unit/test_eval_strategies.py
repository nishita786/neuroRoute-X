from __future__ import annotations

import asyncio

import pytest

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import AnswerStage, CalibrationStatus, FinishReason, ScoreType, TaskType
from neuroroute.domain.models import Budget, CostEstimate, ModelRef, RateEstimate
from neuroroute.errors import ValidationError
from neuroroute.evaluation.cases import EvalCase
from neuroroute.evaluation.strategies import (
    CONFIDENCE_SOURCE_FIXTURE_SELF_REPORT,
    AlwaysCheapStrategy,
    ConfidenceThresholdConfig,
    ConfidenceThresholdStrategy,
    NeuroRouteXAdaptiveConfig,
    NeuroRouteXAdaptiveStrategy,
)
from neuroroute.execution.challenge import ChallengeExecutor
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.base import Completion, InitialAnswerRequest
from neuroroute.providers.fake import MockEscalationProvider, MockRepairProvider


class FixedInitialProvider:
    def __init__(self, text: str = "4", *, cost_usd: float = 0.01, latency_ms: int = 10) -> None:
        self.text = text
        self.cost_usd = cost_usd
        self.latency_ms = latency_ms
        self.calls = 0

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        self.calls += 1
        return Completion(
            text=self.text,
            model=ModelRef(name="mock-base-1", tier=__import__("neuroroute.domain.enums", fromlist=["ModelTier"]).ModelTier.BASE),
            stage=AnswerStage.INITIAL,
            tokens_in=1,
            tokens_out=1,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
            finish_reason=FinishReason.STOP,
        )


def case(confidence: float | None = 0.4, query: str = "What is 2 + 2?", gold: str = "4") -> EvalCase:
    return EvalCase(
        case_id="c1",
        task_type=TaskType.MATH,
        query=query,
        gold_answer=gold,
        fixture_self_reported_confidence=confidence,
    )


def orchestrator(text: str = "4") -> ExecutionOrchestrator:
    return ExecutionOrchestrator(
        initial=FixedInitialProvider(text=text),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
    )


def budget() -> Budget:
    return Budget(max_usd=1.0, max_ms=5000)


def estimate() -> CostEstimate:
    return CostEstimate(usd=0.05, latency_ms=100)


def test_always_cheap_runs_once_with_no_intervention() -> None:
    strategy = AlwaysCheapStrategy(orchestrator(text="4"))
    result = asyncio.run(strategy.run_case(case=case(), budget=budget(), estimate=estimate(), episode_id="e1"))

    assert result.strategy_id == "always_cheap"
    assert result.final_answer == "4"
    assert result.intervention is False
    assert result.intervention_kind is None
    assert result.cost_usd == pytest.approx(0.01)
    assert result.latency_ms == 10
    assert result.budget_adherent is True
    assert result.confidence_source is None


def test_confidence_threshold_records_uncalibrated_fixture_provenance() -> None:
    strategy = ConfidenceThresholdStrategy(orchestrator(text="4"), ConfidenceThresholdConfig(threshold=0.7))
    result = asyncio.run(strategy.run_case(case=case(confidence=0.4), budget=budget(), estimate=estimate(), episode_id="e1"))

    assert result.strategy_id == "confidence_threshold"
    assert result.status == "abstained_below_threshold"
    assert result.final_answer is None
    assert result.intervention is True
    assert result.intervention_kind == "abstain_below_threshold"
    assert result.confidence_source == CONFIDENCE_SOURCE_FIXTURE_SELF_REPORT
    assert result.confidence_score_type is ScoreType.UNCALIBRATED_HEURISTIC
    assert result.confidence_calibration_status is CalibrationStatus.NONE
    assert result.confidence_value == pytest.approx(0.4)
    assert "not a calibrated probability" in " ".join(result.notes).lower()


def test_confidence_threshold_accepts_at_or_above_threshold() -> None:
    strategy = ConfidenceThresholdStrategy(orchestrator(text="4"), ConfidenceThresholdConfig(threshold=0.7))
    result = asyncio.run(strategy.run_case(case=case(confidence=0.7), budget=budget(), estimate=estimate(), episode_id="e1"))

    assert result.status == "accepted_above_threshold"
    assert result.final_answer == "4"
    assert result.intervention is False


def test_confidence_threshold_requires_fixture_confidence() -> None:
    strategy = ConfidenceThresholdStrategy(orchestrator(text="4"))
    with pytest.raises(ValidationError, match="fixture_self_reported_confidence"):
        asyncio.run(strategy.run_case(case=case(confidence=None), budget=budget(), estimate=estimate(), episode_id="e1"))


def test_confidence_threshold_rejects_escalation_action() -> None:
    with pytest.raises(ValidationError, match="below_threshold_action"):
        ConfidenceThresholdConfig(below_threshold_action="escalate")  # type: ignore[arg-type]


def test_neuroroute_adaptive_uses_coordinator_and_reports_challenge() -> None:
    coord = AdaptiveEpisodeCoordinator(
        orchestrator=orchestrator(text="Answer: 4"),
        executor=ChallengeExecutor(),
    )
    config = NeuroRouteXAdaptiveConfig(
        accept_rate=RateEstimate(
            success_rate=0.5,
            rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
            calibration_status=CalibrationStatus.NONE,
            sample_size=None,
            note="fixture",
        )
    )
    strategy = NeuroRouteXAdaptiveStrategy(coord, config)
    result = asyncio.run(strategy.run_case(case=case(confidence=0.4), budget=budget(), estimate=estimate(), episode_id="e1"))

    assert result.strategy_id == "neuroroute_adaptive_challenge_v1"
    assert result.intervention is True
    assert result.intervention_kind == "challenge"
    assert result.status == "accept_non_authoritative_checker_pass"
    assert result.final_answer == "Answer: 4"
    assert result.budget_adherent is True
    assert result.cost_usd is not None
    assert result.latency_ms is not None
