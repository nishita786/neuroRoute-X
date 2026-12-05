"""End-to-end Phase 4 evaluation on deterministic fixtures.

Offline only: no network, no provider API calls, no code execution. Uses mock
initial providers and the real local math challenger/registry.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from neuroroute.challengers.base import VerificationContext
from neuroroute.domain.enums import AnswerStage, CalibrationStatus, FinishReason, ModelTier, ScoreType, TaskType
from neuroroute.domain.models import Budget, CostEstimate, ModelRef, RateEstimate
from neuroroute.evaluation.cases import load_dataset
from neuroroute.evaluation.report import write_run_report
from neuroroute.evaluation.runner import run_evaluation_async
from neuroroute.evaluation.strategies import (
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


class ScriptedInitialProvider:
    """Returns case/query-keyed answers for deterministic tests."""

    def __init__(self, answers_by_query: dict[str, str]) -> None:
        self.answers_by_query = answers_by_query

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        text = self.answers_by_query.get(request.query)
        if text is None:
            text = f"Answer: unknown ({request.query})"
        return Completion(
            text=text,
            model=ModelRef(name="mock-base-1", tier=ModelTier.BASE),
            stage=AnswerStage.INITIAL,
            tokens_in=4,
            tokens_out=8,
            latency_ms=5,
            cost_usd=0.0,
            finish_reason=FinishReason.STOP,
        )


def orchestrator(answers: dict[str, str]) -> ExecutionOrchestrator:
    from neuroroute.providers.fake import MockEscalationProvider, MockRepairProvider

    return ExecutionOrchestrator(
        initial=ScriptedInitialProvider(answers),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
    )


def test_end_to_end_fixture_run_produces_reports(tmp_path: Path) -> None:
    ds = load_dataset(Path("tests/fixtures/evaluation/math_eval_v1_dev.json"))
    answers = {
        "What is 2 + 2?": "Answer: 4",
        "What is 6 * 7?": "Answer: 42",
        "What is 1 / 3?": "Answer: 1/3",
    }
    orch = orchestrator(answers)
    coord = AdaptiveEpisodeCoordinator(
        orchestrator=orch,
        executor=ChallengeExecutor(),
    )

    strategies = [
        AlwaysCheapStrategy(orch, evidence_source="simulated_fixture_output"),
        ConfidenceThresholdStrategy(
            orch,
            ConfidenceThresholdConfig(threshold=0.7),
            evidence_source="simulated_fixture_output",
        ),
        NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=0.5,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                    sample_size=None,
                    note="fixture",
                )
            ),
            evidence_source="simulated_initial_with_deterministic_local_verification",
        ),
    ]

    result = asyncio.run(
        run_evaluation_async(
            run_id="phase4-e2e",
            dataset=ds,
            strategies=strategies,
            budget=Budget(max_usd=0.01, max_ms=10_000),
            estimate=CostEstimate(usd=0.0, latency_ms=5),
            seed=42,
            clock=lambda: "2026-03-26T00:00:00+00:00",
            config={
                "model_identity": {"initial": "mock-base-1 (deterministic-mock)"},
                "evidence_source": "simulated_fixture_output",
            },
            notes=("deterministic fixture end-to-end test",),
            purpose="evaluation",
        )
    )

    paths = write_run_report(result, tmp_path)
    assert paths["summary_json"].exists()
    assert paths["report_md"].exists()
    assert paths["case_results_jsonl"].exists()

    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert summary["manifest"]["run_id"] == "phase4-e2e"
    assert summary["manifest"]["dataset"]["split"] == "dev"
    assert summary["manifest"]["seed"] == 42
    assert len(summary["summaries"]) == 3
    # All three cases graded correctly by independent grader
    always = next(s for s in summary["summaries"] if s["strategy_id"] == "always_cheap")
    assert always["metrics"]["n_graded"] == 3
    assert always["metrics"]["accuracy"] == 1.0
    # ConfidenceThreshold: case c3 has confidence 0.4 < 0.7 so should abstain; c1,c2 accepted
    thr = next(s for s in summary["summaries"] if s["strategy_id"] == "confidence_threshold")
    assert thr["metrics"]["n_graded"] == 2  # only accepted cases graded? no - runner grades any case with final_answer not None
    # Check: final_answer is None when abstained, so not graded. c1 accepted (0.95>=0.7), c2 accepted? c2 has 0.90>=0.7, c3 has 0.4<0.7 so abstained -> no final answer -> not graded. So graded are c1,c2: both should be correct (answers are "Answer: 4","Answer: 42"), c3 not graded.
    assert thr["metrics"]["n_graded"] == 2
    assert thr["metrics"]["accuracy"] == 1.0
    assert "Caveats" in paths["report_md"].read_text(encoding="utf-8")
