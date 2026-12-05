"""Phase 10 evaluation-framework tests using fake Gemini clients only.

No live provider call is made: every Gemini-backed orchestrator is built
around an injected fake client. Mock and provider strategies are summarized
separately (per strategy / evidence source), never combined into one aggregate.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuroroute.challengers.registry import default_registry, trusted_evidence_projector
from neuroroute.controller.adaptive import AdaptivePolicy
from neuroroute.demo.providers import (
    GEMINI_MODEL_ID,
    UnavailableEscalationProvider,
    UnavailableRepairProvider,
    build_gemini_initial_provider,
)
from neuroroute.domain.enums import CalibrationStatus, ScoreType
from neuroroute.domain.models import Budget, CostEstimate, RateEstimate
from neuroroute.evaluation.cases import EvalCase, EvalDataset, load_dataset
from neuroroute.evaluation.runner import run_evaluation_async
from neuroroute.evaluation.strategies import (
    AlwaysCheapStrategy,
    FixedTrustedVerificationStrategy,
    ProviderAdaptiveStrategy,
    ProviderInitialOnlyStrategy,
    build_provider_evaluation_strategies,
)
from neuroroute.execution.challenge import ChallengeExecutor
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.fake import MockEscalationProvider, MockRepairProvider

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "evaluation" / "math_eval_v2_dev.json"
ZERO_BUDGET = Budget(max_usd=0.0, max_ms=30_000)
ZERO_ESTIMATE = CostEstimate(usd=0.0, latency_ms=10_000)


class FakeSdkError(Exception):
    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


Responder = Callable[[str], str]


class FakeModels:
    def __init__(
        self,
        *,
        responder: Responder | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.responder = responder or (lambda _contents: "Answer: 4")
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self, *, model: str, contents: str, config: dict[str, object]
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        text = self.responder(contents)
        return SimpleNamespace(
            text=text,
            candidates=[SimpleNamespace(finish_reason="STOP")],
            usage_metadata=SimpleNamespace(
                prompt_token_count=13,
                candidates_token_count=5,
                thoughts_token_count=None,
            ),
            prompt_feedback=None,
        )


class FakeClient:
    def __init__(
        self,
        *,
        responder: Responder | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.models = FakeModels(responder=responder, error=error)
        self.aio = SimpleNamespace(models=self.models)


def gemini_orchestrator(client: FakeClient) -> ExecutionOrchestrator:
    return ExecutionOrchestrator(
        initial=build_gemini_initial_provider(client=client),
        repair=UnavailableRepairProvider(),
        escalation=UnavailableEscalationProvider(),
        timeout_s=25.0,
    )


def heuristic(rate: float = 0.9) -> RateEstimate:
    return RateEstimate(
        success_rate=rate,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=None,
        note="phase10 test fixture; uncalibrated",
    )


def load_phase10_dataset() -> EvalDataset:
    return load_dataset(FIXTURE)


def case_by_id(dataset: EvalDataset, case_id: str) -> EvalCase:
    return next(case for case in dataset.cases if case.case_id == case_id)


def run_strategy(strategy: Any, case: EvalCase):
    return asyncio.run(
        strategy.run_case(
            case=case,
            budget=ZERO_BUDGET,
            estimate=ZERO_ESTIMATE,
            episode_id=f"phase10:{strategy.spec.strategy_id}:{case.case_id}",
        )
    )


# ---------------------------------------------------------------------------
# Benchmark quality
# ---------------------------------------------------------------------------


def test_phase10_benchmark_is_versioned_and_covers_required_categories() -> None:
    dataset = load_phase10_dataset()

    assert dataset.dataset_id == "math_eval_phase10"
    assert dataset.version == "v2"
    assert dataset.split == "dev"
    assert len(dataset.cases) >= 20

    categories = {str((case.metadata or {}).get("category")) for case in dataset.cases}
    assert any("fraction" in category for category in categories)
    assert any("decimal" in category for category in categories)
    assert any("negative" in category for category in categories)
    assert any("parentheses" in category for category in categories)
    assert any("unsupported" in category for category in categories)
    assert any("ambiguous" in category or "undefined" in category for category in categories)

    supported = [
        case for case in dataset.cases if (case.metadata or {}).get("supported_domain") is True
    ]
    unsupported = [
        case for case in dataset.cases if (case.metadata or {}).get("supported_domain") is False
    ]
    assert len(supported) >= 12
    assert len(unsupported) >= 4


def test_benchmark_gold_answers_are_not_in_provider_prompts() -> None:
    dataset = load_phase10_dataset()
    client = FakeClient(responder=lambda _contents: "Answer: 0")
    strategy = ProviderInitialOnlyStrategy(
        gemini_orchestrator(client),
        evidence_source="gemini_provider",
        declared_provider_identity="gemini",
        declared_model_identity=GEMINI_MODEL_ID,
    )
    case = case_by_id(dataset, "p10-math-007")  # What is 0.1 + 0.2? gold 0.3
    run_strategy(strategy, case)

    contents = str(client.models.calls[0]["contents"])
    assert "0.1 + 0.2" in contents
    assert "Answer: 0.3" not in contents
    assert client.models.calls[0]["model"] == GEMINI_MODEL_ID


# ---------------------------------------------------------------------------
# Fixed trusted verification strategy
# ---------------------------------------------------------------------------


def test_fixed_trusted_verification_accepts_exact_correct_answer() -> None:
    dataset = load_phase10_dataset()
    client = FakeClient(responder=lambda _c: "Answer: 0.3")
    strategy = FixedTrustedVerificationStrategy(
        gemini_orchestrator(client),
        evidence_source="gemini_provider",
        declared_provider_identity="gemini",
        declared_model_identity=GEMINI_MODEL_ID,
    )

    result = run_strategy(strategy, case_by_id(dataset, "p10-math-007"))

    assert result.final_answer == "Answer: 0.3"
    assert result.verification_status == "pass"
    assert result.verification_authoritative is True
    assert result.verification_trust_level == "trusted_exact"
    assert result.checker_id == "exact_expected_benchmark"
    assert result.challenge_count == 1
    assert result.tokens_in == 13
    assert result.tokens_out == 5
    assert result.model_id == GEMINI_MODEL_ID
    assert result.provider_id == "gemini"
    assert result.cost_usd == 0.0
    assert result.estimate_usd == 0.0
    assert result.estimate_latency_ms == 10_000
    assert result.latency_ms is not None
    assert result.budget_reconciled is True
    assert result.incomplete is False


def test_fixed_trusted_verification_abstains_on_contradiction_and_unsupported_candidate() -> None:
    dataset = load_phase10_dataset()
    case = case_by_id(dataset, "p10-math-007")

    wrong = FixedTrustedVerificationStrategy(
        gemini_orchestrator(FakeClient(responder=lambda _c: "Answer: 0.4")),
        evidence_source="gemini_provider",
        declared_provider_identity="gemini",
        declared_model_identity=GEMINI_MODEL_ID,
    )
    wrong_result = run_strategy(wrong, case)
    assert wrong_result.final_answer is None
    assert wrong_result.abstained is True
    assert wrong_result.verification_status == "fail"
    assert wrong_result.verification_authoritative is True

    unsupported = FixedTrustedVerificationStrategy(
        gemini_orchestrator(FakeClient(responder=lambda _c: "Answer: sqrt(9)/10")),
        evidence_source="gemini_provider",
        declared_provider_identity="gemini",
        declared_model_identity=GEMINI_MODEL_ID,
    )
    unsupported_result = run_strategy(unsupported, case)
    assert unsupported_result.final_answer is None
    assert unsupported_result.verification_status == "inconclusive"
    assert unsupported_result.verification_authoritative is False


def test_fixed_trusted_verification_ambiguous_candidate_is_inconclusive() -> None:
    dataset = load_phase10_dataset()
    strategy = FixedTrustedVerificationStrategy(
        gemini_orchestrator(FakeClient(responder=lambda _c: "Answer: 0.3\n\\boxed{0.4}")),
        evidence_source="gemini_provider",
        declared_provider_identity="gemini",
        declared_model_identity=GEMINI_MODEL_ID,
    )
    result = run_strategy(strategy, case_by_id(dataset, "p10-math-007"))
    assert result.verification_status == "inconclusive"
    assert result.final_answer is None


def test_provider_failure_is_recorded_without_mock_fallback() -> None:
    dataset = load_phase10_dataset()
    client = FakeClient(error=FakeSdkError("raw secret", code=429, status="RESOURCE_EXHAUSTED"))
    strategy = FixedTrustedVerificationStrategy(
        gemini_orchestrator(client),
        evidence_source="gemini_provider",
        declared_provider_identity="gemini",
        declared_model_identity=GEMINI_MODEL_ID,
    )

    result = run_strategy(strategy, case_by_id(dataset, "p10-math-001"))

    assert result.final_answer is None
    assert result.incomplete is True
    assert result.verification_status is None
    assert result.provider_failure_code == "provider_rate_limit"
    assert result.provider_failure_kind == "rate_limit"
    assert "raw secret" not in str(result.to_dict())


# ---------------------------------------------------------------------------
# Runner integration with fake Gemini clients (offline)
# ---------------------------------------------------------------------------


def responder_by_query(contents: str) -> str:
    if "2 + 2" in contents:
        return "Answer: 4"
    if "5 - 8" in contents:
        return "Answer: 3"  # deliberately wrong
    if "1 / 3" in contents:
        return "Answer: 1/3"
    return "Answer: 0"


def subset_dataset() -> EvalDataset:
    full = load_phase10_dataset()
    wanted = {"p10-math-001", "p10-math-003", "p10-math-005"}
    cases = tuple(case for case in full.cases if case.case_id in wanted)
    return EvalDataset(
        dataset_id=full.dataset_id,
        version=full.version,
        split=full.split,
        cases=cases,
    )


def test_runner_keeps_provider_strategies_separate_and_records_verification() -> None:
    dataset = subset_dataset()
    initial_client = FakeClient(responder=responder_by_query)
    fixed_client = FakeClient(responder=responder_by_query)
    adaptive_client = FakeClient(responder=responder_by_query)

    adaptive_orchestrator = gemini_orchestrator(adaptive_client)
    coordinator = AdaptiveEpisodeCoordinator(
        orchestrator=adaptive_orchestrator,
        executor=ChallengeExecutor(timeout_s=1.0, projector=trusted_evidence_projector()),
        registry=default_registry(trusted_exact_math=True),
        policy=AdaptivePolicy(),
    )
    strategies = build_provider_evaluation_strategies(
        orchestrator=gemini_orchestrator(initial_client),
        coordinator=coordinator,
        accept_rate=heuristic(0.9),
        evidence_source="gemini_provider",
        declared_provider_identity="gemini",
        declared_model_identity=GEMINI_MODEL_ID,
    )
    # The factory shares one orchestrator for initial-only + fixed; replace the
    # fixed strategy's orchestrator client by rebuilding with its own fake.
    strategies[FixedTrustedVerificationStrategy.spec.strategy_id] = (
        FixedTrustedVerificationStrategy(
            gemini_orchestrator(fixed_client),
            evidence_source="gemini_provider",
            declared_provider_identity="gemini",
            declared_model_identity=GEMINI_MODEL_ID,
        )
    )
    ordered = [
        strategies[ProviderInitialOnlyStrategy.spec.strategy_id],
        strategies[FixedTrustedVerificationStrategy.spec.strategy_id],
        strategies[ProviderAdaptiveStrategy.spec.strategy_id],
    ]

    result = asyncio.run(
        run_evaluation_async(
            run_id="phase10-offline-test",
            dataset=dataset,
            strategies=ordered,
            budget=ZERO_BUDGET,
            estimate=ZERO_ESTIMATE,
            seed=7,
            purpose="evaluation",
            counterfactual_strategy_id=ProviderInitialOnlyStrategy.spec.strategy_id,
        )
    )

    summaries = {summary.strategy_id: summary for summary in result.summaries}
    assert set(summaries) == {
        ProviderInitialOnlyStrategy.spec.strategy_id,
        FixedTrustedVerificationStrategy.spec.strategy_id,
        ProviderAdaptiveStrategy.spec.strategy_id,
    }

    initial = summaries[ProviderInitialOnlyStrategy.spec.strategy_id].metrics
    assert initial.verification_coverage == 0.0
    assert initial.n_graded == 3
    assert initial.n_correct == 2
    assert initial.accuracy == pytest.approx(2 / 3)

    fixed = summaries[FixedTrustedVerificationStrategy.spec.strategy_id].metrics
    assert fixed.n_verification_pass == 2
    assert fixed.n_verification_fail == 1
    assert fixed.n_verification_authoritative_pass == 2
    assert fixed.n_verification_authoritative_fail == 1
    assert fixed.verification_coverage == 1.0
    assert fixed.authoritative_verification_rate == 1.0
    assert fixed.n_graded == 2
    assert fixed.accuracy == 1.0
    assert fixed.cost_per_query == 0.0
    assert fixed.cost_per_correct == 0.0
    assert fixed.latency_p50_ms is not None

    adaptive = summaries[ProviderAdaptiveStrategy.spec.strategy_id].metrics
    assert adaptive.n_verification_authoritative_pass == 2
    assert adaptive.n_verification_authoritative_fail == 1
    assert adaptive.accuracy == 1.0

    assert result.manifest.dataset_version == "v2"
    assert result.manifest.dataset_checksum
    for record in result.case_results:
        assert record.provider_id == "gemini"
        assert record.model_id == GEMINI_MODEL_ID
        assert record.tokens_in == 13
        assert record.tokens_out == 5
        assert record.estimate_usd == 0.0
        if record.strategy_id == ProviderAdaptiveStrategy.spec.strategy_id:
            # Initial estimate (10s) plus the configured local checker estimate.
            assert record.estimate_latency_ms >= 10_000
        else:
            assert record.estimate_latency_ms == 10_000


def test_mock_baseline_remains_separate_from_provider_run() -> None:
    dataset = subset_dataset()

    mock_initial = AlwaysCheapStrategy(
        ExecutionOrchestrator(
            initial=_MappingInitial({"What is 2 + 2?": "Answer: 4"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        ),
        evidence_source="deterministic_mock",
    )
    result = asyncio.run(
        run_evaluation_async(
            run_id="phase10-mock-test",
            dataset=dataset,
            strategies=[mock_initial],
            budget=Budget(max_usd=0.01, max_ms=10_000),
            estimate=CostEstimate(usd=0.0005, latency_ms=50),
            seed=7,
            purpose="evaluation",
            counterfactual_strategy_id=None,
        )
    )

    assert result.summaries[0].strategy_id == AlwaysCheapStrategy.spec.strategy_id
    assert result.case_results[0].evidence_source == "deterministic_mock"
    assert result.case_results[0].provider_id is None


class _MappingInitial:
    """Deterministic mock initial provider for the separation check."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    async def generate(self, request: Any) -> Any:
        from neuroroute.domain.enums import AnswerStage, FinishReason
        from neuroroute.domain.models import ModelRef
        from neuroroute.providers.base import Completion

        text = "Answer: 0"
        for query, mapped in self.mapping.items():
            if query in request.query:
                text = mapped
                break
        return Completion(
            text=text,
            model=ModelRef(name="mock-phase10", tier=request.task_type and _mock_tier()),
            stage=AnswerStage.INITIAL,
            tokens_in=1,
            tokens_out=1,
            latency_ms=1,
            cost_usd=0.0005,
            finish_reason=FinishReason.STOP,
        )


def _mock_tier():
    from neuroroute.domain.enums import ModelTier

    return ModelTier.BASE
