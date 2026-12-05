from __future__ import annotations

import asyncio

import pytest

from neuroroute.controller.adaptive import AdaptivePolicy
from neuroroute.challengers.registry import ChallengeAvailability, ChallengerRegistry, RegisteredChallenger, default_registry
from neuroroute.domain.enums import CalibrationStatus, ScoreType, TaskType
from neuroroute.domain.models import Budget, CostEstimate, RateEstimate
from neuroroute.errors import ValidationError
from neuroroute.evaluation.cases import EvalCase, EvalDataset
from neuroroute.evaluation.runner import run_evaluation_async
from neuroroute.evaluation.strategies import (
    AlwaysCheapStrategy,
    ConfidenceThresholdConfig,
    ConfidenceThresholdStrategy,
    NeuroRouteXAdaptiveConfig,
    NeuroRouteXAdaptiveStrategy,
    StrategyCaseResult,
    StrategySpec,
)
from neuroroute.execution.challenge import ChallengeExecutor
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.base import Completion, InitialAnswerRequest
from neuroroute.providers.fake import MockEscalationProvider, MockRepairProvider


class FixedInitialProvider:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        from neuroroute.domain.enums import AnswerStage, FinishReason, ModelTier
        from neuroroute.domain.models import ModelRef

        return Completion(
            text=self.mapping.get(request.query, "0"),
            model=ModelRef(name="mock-base-1", tier=ModelTier.BASE),
            stage=AnswerStage.INITIAL,
            tokens_in=1,
            tokens_out=1,
            latency_ms=10,
            cost_usd=0.01,
            finish_reason=FinishReason.STOP,
        )


class AlwaysCheapFixed:
    spec = StrategySpec("always_cheap", "v1", "baseline")

    def __init__(self, mapping: dict[str, str]):
        self._orch = ExecutionOrchestrator(
            initial=FixedInitialProvider(mapping),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )

    def config_snapshot(self) -> dict[str, object]:
        return {
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "description": self.spec.description,
            "evidence_source": "simulated_fixture_output",
            "declared_model_identity": {"status": "unavailable", "reason": "test"},
            "declared_provider_identity": {"status": "unavailable", "reason": "test"},
        }

    async def run_case(self, *, case, budget, estimate, episode_id):
        from neuroroute.controller.budget import BudgetState

        res = await self._orch.generate_initial(
            InitialAnswerRequest(query=case.query, task_type=case.task_type),
            state=BudgetState(budget=budget),
            estimate=estimate,
        )
        answer = None if res.completion is None else res.completion.text
        return StrategyCaseResult(
            case_id=case.case_id,
            strategy_id=self.spec.strategy_id,
            strategy_version=self.spec.version,
            task_type=case.task_type,
            final_answer=answer,
            correct=None,
            cost_usd=None if res.actual is None else float(res.actual.usd),
            latency_ms=None if res.actual is None else int(res.actual.latency_ms),
            intervention=False,
            intervention_kind=None,
            counterfactual_correct=None,
            budget_adherent=res.budget.reservations == () and res.status.value != "cost_overspend",
            budget_violation=res.status.value == "cost_overspend",
            open_reservation_ids=tuple(r.reservation_id for r in res.budget.reservations),
            status=res.status.value,
            confidence_source=None,
            confidence_score_type=None,
            confidence_calibration_status=None,
            confidence_value=None,
            evidence_source="simulated_fixture_output",
            model_id=None if res.completion is None else res.completion.model.name,
            provider_id="deterministic-mock",
            missing=False,
            notes=(),
            provenance={"episode_id": episode_id},
        )


def dataset() -> EvalDataset:
    return EvalDataset(
        dataset_id="ds",
        version="v1",
        split="dev",
        cases=(
            EvalCase("c1", TaskType.MATH, "What is 2 + 2?", "4", 0.9),
            EvalCase("c2", TaskType.MATH, "What is 6 * 7?", "42", 0.2),
        ),
    )


def test_runner_executes_identical_cases_in_order_and_grades_independently() -> None:
    ds = dataset()
    always = AlwaysCheapFixed({"What is 2 + 2?": "4", "What is 6 * 7?": "41"})
    threshold = AlwaysCheapFixed({"What is 2 + 2?": "4", "What is 6 * 7?": "41"})
    threshold.spec = StrategySpec("confidence_threshold", "v1", "threshold")  # type: ignore[misc]

    result = asyncio.run(
        run_evaluation_async(
            run_id="run-1",
            dataset=ds,
            strategies=[always, threshold],
            budget=Budget(max_usd=1.0, max_ms=5000),
            estimate=CostEstimate(usd=0.05, latency_ms=100),
            seed=123,
            clock=lambda: "2026-01-01T00:00:00+00:00",
            config={"note": "test"},
            purpose="evaluation",
        )
    )

    assert result.manifest.run_id == "run-1"
    assert result.manifest.started_at == "2026-01-01T00:00:00+00:00"
    assert result.manifest.seed == 123
    assert result.manifest.dataset_split == "dev"
    assert result.manifest.dataset_checksum == ds.checksum
    assert [r.case_id for r in result.case_results] == ["c1", "c1", "c2", "c2"]
    # Independent grading: c2 answer 41 is wrong despite no challenger involvement.
    c2_always = [r for r in result.case_results if r.case_id == "c2" and r.strategy_id == "always_cheap"][0]
    assert c2_always.correct is False
    assert result.summaries[0].metrics.accuracy == 0.5


def test_runner_reports_missing_counterfactuals() -> None:
    ds = dataset()

    class MissingCounterfactual:
        spec = StrategySpec("always_cheap", "v1", "baseline")

        def config_snapshot(self) -> dict[str, object]:
            return {
                "strategy_id": self.spec.strategy_id,
                "strategy_version": self.spec.version,
                "description": self.spec.description,
                "evidence_source": "simulated_fixture_output",
                "declared_model_identity": {"status": "unavailable", "reason": "test"},
                "declared_provider_identity": {"status": "unavailable", "reason": "test"},
            }

        async def run_case(self, *, case, budget, estimate, episode_id):
            return StrategyCaseResult(
                case_id=case.case_id, strategy_id=self.spec.strategy_id, strategy_version="v1",
                task_type=case.task_type, final_answer=None, correct=None, cost_usd=None, latency_ms=None,
                intervention=False, intervention_kind=None, counterfactual_correct=None,
                budget_adherent=False, budget_violation=False, open_reservation_ids=(), status="missing",
                confidence_source=None, confidence_score_type=None, confidence_calibration_status=None,
                confidence_value=None, evidence_source="simulated_fixture_output", model_id=None,
                provider_id=None, missing=True, notes=("boom",), provenance={},
            )

    class Other:
        spec = StrategySpec("other", "v1", "other")

        def config_snapshot(self) -> dict[str, object]:
            return {
                "strategy_id": self.spec.strategy_id,
                "strategy_version": self.spec.version,
                "description": self.spec.description,
                "evidence_source": "simulated_fixture_output",
                "declared_model_identity": {"status": "unavailable", "reason": "test"},
                "declared_provider_identity": {"status": "unavailable", "reason": "test"},
            }

        async def run_case(self, *, case, budget, estimate, episode_id):
            return StrategyCaseResult(
                case_id=case.case_id, strategy_id=self.spec.strategy_id, strategy_version="v1",
                task_type=case.task_type, final_answer="4" if case.case_id == "c1" else "42",
                correct=None, cost_usd=0.01, latency_ms=10, intervention=False, intervention_kind=None,
                counterfactual_correct=None, budget_adherent=True, budget_violation=False,
                open_reservation_ids=(), status="ok", confidence_source=None, confidence_score_type=None,
                confidence_calibration_status=None, confidence_value=None,
                evidence_source="simulated_fixture_output", model_id="mock", provider_id="mock",
                missing=False, notes=(), provenance={},
            )

    result = asyncio.run(
        run_evaluation_async(
            run_id="run-2",
            dataset=ds,
            strategies=[MissingCounterfactual(), Other()],
            budget=Budget(max_usd=1.0, max_ms=5000),
            estimate=CostEstimate(usd=0.05, latency_ms=100),
            seed=0,
            clock=lambda: "2026-01-01T00:00:00+00:00",
            purpose="evaluation",
        )
    )
    assert result.paired_comparisons_complete is False
    assert result.missing_comparisons
    assert result.summaries[0].n_missing_records == 2


class SpyStrategy:
    spec = StrategySpec("spy", "v1", "spy")

    def __init__(self) -> None:
        self.calls = 0

    def config_snapshot(self) -> dict[str, object]:
        return {
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "description": self.spec.description,
            "evidence_source": "simulated_fixture_output",
            "declared_model_identity": {"status": "unavailable", "reason": "test"},
            "declared_provider_identity": {"status": "unavailable", "reason": "test"},
        }

    async def run_case(self, *, case, budget, estimate, episode_id):
        self.calls += 1
        return StrategyCaseResult(
            case_id=case.case_id,
            strategy_id=self.spec.strategy_id,
            strategy_version=self.spec.version,
            task_type=case.task_type,
            final_answer="4" if "2 + 2" in case.query else "42",
            correct=None,
            cost_usd=0.01,
            latency_ms=10,
            intervention=False,
            intervention_kind=None,
            counterfactual_correct=None,
            budget_adherent=True,
            budget_violation=False,
            open_reservation_ids=(),
            status="ok",
            confidence_source=None,
            confidence_score_type=None,
            confidence_calibration_status=None,
            confidence_value=None,
            evidence_source="simulated_fixture_output",
            model_id="mock",
            provider_id="mock",
            missing=False,
            notes=(),
            provenance={},
        )


def eval_dataset() -> EvalDataset:
    return EvalDataset(
        dataset_id="ds",
        version="v1",
        split="eval",
        cases=(
            EvalCase("c1", TaskType.MATH, "What is 2 + 2?", "4", 0.9),
            EvalCase("c2", TaskType.MATH, "What is 6 * 7?", "42", 0.2),
        ),
    )


def test_eval_split_evaluation_run_succeeds() -> None:
    ds = eval_dataset()
    result = asyncio.run(
        run_evaluation_async(
            run_id="eval-run",
            dataset=ds,
            strategies=[SpyStrategy()],
            budget=Budget(max_usd=1.0, max_ms=5000),
            estimate=CostEstimate(usd=0.05, latency_ms=100),
            seed=1,
            clock=lambda: "2026-01-01T00:00:00+00:00",
            purpose="evaluation",
            counterfactual_strategy_id="spy",
        )
    )
    assert result.manifest.dataset_split == "eval"
    assert result.manifest.config["purpose"] == "evaluation"
    assert result.summaries[0].n_records == 2


def test_eval_split_tuning_is_rejected_before_strategy_execution() -> None:
    ds = eval_dataset()
    spy = SpyStrategy()
    with pytest.raises(ValidationError, match="evaluation split may not be used"):
        asyncio.run(
            run_evaluation_async(
                run_id="tune-run",
                dataset=ds,
                strategies=[spy],
                budget=Budget(max_usd=1.0, max_ms=5000),
                estimate=CostEstimate(usd=0.05, latency_ms=100),
                purpose="tuning",
            )
        )
    assert spy.calls == 0


def test_dev_split_tuning_request_succeeds() -> None:
    ds = dataset()  # dev split
    result = asyncio.run(
        run_evaluation_async(
            run_id="dev-tune",
            dataset=ds,
            strategies=[SpyStrategy()],
            budget=Budget(max_usd=1.0, max_ms=5000),
            estimate=CostEstimate(usd=0.05, latency_ms=100),
            purpose="tuning",
            counterfactual_strategy_id="spy",
        )
    )
    assert result.manifest.dataset_split == "dev"
    assert result.manifest.config["purpose"] == "tuning"


def test_ambiguous_or_removed_tuning_flags_are_rejected() -> None:
    ds = dataset()
    with pytest.raises(ValidationError, match="allow_eval_split_tuning was removed"):
        asyncio.run(
            run_evaluation_async(
                run_id="bad",
                dataset=ds,
                strategies=[SpyStrategy()],
                budget=Budget(max_usd=1.0, max_ms=5000),
                estimate=CostEstimate(usd=0.05, latency_ms=100),
                allow_eval_split_tuning=True,
                purpose="evaluation",
            )
        )
    with pytest.raises(ValidationError, match="allow_eval_split_tuning was removed"):
        asyncio.run(
            run_evaluation_async(
                run_id="bad",
                dataset=ds,
                strategies=[SpyStrategy()],
                budget=Budget(max_usd=1.0, max_ms=5000),
                estimate=CostEstimate(usd=0.05, latency_ms=100),
                allow_eval_split_tuning=False,
                purpose="evaluation",
            )
        )
    with pytest.raises(ValidationError, match="purpose must be 'evaluation' or 'tuning'"):
        asyncio.run(
            run_evaluation_async(
                run_id="bad",
                dataset=ds,
                strategies=[SpyStrategy()],
                budget=Budget(max_usd=1.0, max_ms=5000),
                estimate=CostEstimate(usd=0.05, latency_ms=100),
                purpose="maybe",
            )
        )


def test_omitting_purpose_raises_before_strategy_execution() -> None:
    ds = dataset()
    spy = SpyStrategy()
    with pytest.raises(TypeError, match="purpose"):
        asyncio.run(
            run_evaluation_async(  # type: ignore[call-arg]
                run_id="missing-purpose",
                dataset=ds,
                strategies=[spy],
                budget=Budget(max_usd=1.0, max_ms=5000),
                estimate=CostEstimate(usd=0.05, latency_ms=100),
            )
        )
    assert spy.calls == 0


def test_reserved_config_purpose_cannot_misrepresent_tuning_run() -> None:
    ds = eval_dataset()
    spy = SpyStrategy()
    with pytest.raises(ValidationError, match="reserved runner keys: purpose"):
        asyncio.run(
            run_evaluation_async(
                run_id="bad",
                dataset=ds,
                strategies=[spy],
                budget=Budget(max_usd=1.0, max_ms=5000),
                estimate=CostEstimate(usd=0.05, latency_ms=100),
                purpose="tuning",
                counterfactual_strategy_id="spy",
                config={"purpose": "evaluation"},
            )
        )
    assert spy.calls == 0


def test_manifest_records_actual_accepted_purpose() -> None:
    ds = dataset()
    result = asyncio.run(
        run_evaluation_async(
            run_id="dev-tune-manifest",
            dataset=ds,
            strategies=[SpyStrategy()],
            budget=Budget(max_usd=1.0, max_ms=5000),
            estimate=CostEstimate(usd=0.05, latency_ms=100),
            purpose="tuning",
            counterfactual_strategy_id="spy",
            config={"note": "ok"},
        )
    )
    assert result.manifest.config["purpose"] == "tuning"
    assert result.manifest.config["note"] == "ok"


def _ds() -> EvalDataset:
    return dataset()


def _budget() -> Budget:
    return Budget(max_usd=1.0, max_ms=5000)


def _estimate() -> CostEstimate:
    return CostEstimate(usd=0.05, latency_ms=100)


def test_missing_strategy_snapshot_rejected_before_execution() -> None:
    class NoSnapshot:
        spec = StrategySpec("no_snapshot", "v1", "missing snapshot")

        def __init__(self) -> None:
            self.calls = 0

        async def run_case(self, *, case, budget, estimate, episode_id):
            self.calls += 1
            return StrategyCaseResult(
                case_id=case.case_id, strategy_id=self.spec.strategy_id, strategy_version="v1",
                task_type=case.task_type, final_answer="4", correct=None, cost_usd=0.01, latency_ms=10,
                intervention=False, intervention_kind=None, counterfactual_correct=None,
                budget_adherent=True, budget_violation=False, open_reservation_ids=(), status="ok",
                confidence_source=None, confidence_score_type=None, confidence_calibration_status=None,
                confidence_value=None, evidence_source="simulated_fixture_output", model_id="m",
                provider_id="p", missing=False, notes=(), provenance={},
            )

    strat = NoSnapshot()
    with pytest.raises(ValidationError, match="missing required config_snapshot"):
        asyncio.run(
            run_evaluation_async(
                run_id="r",
                dataset=_ds(),
                strategies=[strat],
                budget=_budget(),
                estimate=_estimate(),
                purpose="evaluation",
                counterfactual_strategy_id="no_snapshot",
            )
        )
    assert strat.calls == 0


def test_non_json_safe_snapshot_rejected() -> None:
    class BadSnapshot:
        spec = StrategySpec("bad", "v1", "bad")

        def config_snapshot(self):
            return {
                "strategy_id": "bad",
                "strategy_version": "v1",
                "description": "bad",
                "evidence_source": "simulated_fixture_output",
                "declared_model_identity": {"status": "unavailable", "reason": "x"},
                "declared_provider_identity": {"status": "unavailable", "reason": "x"},
                "bad": {1, 2, 3},
            }

        async def run_case(self, *, case, budget, estimate, episode_id):
            raise AssertionError("should not execute")

    with pytest.raises(ValidationError, match="not JSON-safe"):
        asyncio.run(
            run_evaluation_async(
                run_id="r",
                dataset=_ds(),
                strategies=[BadSnapshot()],
                budget=_budget(),
                estimate=_estimate(),
                purpose="evaluation",
                counterfactual_strategy_id="bad",
            )
        )


def test_duplicate_strategy_ids_rejected() -> None:
    s1 = SpyStrategy()
    s2 = SpyStrategy()
    with pytest.raises(ValidationError, match="duplicate strategy_id"):
        asyncio.run(
            run_evaluation_async(
                run_id="r",
                dataset=_ds(),
                strategies=[s1, s2],
                budget=_budget(),
                estimate=_estimate(),
                purpose="evaluation",
                counterfactual_strategy_id="spy",
            )
        )
    assert s1.calls == 0
    assert s2.calls == 0


def _run_config_hash(*, strategies, config=None) -> str:
    res = asyncio.run(
        run_evaluation_async(
            run_id="r",
            dataset=_ds(),
            strategies=strategies,
            budget=_budget(),
            estimate=_estimate(),
            seed=7,
            clock=lambda: "2026-01-01T00:00:00+00:00",
            config=config,
            purpose="evaluation",
            counterfactual_strategy_id=strategies[0].spec.strategy_id,
        )
    )
    return res.manifest.config_checksum


def test_different_confidence_thresholds_produce_different_checksums() -> None:
    def strat(threshold: float) -> ConfidenceThresholdStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        return ConfidenceThresholdStrategy(orch, ConfidenceThresholdConfig(threshold=threshold))

    h1 = _run_config_hash(strategies=[strat(0.7)])
    h2 = _run_config_hash(strategies=[strat(0.8)])
    assert h1 != h2


def test_different_adaptive_policy_settings_produce_different_checksums() -> None:
    def strat(policy: AdaptivePolicy) -> NeuroRouteXAdaptiveStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        coord = AdaptiveEpisodeCoordinator(
            orchestrator=orch,
            executor=ChallengeExecutor(),
            policy=policy,
        )
        return NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=0.5,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                )
            ),
        )

    h1 = _run_config_hash(strategies=[strat(AdaptivePolicy(tau_gain=0.05))])
    h2 = _run_config_hash(strategies=[strat(AdaptivePolicy(tau_gain=0.1))])
    assert h1 != h2


def test_different_accept_rate_estimates_produce_different_checksums() -> None:
    def strat(rate: float) -> NeuroRouteXAdaptiveStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        coord = AdaptiveEpisodeCoordinator(orchestrator=orch, executor=ChallengeExecutor())
        return NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=rate,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                )
            ),
        )

    h1 = _run_config_hash(strategies=[strat(0.5)])
    h2 = _run_config_hash(strategies=[strat(0.6)])
    assert h1 != h2


def test_different_executor_and_challenger_settings_produce_different_checksums() -> None:
    def strat_executor(timeout_s: float) -> NeuroRouteXAdaptiveStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        coord = AdaptiveEpisodeCoordinator(
            orchestrator=orch,
            executor=ChallengeExecutor(timeout_s=timeout_s),
        )
        return NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=0.5,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                )
            ),
        )

    h1 = _run_config_hash(strategies=[strat_executor(1.0)])
    h2 = _run_config_hash(strategies=[strat_executor(2.0)])
    assert h1 != h2

    # Challenger/registry planning setting change
    base = default_registry()
    offers = []
    for tt in TaskType:
        for offer in base.offers_for(tt):
            if offer.challenger == "math_benchmark":
                from neuroroute.challengers.registry import ChallengeOffer
                offers.append(
                    ChallengeOffer(
                        challenger=offer.challenger,
                        challenger_version=offer.challenger_version,
                        task_type=offer.task_type,
                        availability=offer.availability,
                        availability_reason=offer.availability_reason,
                        planning_cost=CostEstimate(usd=0.0, latency_ms=99),
                        planning_estimate_version=offer.planning_estimate_version,
                        cost_basis=offer.cost_basis,
                        latency_basis=offer.latency_basis,
                        p_pass_given_correct=offer.p_pass_given_correct,
                        p_fail_given_wrong=offer.p_fail_given_wrong,
                    )
                )
            else:
                offers.append(offer)
    # rebuild registry
    reg_entries = []
    for offer in offers:
        # find original challenger
        for e in base.entries:
            if e.offer.identity == offer.identity:
                reg_entries.append(RegisteredChallenger(offer=offer, challenger=e.challenger))
                break
    custom_registry = ChallengerRegistry(tuple(reg_entries))

    def strat_registry(reg: ChallengerRegistry) -> NeuroRouteXAdaptiveStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        coord = AdaptiveEpisodeCoordinator(orchestrator=orch, executor=ChallengeExecutor(), registry=reg)
        return NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=0.5,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                )
            ),
        )

    h3 = _run_config_hash(strategies=[strat_registry(default_registry())])
    h4 = _run_config_hash(strategies=[strat_registry(custom_registry)])
    assert h3 != h4


def test_identical_configurations_produce_identical_checksums() -> None:
    def make():
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        return ConfidenceThresholdStrategy(orch, ConfidenceThresholdConfig(threshold=0.7))

    h1 = _run_config_hash(strategies=[make()])
    h2 = _run_config_hash(strategies=[make()])
    assert h1 == h2


def test_caller_config_cannot_override_strategy_configs() -> None:
    with pytest.raises(ValidationError, match="strategy_configs"):
        asyncio.run(
            run_evaluation_async(
                run_id="r",
                dataset=_ds(),
                strategies=[SpyStrategy()],
                budget=_budget(),
                estimate=_estimate(),
                purpose="evaluation",
                counterfactual_strategy_id="spy",
                config={"strategy_configs": {}},
            )
        )


def test_manifest_and_report_contain_effective_strategy_configurations() -> None:
    from neuroroute.evaluation.report import build_report_markdown, build_summary_dict

    ds = _ds()
    orch = ExecutionOrchestrator(
        initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
    )
    strat = ConfidenceThresholdStrategy(orch, ConfidenceThresholdConfig(threshold=0.65))
    result = asyncio.run(
        run_evaluation_async(
            run_id="cfg-report",
            dataset=ds,
            strategies=[strat],
            budget=_budget(),
            estimate=_estimate(),
            purpose="evaluation",
            counterfactual_strategy_id="confidence_threshold",
            seed=1,
            clock=lambda: "2026-01-01T00:00:00+00:00",
        )
    )
    manifest = result.manifest.to_dict()
    strat_row = manifest["strategies"][0]
    assert strat_row["config_status"] == "captured"
    assert strat_row["config"]["threshold"] == 0.65
    assert strat_row["config"]["below_threshold_action"] == "abstain"
    assert manifest["config"]["strategy_configs"]["confidence_threshold"]["threshold"] == 0.65

    summary = build_summary_dict(result)
    assert "runtime_observed_identities" in summary
    assert summary["manifest"]["strategies"][0]["config"]["threshold"] == 0.65

    report = build_report_markdown(result)
    assert "## Strategy configurations" in report
    assert "Declared model identity" in report
    assert "Runtime-observed model identity" in report
    assert '"threshold": 0.65' in report
    assert "Configuration/provenance manifests support experiment identification" in report


def test_secrets_and_runtime_objects_are_never_included() -> None:
    class SecretSnapshot:
        spec = StrategySpec("secret", "v1", "secret")

        def config_snapshot(self):
            return {
                "strategy_id": "secret",
                "strategy_version": "v1",
                "description": "secret",
                "evidence_source": "simulated_fixture_output",
                "declared_model_identity": {"status": "unavailable", "reason": "x"},
                "declared_provider_identity": {"status": "unavailable", "reason": "x"},
                "api_key": "should-not-leak",
            }

        async def run_case(self, *, case, budget, estimate, episode_id):
            raise AssertionError("should not execute")

    with pytest.raises(ValidationError, match="secret-like key"):
        asyncio.run(
            run_evaluation_async(
                run_id="r",
                dataset=_ds(),
                strategies=[SecretSnapshot()],
                budget=_budget(),
                estimate=_estimate(),
                purpose="evaluation",
                counterfactual_strategy_id="secret",
            )
        )

    class RuntimeObjectSnapshot:
        spec = StrategySpec("obj", "v1", "obj")

        def config_snapshot(self):
            return {
                "strategy_id": "obj",
                "strategy_version": "v1",
                "description": "obj",
                "evidence_source": "simulated_fixture_output",
                "declared_model_identity": {"status": "unavailable", "reason": "x"},
                "declared_provider_identity": {"status": "unavailable", "reason": "x"},
                "bad": object(),
            }

        async def run_case(self, *, case, budget, estimate, episode_id):
            raise AssertionError("should not execute")

    with pytest.raises(ValidationError, match="not JSON-safe"):
        asyncio.run(
            run_evaluation_async(
                run_id="r",
                dataset=_ds(),
                strategies=[RuntimeObjectSnapshot()],
                budget=_budget(),
                estimate=_estimate(),
                purpose="evaluation",
                counterfactual_strategy_id="obj",
            )
        )


def test_executor_timeout_changes_checksum_independently() -> None:
    def strat(timeout_s: float) -> NeuroRouteXAdaptiveStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        coord = AdaptiveEpisodeCoordinator(
            orchestrator=orch,
            executor=ChallengeExecutor(timeout_s=timeout_s, max_answer_chars=200000),
        )
        return NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=0.5,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                )
            ),
        )

    assert _run_config_hash(strategies=[strat(1.0)]) != _run_config_hash(strategies=[strat(2.0)])


def test_executor_max_answer_chars_changes_checksum_independently() -> None:
    def strat(max_answer_chars: int) -> NeuroRouteXAdaptiveStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )
        coord = AdaptiveEpisodeCoordinator(
            orchestrator=orch,
            executor=ChallengeExecutor(timeout_s=1.0, max_answer_chars=max_answer_chars),
        )
        return NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=0.5,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                )
            ),
        )

    assert _run_config_hash(strategies=[strat(200000)]) != _run_config_hash(strategies=[strat(1000)])


def test_initial_orchestrator_timeout_changes_checksum() -> None:
    def strat(timeout_s: float) -> ConfidenceThresholdStrategy:
        orch = ExecutionOrchestrator(
            initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
            timeout_s=timeout_s,
        )
        return ConfidenceThresholdStrategy(orch, ConfidenceThresholdConfig(threshold=0.7))

    assert _run_config_hash(strategies=[strat(30.0)]) != _run_config_hash(strategies=[strat(5.0)])


def test_manifest_strategy_config_matches_hashed_strategy_configs() -> None:
    ds = _ds()
    orch = ExecutionOrchestrator(
        initial=FixedInitialProvider({"What is 2 + 2?": "4", "What is 6 * 7?": "42"}),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
    )
    coord = AdaptiveEpisodeCoordinator(orchestrator=orch, executor=ChallengeExecutor())
    strategies = [
        AlwaysCheapStrategy(orch),
        ConfidenceThresholdStrategy(orch, ConfidenceThresholdConfig(threshold=0.6)),
        NeuroRouteXAdaptiveStrategy(
            coord,
            NeuroRouteXAdaptiveConfig(
                accept_rate=RateEstimate(
                    success_rate=0.5,
                    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
                    calibration_status=CalibrationStatus.NONE,
                )
            ),
        ),
    ]
    result = asyncio.run(
        run_evaluation_async(
            run_id="manifest-consistency",
            dataset=ds,
            strategies=strategies,
            budget=_budget(),
            estimate=_estimate(),
            purpose="evaluation",
            counterfactual_strategy_id="always_cheap",
            seed=1,
            clock=lambda: "2026-01-01T00:00:00+00:00",
        )
    )
    manifest = result.manifest.to_dict()
    strategy_configs = manifest["config"]["strategy_configs"]
    for row in manifest["strategies"]:
        sid = row["strategy_id"]
        assert row["config"] == strategy_configs[sid]


def test_runner_reports_graded_coverage_abstention_and_degraded() -> None:
    class AbstainDegradedStrategy:
        spec = StrategySpec("adaptive", "v1", "adaptive")

        def config_snapshot(self) -> dict[str, object]:
            return {
                "strategy_id": self.spec.strategy_id,
                "strategy_version": self.spec.version,
                "description": self.spec.description,
                "evidence_source": "simulated_fixture_output",
                "declared_model_identity": {"status": "unavailable", "reason": "test"},
                "declared_provider_identity": {"status": "unavailable", "reason": "test"},
            }

        async def run_case(self, *, case, budget, estimate, episode_id):
            if case.case_id == "c1":
                return StrategyCaseResult(
                    case_id=case.case_id, strategy_id=self.spec.strategy_id, strategy_version="v1",
                    task_type=case.task_type, final_answer="4", correct=None, cost_usd=0.0, latency_ms=5,
                    intervention=True, intervention_kind="challenge", counterfactual_correct=None,
                    budget_adherent=True, budget_violation=False, open_reservation_ids=(), status="ok",
                    confidence_source=None, confidence_score_type=None, confidence_calibration_status=None,
                    confidence_value=None, evidence_source="simulated_fixture_output", model_id="m",
                    provider_id=None, missing=False, abstained=False, degraded_decision=True, notes=(), provenance={},
                )
            return StrategyCaseResult(
                case_id=case.case_id, strategy_id=self.spec.strategy_id, strategy_version="v1",
                task_type=case.task_type, final_answer=None, correct=None, cost_usd=0.0, latency_ms=5,
                intervention=True, intervention_kind="challenge", counterfactual_correct=None,
                budget_adherent=True, budget_violation=False, open_reservation_ids=(), status="abstain",
                confidence_source=None, confidence_score_type=None, confidence_calibration_status=None,
                confidence_value=None, evidence_source="simulated_fixture_output", model_id="m",
                provider_id=None, missing=False, abstained=True, degraded_decision=True, notes=(), provenance={},
            )

    ds = dataset()
    result = asyncio.run(
        run_evaluation_async(
            run_id="r",
            dataset=ds,
            strategies=[AbstainDegradedStrategy()],
            budget=_budget(),
            estimate=_estimate(),
            purpose="evaluation",
            counterfactual_strategy_id="adaptive",
            seed=1,
        )
    )
    m = result.summaries[0].metrics
    assert m.n_queries == 2
    assert m.n_graded == 1
    assert m.graded_coverage == 0.5
    assert m.n_abstained == 1
    assert m.abstention_rate == 0.5
    assert m.n_degraded_reported == 2
    assert m.n_degraded == 2
    assert m.degraded_rate == 1.0
