"""Evaluation strategies for Phase 4.

Strategies run one case and return a structured result. They do not grade
answers; the runner pairs results with independent graders.

Confidence-threshold uses fixture self-reported confidence as an explicit
uncalibrated heuristic signal. It must never be described as a calibrated
probability.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from neuroroute.challengers.arithmetic import EvaluationStatus, evaluate_expression
from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.extraction import ExtractionStatus, extract_candidate
from neuroroute.challengers.registry import (
    EXACT_EXPECTED_CHECKER,
    EXACT_EXPECTED_CHECKER_VERSION,
    PLANNING_ESTIMATE_VERSION,
    project_trusted_evidence,
)
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import CalibrationStatus, EvidenceStatus, ScoreType, TaskType
from neuroroute.domain.models import Budget, CostEstimate, RateEstimate
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError
from neuroroute.evaluation.cases import EvalCase
from neuroroute.execution.episode import (
    EPISODE_COORDINATOR_VERSION,
    AdaptiveEpisodeCoordinator,
    EpisodeAction,
)
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.base import InitialAnswerRequest

CONFIDENCE_SOURCE_FIXTURE_SELF_REPORT = "fixture_self_report"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: object, name: str) -> str:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")
    return value.strip()


def _capture_initial_orchestrator_timeout(
    orchestrator: object, *, strategy_id: str
) -> dict[str, Any]:
    if orchestrator is None or not isinstance(orchestrator, ExecutionOrchestrator):
        raise ValidationError(
            f"strategy {strategy_id!r} cannot capture required initial orchestrator timeout_s"
        )
    timeout_s = getattr(orchestrator, "timeout_s", None)
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool):
        raise ValidationError(
            f"strategy {strategy_id!r} cannot capture required initial orchestrator timeout_s"
        )
    value = float(timeout_s)
    if not math.isfinite(value) or value <= 0.0:
        raise ValidationError(
            f"strategy {strategy_id!r} has invalid initial orchestrator timeout_s"
        )
    return {"timeout_s": value}


def _failure_code(failure: Any) -> str | None:
    return None if failure is None else failure.code.value


def _failure_kind(failure: Any) -> str | None:
    if failure is None or failure.provider_failure_kind is None:
        return None
    return failure.provider_failure_kind.value


def _canonical_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _verify_against_expected(
    answer_text: str,
    expected_text: str,
) -> tuple[VerificationVerdict, VerificationReason, dict[str, object]]:
    """Exact Fraction comparison of one extracted candidate to an independent expected value.

    This is the Phase 10 fixed-verification checker: strict extraction first,
    exact evaluation second, exact comparison last. Anything outside that
    supported domain is INCONCLUSIVE, never a guess and never an LLM agreement.
    """

    expected_eval = (
        evaluate_expression(expected_text.strip()) if isinstance(expected_text, str) else None
    )
    if (
        expected_eval is None
        or expected_eval.status is not EvaluationStatus.VALID
        or expected_eval.value is None
    ):
        return (
            VerificationVerdict.INCONCLUSIVE,
            VerificationReason.UNDEFINED_EXPECTED,
            {"expected": str(expected_text)},
        )

    detail: dict[str, object] = {"expected": _canonical_fraction(expected_eval.value)}
    extraction = extract_candidate(answer_text)
    detail["candidates_considered"] = extraction.candidates_considered
    if extraction.status is ExtractionStatus.NO_CANDIDATE:
        return VerificationVerdict.INCONCLUSIVE, VerificationReason.NO_ANSWER_EXTRACTED, detail
    if extraction.status is ExtractionStatus.AMBIGUOUS:
        return VerificationVerdict.INCONCLUSIVE, VerificationReason.AMBIGUOUS_ANSWER, detail
    if extraction.status is ExtractionStatus.MALFORMED:
        return VerificationVerdict.INCONCLUSIVE, VerificationReason.UNSUPPORTED_ANSWER, detail

    evaluated = evaluate_expression(extraction.candidate or "")
    if evaluated.status is not EvaluationStatus.VALID or evaluated.value is None:
        return VerificationVerdict.INCONCLUSIVE, VerificationReason.INVALID_EXPRESSION, detail

    detail["observed"] = _canonical_fraction(evaluated.value)
    if evaluated.value == expected_eval.value:
        return VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH, detail
    return VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH, detail


@dataclass(frozen=True, slots=True)
class StrategySpec:
    strategy_id: str
    version: str
    description: str

    def __post_init__(self) -> None:
        _text(self.strategy_id, "strategy_id")
        _text(self.version, "version")
        _text(self.description, "description")


@dataclass(frozen=True, slots=True)
class StrategyCaseResult:
    """Raw strategy outcome for one case. Grading/counterfactual added by runner."""

    case_id: str
    strategy_id: str
    strategy_version: str
    task_type: TaskType
    final_answer: str | None
    correct: bool | None
    cost_usd: float | None
    latency_ms: int | None
    intervention: bool
    intervention_kind: str | None
    counterfactual_correct: bool | None
    budget_adherent: bool
    budget_violation: bool
    open_reservation_ids: tuple[str, ...]
    status: str
    confidence_source: str | None
    confidence_score_type: ScoreType | None
    confidence_calibration_status: CalibrationStatus | None
    confidence_value: float | None
    evidence_source: str
    model_id: str | None
    provider_id: str | None
    missing: bool = False
    abstained: bool = False
    degraded_decision: bool | None = None
    notes: tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)
    tokens_in: int | None = None
    tokens_out: int | None = None
    estimate_usd: float | None = None
    estimate_latency_ms: int | None = None
    verification_status: str | None = None
    verification_authoritative: bool = False
    verification_trust_level: str | None = None
    checker_id: str | None = None
    checker_version: str | None = None
    challenge_count: int = 0
    budget_reconciled: bool | None = None
    provider_failure_code: str | None = None
    provider_failure_kind: str | None = None
    incomplete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "task_type": self.task_type.value,
            "final_answer": self.final_answer,
            "correct": self.correct,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "intervention": self.intervention,
            "intervention_kind": self.intervention_kind,
            "counterfactual_correct": self.counterfactual_correct,
            "budget_adherent": self.budget_adherent,
            "budget_violation": self.budget_violation,
            "open_reservation_ids": list(self.open_reservation_ids),
            "status": self.status,
            "confidence_source": self.confidence_source,
            "confidence_score_type": (
                None if self.confidence_score_type is None else self.confidence_score_type.value
            ),
            "confidence_calibration_status": (
                None
                if self.confidence_calibration_status is None
                else self.confidence_calibration_status.value
            ),
            "confidence_value": self.confidence_value,
            "evidence_source": self.evidence_source,
            "model_id": self.model_id,
            "provider_id": self.provider_id,
            "missing": self.missing,
            "abstained": self.abstained,
            "degraded_decision": self.degraded_decision,
            "notes": list(self.notes),
            "provenance": dict(self.provenance),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "estimate_usd": self.estimate_usd,
            "estimate_latency_ms": self.estimate_latency_ms,
            "verification_status": self.verification_status,
            "verification_authoritative": self.verification_authoritative,
            "verification_trust_level": self.verification_trust_level,
            "checker_id": self.checker_id,
            "checker_version": self.checker_version,
            "challenge_count": self.challenge_count,
            "budget_reconciled": self.budget_reconciled,
            "provider_failure_code": self.provider_failure_code,
            "provider_failure_kind": self.provider_failure_kind,
            "incomplete": self.incomplete,
        }


class AlwaysCheapStrategy:
    """One initial provider execution, no challenge, no escalation."""

    spec = StrategySpec(
        strategy_id="always_cheap",
        version="v1",
        description="Single initial provider call; no challenge or escalation.",
    )

    def __init__(
        self,
        orchestrator: ExecutionOrchestrator,
        *,
        evidence_source: str = "simulated_fixture_output",
        declared_model_identity: str | None = None,
        declared_provider_identity: str | None = None,
    ) -> None:
        _require(
            isinstance(orchestrator, ExecutionOrchestrator),
            "orchestrator must be ExecutionOrchestrator",
        )
        self._orchestrator = orchestrator
        self._evidence_source = _text(evidence_source, "evidence_source")
        self._declared_model_identity = (
            None
            if declared_model_identity is None
            else _text(declared_model_identity, "declared_model_identity")
        )
        self._declared_provider_identity = (
            None
            if declared_provider_identity is None
            else _text(declared_provider_identity, "declared_provider_identity")
        )

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "description": self.spec.description,
            "evidence_source": self._evidence_source,
            "initial_execution": _capture_initial_orchestrator_timeout(
                self._orchestrator, strategy_id=self.spec.strategy_id
            ),
            "declared_model_identity": self._identity_field(
                self._declared_model_identity, "declared_model_identity_not_provided"
            ),
            "declared_provider_identity": self._identity_field(
                self._declared_provider_identity, "declared_provider_identity_not_provided"
            ),
        }

    @staticmethod
    def _identity_field(value: str | None, reason: str) -> dict[str, Any]:
        if value is None:
            return {"status": "unavailable", "reason": reason}
        return {"status": "declared", "value": value}

    async def run_case(
        self,
        *,
        case: EvalCase,
        budget: Budget,
        estimate: CostEstimate,
        episode_id: str,
    ) -> StrategyCaseResult:
        _require(isinstance(case, EvalCase), "case must be EvalCase")
        state = BudgetState(budget=budget)
        request = InitialAnswerRequest(query=case.query, task_type=case.task_type)
        result = await self._orchestrator.generate_initial(request, state=state, estimate=estimate)

        answer = None if result.completion is None else result.completion.text
        cost = None if result.actual is None else float(result.actual.usd)
        latency = None if result.actual is None else int(result.actual.latency_ms)
        budget_violation = result.status.value == "cost_overspend"
        budget_adherent = (not budget_violation) and result.budget.reservations == ()
        model_id = None if result.completion is None else result.completion.model.name
        provider_id = self._declared_provider_identity
        if provider_id is None and result.failure is not None:
            provider_id = result.failure.provider
        return StrategyCaseResult(
            case_id=case.case_id,
            strategy_id=self.spec.strategy_id,
            strategy_version=self.spec.version,
            task_type=case.task_type,
            final_answer=answer,
            correct=None,
            cost_usd=cost,
            latency_ms=latency,
            intervention=False,
            intervention_kind=None,
            counterfactual_correct=None,
            budget_adherent=budget_adherent,
            budget_violation=budget_violation,
            open_reservation_ids=tuple(r.reservation_id for r in result.budget.reservations),
            status=result.status.value,
            confidence_source=None,
            confidence_score_type=None,
            confidence_calibration_status=None,
            confidence_value=None,
            evidence_source=self._evidence_source,
            model_id=model_id,
            provider_id=provider_id,
            missing=False,
            notes=(),
            provenance={
                "episode_id": episode_id,
                "execution_status": result.status.value,
                "failure": _failure_code(result.failure),
                "provider_http_status": None
                if result.failure is None
                else result.failure.provider_http_status,
                "provider_status_name": None
                if result.failure is None
                else result.failure.provider_status_name,
                "estimate_usd": float(estimate.usd),
                "estimate_latency_ms": int(estimate.latency_ms),
            },
            tokens_in=None if result.completion is None else result.completion.tokens_in,
            tokens_out=None if result.completion is None else result.completion.tokens_out,
            estimate_usd=float(estimate.usd),
            estimate_latency_ms=int(estimate.latency_ms),
            budget_reconciled=result.budget.reservations == (),
            provider_failure_code=_failure_code(result.failure),
            provider_failure_kind=_failure_kind(result.failure),
            incomplete=result.completion is None or result.status.value != "success",
        )


class ProviderInitialOnlyStrategy(AlwaysCheapStrategy):
    """Single initial provider call with no challenge (Phase 10 strategy 1).

    The provider is whichever orchestrator the caller injects (for example a
    Gemini-backed orchestrator in an approved live run, or a fake Gemini client
    offline). Identity is recorded from declared configuration, the completion
    model, and any provider failure; nothing is inferred from the strategy id.
    """

    spec = StrategySpec(
        strategy_id="provider_initial_no_challenge_v1",
        version="v1",
        description="Single initial provider call; no challenge, verification, or escalation.",
    )


@dataclass(frozen=True, slots=True)
class ConfidenceThresholdConfig:
    threshold: float = 0.7
    below_threshold_action: str = "abstain"  # default; STRONG escalation unavailable

    def __post_init__(self) -> None:
        _require(
            isinstance(self.threshold, (int, float)) and not isinstance(self.threshold, bool),
            "threshold must be numeric",
        )
        t = float(self.threshold)
        _require(0.0 <= t <= 1.0, "threshold must be in [0, 1]")
        object.__setattr__(self, "threshold", t)
        _require(
            self.below_threshold_action in {"abstain"},
            "below_threshold_action must be 'abstain' (STRONG escalation unavailable)",
        )


class ConfidenceThresholdStrategy:
    """Fixed threshold over fixture self-reported confidence.

    Confidence is explicitly an uncalibrated heuristic fixture signal. It is not
    a calibrated probability. Below-threshold cases abstain by default because no
    verified STRONG provider is available.
    """

    spec = StrategySpec(
        strategy_id="confidence_threshold",
        version="v1",
        description=(
            "Accept initial answer when fixture self-reported confidence >= threshold; "
            "otherwise abstain. Confidence is an uncalibrated heuristic fixture signal."
        ),
    )

    def __init__(
        self,
        orchestrator: ExecutionOrchestrator,
        config: ConfidenceThresholdConfig | None = None,
        *,
        evidence_source: str = "simulated_fixture_output",
        declared_model_identity: str | None = None,
        declared_provider_identity: str | None = None,
    ) -> None:
        _require(
            isinstance(orchestrator, ExecutionOrchestrator),
            "orchestrator must be ExecutionOrchestrator",
        )
        self._orchestrator = orchestrator
        self._config = config or ConfidenceThresholdConfig()
        self._evidence_source = _text(evidence_source, "evidence_source")
        self._declared_model_identity = (
            None
            if declared_model_identity is None
            else _text(declared_model_identity, "declared_model_identity")
        )
        self._declared_provider_identity = (
            None
            if declared_provider_identity is None
            else _text(declared_provider_identity, "declared_provider_identity")
        )

    @property
    def config(self) -> ConfidenceThresholdConfig:
        return self._config

    @staticmethod
    def _identity_field(value: str | None, reason: str) -> dict[str, Any]:
        if value is None:
            return {"status": "unavailable", "reason": reason}
        return {"status": "declared", "value": value}

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "description": self.spec.description,
            "evidence_source": self._evidence_source,
            "threshold": self._config.threshold,
            "below_threshold_action": self._config.below_threshold_action,
            "confidence_source": CONFIDENCE_SOURCE_FIXTURE_SELF_REPORT,
            "confidence_score_type": ScoreType.UNCALIBRATED_HEURISTIC.value,
            "confidence_calibration_status": CalibrationStatus.NONE.value,
            "initial_execution": _capture_initial_orchestrator_timeout(
                self._orchestrator, strategy_id=self.spec.strategy_id
            ),
            "declared_model_identity": self._identity_field(
                self._declared_model_identity, "declared_model_identity_not_provided"
            ),
            "declared_provider_identity": self._identity_field(
                self._declared_provider_identity, "declared_provider_identity_not_provided"
            ),
        }

    async def run_case(
        self,
        *,
        case: EvalCase,
        budget: Budget,
        estimate: CostEstimate,
        episode_id: str,
    ) -> StrategyCaseResult:
        _require(isinstance(case, EvalCase), "case must be EvalCase")
        confidence = case.fixture_self_reported_confidence
        _require(
            confidence is not None,
            f"case {case.case_id!r} missing fixture_self_reported_confidence required by "
            f"confidence_source={CONFIDENCE_SOURCE_FIXTURE_SELF_REPORT}",
        )
        conf = float(confidence)

        state = BudgetState(budget=budget)
        request = InitialAnswerRequest(query=case.query, task_type=case.task_type)
        result = await self._orchestrator.generate_initial(request, state=state, estimate=estimate)

        cost = None if result.actual is None else float(result.actual.usd)
        latency = None if result.actual is None else int(result.actual.latency_ms)
        budget_violation = result.status.value == "cost_overspend"
        budget_adherent = (not budget_violation) and result.budget.reservations == ()
        model_id = None if result.completion is None else result.completion.model.name

        below = conf < self._config.threshold
        intervention = below
        intervention_kind = "abstain_below_threshold" if below else None
        abstained = False
        if result.completion is None or result.status.value != "success":
            final_answer = None
            status = "initial_failure"
        elif below:
            final_answer = None
            status = "abstained_below_threshold"
            abstained = True
        else:
            final_answer = result.completion.text
            status = "accepted_above_threshold"

        return StrategyCaseResult(
            case_id=case.case_id,
            strategy_id=self.spec.strategy_id,
            strategy_version=self.spec.version,
            task_type=case.task_type,
            final_answer=final_answer,
            correct=None,
            cost_usd=cost,
            latency_ms=latency,
            intervention=intervention,
            intervention_kind=intervention_kind,
            counterfactual_correct=None,
            budget_adherent=budget_adherent,
            budget_violation=budget_violation,
            open_reservation_ids=tuple(r.reservation_id for r in result.budget.reservations),
            status=status,
            confidence_source=CONFIDENCE_SOURCE_FIXTURE_SELF_REPORT,
            confidence_score_type=ScoreType.UNCALIBRATED_HEURISTIC,
            confidence_calibration_status=CalibrationStatus.NONE,
            confidence_value=conf,
            evidence_source=self._evidence_source,
            model_id=model_id,
            provider_id=self._declared_provider_identity
            if self._declared_provider_identity is not None
            else (None if result.failure is None else result.failure.provider),
            missing=False,
            abstained=abstained,
            degraded_decision=None,
            notes=(
                "confidence is an uncalibrated heuristic fixture signal; not a calibrated probability",
            ),
            provenance={
                "episode_id": episode_id,
                "threshold": self._config.threshold,
                "below_threshold_action": self._config.below_threshold_action,
                "execution_status": result.status.value,
                "estimate_usd": float(estimate.usd),
                "estimate_latency_ms": int(estimate.latency_ms),
            },
            tokens_in=None if result.completion is None else result.completion.tokens_in,
            tokens_out=None if result.completion is None else result.completion.tokens_out,
            estimate_usd=float(estimate.usd),
            estimate_latency_ms=int(estimate.latency_ms),
            budget_reconciled=result.budget.reservations == (),
            provider_failure_code=_failure_code(result.failure),
            provider_failure_kind=_failure_kind(result.failure),
            incomplete=result.completion is None or result.status.value != "success",
        )


@dataclass(frozen=True, slots=True)
class NeuroRouteXAdaptiveConfig:
    accept_rate: RateEstimate

    def __post_init__(self) -> None:
        _require(isinstance(self.accept_rate, RateEstimate), "accept_rate must be a RateEstimate")


class NeuroRouteXAdaptiveStrategy:
    """Existing single-challenge adaptive coordinator as an evaluation strategy."""

    spec = StrategySpec(
        strategy_id="neuroroute_adaptive_challenge_v1",
        version="v1",
        description=(
            "One initial answer, one adaptive decision, at most one challenge. "
            "No repair, escalation, calibration, or learning."
        ),
    )

    def __init__(
        self,
        coordinator: AdaptiveEpisodeCoordinator,
        config: NeuroRouteXAdaptiveConfig,
        *,
        evidence_source: str = "simulated_fixture_output",
        declared_model_identity: str | None = None,
        declared_provider_identity: str | None = None,
    ) -> None:
        _require(
            isinstance(coordinator, AdaptiveEpisodeCoordinator),
            "coordinator must be AdaptiveEpisodeCoordinator",
        )
        _require(
            isinstance(config, NeuroRouteXAdaptiveConfig),
            "config must be NeuroRouteXAdaptiveConfig",
        )
        self._coordinator = coordinator
        self._config = config
        self._evidence_source = _text(evidence_source, "evidence_source")
        self._declared_model_identity = (
            None
            if declared_model_identity is None
            else _text(declared_model_identity, "declared_model_identity")
        )
        self._declared_provider_identity = (
            None
            if declared_provider_identity is None
            else _text(declared_provider_identity, "declared_provider_identity")
        )

    @property
    def config(self) -> NeuroRouteXAdaptiveConfig:
        return self._config

    @staticmethod
    def _identity_field(value: str | None, reason: str) -> dict[str, Any]:
        if value is None:
            return {"status": "unavailable", "reason": reason}
        return {"status": "declared", "value": value}

    def config_snapshot(self) -> dict[str, Any]:
        executor = getattr(self._coordinator, "_executor", None)
        if executor is None:
            raise ValidationError(
                "neuroroute_adaptive_challenge_v1 cannot capture required executor configuration"
            )
        timeout_s = getattr(executor, "timeout_s", None)
        max_answer_chars = getattr(executor, "max_answer_chars", None)
        if timeout_s is None or max_answer_chars is None:
            raise ValidationError(
                "neuroroute_adaptive_challenge_v1 cannot capture required executor timeout/max_answer_chars"
            )

        registry = self._coordinator.registry
        offers: list[dict[str, Any]] = []
        for task_type in TaskType:
            for offer in registry.offers_for(task_type):
                offers.append(
                    {
                        "challenger": offer.challenger,
                        "challenger_version": offer.challenger_version,
                        "task_type": offer.task_type.value,
                        "availability": offer.availability.value,
                        "availability_reason": offer.availability_reason,
                        "planning_cost": to_jsonable(offer.planning_cost),
                        "planning_estimate_version": offer.planning_estimate_version,
                        "cost_basis": offer.cost_basis,
                        "latency_basis": offer.latency_basis,
                        "trust_level": offer.trust_level.value,
                        "p_pass_given_correct": to_jsonable(offer.p_pass_given_correct),
                        "p_fail_given_wrong": to_jsonable(offer.p_fail_given_wrong),
                    }
                )
        offers.sort(key=lambda o: (o["task_type"], o["challenger"], o["challenger_version"]))

        orchestrator = getattr(self._coordinator, "_orchestrator", None)
        return {
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "description": self.spec.description,
            "evidence_source": self._evidence_source,
            "accept_rate": to_jsonable(self._config.accept_rate),
            "policy": to_jsonable(self._coordinator.policy),
            "initial_execution": _capture_initial_orchestrator_timeout(
                orchestrator, strategy_id=self.spec.strategy_id
            ),
            "executor": {
                "timeout_s": float(timeout_s),
                "max_answer_chars": int(max_answer_chars),
            },
            "registry": {
                "planning_estimate_version": PLANNING_ESTIMATE_VERSION,
                "offers": offers,
            },
            "coordinator_version": EPISODE_COORDINATOR_VERSION,
            "declared_model_identity": self._identity_field(
                self._declared_model_identity, "declared_model_identity_not_provided"
            ),
            "declared_provider_identity": self._identity_field(
                self._declared_provider_identity, "declared_provider_identity_not_provided"
            ),
        }

    async def run_case(
        self,
        *,
        case: EvalCase,
        budget: Budget,
        estimate: CostEstimate,
        episode_id: str,
    ) -> StrategyCaseResult:
        _require(isinstance(case, EvalCase), "case must be EvalCase")
        request = InitialAnswerRequest(query=case.query, task_type=case.task_type)
        context = VerificationContext(query=case.query, task_type=case.task_type)
        state = BudgetState(budget=budget)
        result = await self._coordinator.run(
            episode_id=episode_id,
            request=request,
            state=state,
            estimate=estimate,
            accept_rate=self._config.accept_rate,
            context=context,
        )

        answer = None if result.answer is None else result.answer.text
        initial_cost = None if result.initial.actual is None else float(result.initial.actual.usd)
        challenge_cost = None
        if result.challenge is not None and result.challenge.actual_cost is not None:
            challenge_cost = float(result.challenge.actual_cost.usd)
        if initial_cost is None and challenge_cost is None:
            total_cost = None
        else:
            total_cost = float((initial_cost or 0.0) + (challenge_cost or 0.0))
            # if any component unknown, mark unknown
            if initial_cost is None or (
                result.challenge is not None and result.challenge.actual_cost is None
            ):
                total_cost = None

        initial_lat = (
            None if result.initial.actual is None else int(result.initial.actual.latency_ms)
        )
        challenge_lat = None
        if result.challenge is not None and result.challenge.actual_cost is not None:
            challenge_lat = int(result.challenge.actual_cost.latency_ms)
        if initial_lat is None and (result.challenge is not None and challenge_lat is None):
            total_lat = None
        elif initial_lat is None:
            total_lat = None
        else:
            total_lat = int(initial_lat + (challenge_lat or 0))

        intervention = result.challenge is not None
        intervention_kind = "challenge" if intervention else None
        budget_adherent = (not result.budget_violation) and result.open_reservation_ids == ()
        model_id = (
            None if result.initial.completion is None else result.initial.completion.model.name
        )
        provider_id = self._declared_provider_identity
        if provider_id is None and result.initial.failure is not None:
            provider_id = result.initial.failure.provider
        abstained = result.action is EpisodeAction.ABSTAIN
        degraded_decision = result.decision.degraded if result.decision is not None else None
        evidence = None if result.challenge is None else result.challenge.evidence
        estimate_usd = float(result.initial.estimate.usd)
        estimate_latency_ms = int(result.initial.estimate.latency_ms)
        if result.challenge is not None:
            estimate_usd += float(result.challenge.planning_cost.usd)
            estimate_latency_ms += int(result.challenge.planning_cost.latency_ms)

        return StrategyCaseResult(
            case_id=case.case_id,
            strategy_id=self.spec.strategy_id,
            strategy_version=self.spec.version,
            task_type=case.task_type,
            final_answer=answer,
            correct=None,
            cost_usd=total_cost,
            latency_ms=total_lat,
            intervention=intervention,
            intervention_kind=intervention_kind,
            counterfactual_correct=None,
            budget_adherent=budget_adherent,
            budget_violation=result.budget_violation,
            open_reservation_ids=result.open_reservation_ids,
            status=result.reason.value,
            confidence_source="configured_accept_rate",
            confidence_score_type=self._config.accept_rate.rate_type,
            confidence_calibration_status=self._config.accept_rate.calibration_status,
            confidence_value=self._config.accept_rate.success_rate,
            evidence_source=self._evidence_source,
            model_id=model_id,
            provider_id=provider_id,
            missing=False,
            abstained=abstained,
            degraded_decision=degraded_decision,
            notes=tuple(result.post_challenge.notes) if result.post_challenge is not None else (),
            provenance={
                "episode_id": episode_id,
                "accept_rate": to_jsonable(self._config.accept_rate),
                "decision": to_jsonable(result.decision) if result.decision is not None else None,
                "verification_authoritative": result.verification_authoritative,
                "verification_status": (
                    None if result.verification_status is None else result.verification_status.value
                ),
                "estimate_usd": estimate_usd,
                "estimate_latency_ms": estimate_latency_ms,
            },
            tokens_in=(
                None if result.initial.completion is None else result.initial.completion.tokens_in
            ),
            tokens_out=(
                None if result.initial.completion is None else result.initial.completion.tokens_out
            ),
            estimate_usd=estimate_usd,
            estimate_latency_ms=estimate_latency_ms,
            verification_status=(
                None if result.verification_status is None else result.verification_status.value
            ),
            verification_authoritative=result.verification_authoritative,
            verification_trust_level=(
                None
                if evidence is None
                else str(evidence.detail.get("checker_trust_level"))
                if evidence.detail.get("checker_trust_level") is not None
                else None
            ),
            checker_id=None if evidence is None else evidence.challenger,
            checker_version=(
                None
                if evidence is None
                else str(evidence.detail.get("challenger_version"))
                if evidence.detail.get("challenger_version") is not None
                else None
            ),
            challenge_count=result.challenges_used,
            budget_reconciled=result.open_reservation_ids == (),
            provider_failure_code=_failure_code(result.initial.failure),
            provider_failure_kind=_failure_kind(result.initial.failure),
            incomplete=result.initial.completion is None,
        )


class ProviderAdaptiveStrategy(NeuroRouteXAdaptiveStrategy):
    """Adaptive single-challenge strategy over an injected provider (Phase 10 strategy 3)."""

    spec = StrategySpec(
        strategy_id="provider_adaptive_challenge_v1",
        version="v1",
        description=(
            "One initial provider answer, one adaptive decision, at most one challenge. "
            "No repair, escalation, calibration, or learning."
        ),
    )


class FixedTrustedVerificationStrategy:
    """Initial provider answer plus fixed trusted exact verification (Phase 10 strategy 2).

    Policy is deliberately fixed (not adaptive): trusted PASS accepts, trusted
    FAIL abstains, and INCONCLUSIVE/UNAVAILABLE abstains. Verification compares
    a strictly extracted candidate, evaluated exactly with Fraction arithmetic,
    against the benchmark case's independent expected answer. Unsupported or
    ambiguous cases are inconclusive; candidate code is never executed.
    """

    spec = StrategySpec(
        strategy_id="provider_fixed_trusted_verification_v1",
        version="v1",
        description=(
            "One initial provider answer followed by fixed trusted exact arithmetic "
            "verification against the independent expected answer."
        ),
    )

    def __init__(
        self,
        orchestrator: ExecutionOrchestrator,
        *,
        evidence_source: str = "gemini_provider",
        declared_model_identity: str | None = None,
        declared_provider_identity: str | None = None,
    ) -> None:
        _require(
            isinstance(orchestrator, ExecutionOrchestrator),
            "orchestrator must be ExecutionOrchestrator",
        )
        self._orchestrator = orchestrator
        self._evidence_source = _text(evidence_source, "evidence_source")
        self._declared_model_identity = (
            None
            if declared_model_identity is None
            else _text(declared_model_identity, "declared_model_identity")
        )
        self._declared_provider_identity = (
            None
            if declared_provider_identity is None
            else _text(declared_provider_identity, "declared_provider_identity")
        )

    @staticmethod
    def _identity_field(value: str | None, reason: str) -> dict[str, Any]:
        if value is None:
            return {"status": "unavailable", "reason": reason}
        return {"status": "declared", "value": value}

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "description": self.spec.description,
            "evidence_source": self._evidence_source,
            "initial_execution": _capture_initial_orchestrator_timeout(
                self._orchestrator, strategy_id=self.spec.strategy_id
            ),
            "declared_model_identity": self._identity_field(
                self._declared_model_identity, "declared_model_identity_not_provided"
            ),
            "declared_provider_identity": self._identity_field(
                self._declared_provider_identity, "declared_provider_identity_not_provided"
            ),
            "verification": {
                "checker": EXACT_EXPECTED_CHECKER,
                "checker_version": EXACT_EXPECTED_CHECKER_VERSION,
                "trust_level": "trusted_exact",
                "supported_domain": "exact_arithmetic",
                "policy": "pass_accept_fail_inconclusive_unavailable_abstain",
            },
        }

    async def run_case(
        self,
        *,
        case: EvalCase,
        budget: Budget,
        estimate: CostEstimate,
        episode_id: str,
    ) -> StrategyCaseResult:
        _require(isinstance(case, EvalCase), "case must be EvalCase")
        state = BudgetState(budget=budget)
        request = InitialAnswerRequest(query=case.query, task_type=case.task_type)
        result = await self._orchestrator.generate_initial(request, state=state, estimate=estimate)

        completion = result.completion
        model_id = None if completion is None else completion.model.name
        provider_id = self._declared_provider_identity
        if provider_id is None and result.failure is not None:
            provider_id = result.failure.provider
        budget_violation = result.status.value == "cost_overspend"
        open_ids = tuple(r.reservation_id for r in result.budget.reservations)
        budget_adherent = (not budget_violation) and open_ids == ()
        initial_incomplete = completion is None or result.status.value != "success"

        common: dict[str, Any] = {
            "case_id": case.case_id,
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "task_type": case.task_type,
            "correct": None,
            "budget_adherent": budget_adherent,
            "budget_violation": budget_violation,
            "open_reservation_ids": open_ids,
            "evidence_source": self._evidence_source,
            "model_id": model_id,
            "provider_id": provider_id,
            "tokens_in": None if completion is None else completion.tokens_in,
            "tokens_out": None if completion is None else completion.tokens_out,
            "estimate_usd": float(estimate.usd),
            "estimate_latency_ms": int(estimate.latency_ms),
            "budget_reconciled": open_ids == (),
            "provider_failure_code": _failure_code(result.failure),
            "provider_failure_kind": _failure_kind(result.failure),
        }

        if initial_incomplete or completion is None:
            return StrategyCaseResult(
                **common,
                final_answer=None,
                cost_usd=None if result.actual is None else float(result.actual.usd),
                latency_ms=None if result.actual is None else int(result.actual.latency_ms),
                intervention=False,
                intervention_kind=None,
                counterfactual_correct=None,
                status=result.status.value,
                confidence_source=None,
                confidence_score_type=None,
                confidence_calibration_status=None,
                confidence_value=None,
                missing=False,
                abstained=False,
                degraded_decision=None,
                notes=("initial_provider_failed",),
                provenance={
                    "episode_id": episode_id,
                    "execution_status": result.status.value,
                    "failure": _failure_code(result.failure),
                },
                incomplete=True,
            )

        start = time.perf_counter()
        if case.task_type is not TaskType.MATH:
            verdict = VerificationVerdict.INCONCLUSIVE
            reason = VerificationReason.UNSUPPORTED_QUERY
            detail: dict[str, object] = {}
        else:
            verdict, reason, detail = _verify_against_expected(completion.text, case.gold_answer)
        elapsed_ms = max(0, int((time.perf_counter() - start) * 1000))
        score = {
            VerificationVerdict.VERIFIED: 1.0,
            VerificationVerdict.CONTRADICTED: 0.0,
            VerificationVerdict.INCONCLUSIVE: None,
        }[verdict]
        evidence = project_trusted_evidence(
            ChallengeResult(
                challenger=EXACT_EXPECTED_CHECKER,
                challenger_version=EXACT_EXPECTED_CHECKER_VERSION,
                verdict=verdict,
                reason=reason,
                score=score,
                detail=detail,
                latency_ms=elapsed_ms,
                cost_usd=0.0,
            )
        )

        total_cost = (
            None if result.actual is None else float(result.actual.usd) + float(evidence.cost_usd)
        )
        total_latency = (
            None
            if result.actual is None
            else int(result.actual.latency_ms) + int(evidence.latency_ms)
        )
        is_pass = evidence.status is EvidenceStatus.PASS
        authoritative = bool(evidence.detail.get("verification_authoritative"))
        status_by_outcome = {
            EvidenceStatus.PASS: "verification_pass_accept",
            EvidenceStatus.FAIL: "verification_fail_abstain",
            EvidenceStatus.INCONCLUSIVE: "verification_inconclusive_abstain",
            EvidenceStatus.UNAVAILABLE: "verification_unavailable_abstain",
            EvidenceStatus.ERROR: "verification_error_abstain",
        }
        if is_pass:
            notes = (
                ("authoritative_exact_checker_pass_within_supported_domain",)
                if authoritative
                else ("checker_pass_within_supported_domain",)
            )
        elif evidence.status is EvidenceStatus.FAIL:
            notes = ("authoritative_checker_fail",) if authoritative else ("checker_fail",)
        else:
            notes = ("verification_inconclusive_abstain",)

        return StrategyCaseResult(
            **common,
            final_answer=completion.text if is_pass else None,
            cost_usd=total_cost,
            latency_ms=total_latency,
            intervention=True,
            intervention_kind="fixed_trusted_verification",
            counterfactual_correct=None,
            status=status_by_outcome[evidence.status],
            confidence_source=None,
            confidence_score_type=None,
            confidence_calibration_status=None,
            confidence_value=None,
            missing=False,
            abstained=not is_pass,
            degraded_decision=None,
            notes=notes,
            provenance={
                "episode_id": episode_id,
                "execution_status": result.status.value,
                "dataset_version": case.metadata.get("dataset_version") if case.metadata else None,
                "verification": to_jsonable(evidence.detail),
                "verification_reason": reason.value,
            },
            verification_status=evidence.status.value,
            verification_authoritative=authoritative,
            verification_trust_level=str(evidence.detail.get("checker_trust_level")),
            checker_id=evidence.challenger,
            checker_version=EXACT_EXPECTED_CHECKER_VERSION,
            challenge_count=1,
            incomplete=False,
        )


def build_provider_evaluation_strategies(
    *,
    orchestrator: ExecutionOrchestrator | None = None,
    coordinator: AdaptiveEpisodeCoordinator | None = None,
    accept_rate: RateEstimate | None = None,
    evidence_source: str = "gemini_provider",
    declared_model_identity: str | None = None,
    declared_provider_identity: str | None = None,
) -> dict[str, Any]:
    """Build the Phase 10 provider strategies around injected provider components.

    The caller supplies the orchestrator/coordinator (for example backed by a
    fake Gemini client offline, or a real Gemini adapter in a separately
    approved live run). This factory imports no provider SDK and makes no call.
    """

    strategies: dict[str, Any] = {}
    identity: dict[str, Any] = {
        "evidence_source": evidence_source,
        "declared_model_identity": declared_model_identity,
        "declared_provider_identity": declared_provider_identity,
    }
    if orchestrator is not None:
        _require(
            isinstance(orchestrator, ExecutionOrchestrator),
            "orchestrator must be ExecutionOrchestrator",
        )
        initial_only = ProviderInitialOnlyStrategy(orchestrator, **identity)
        strategies[initial_only.spec.strategy_id] = initial_only
        fixed = FixedTrustedVerificationStrategy(orchestrator, **identity)
        strategies[fixed.spec.strategy_id] = fixed
    if coordinator is not None:
        _require(
            isinstance(coordinator, AdaptiveEpisodeCoordinator),
            "coordinator must be AdaptiveEpisodeCoordinator",
        )
        _require(
            isinstance(accept_rate, RateEstimate),
            "accept_rate is required for the adaptive strategy",
        )
        assert accept_rate is not None  # narrows for type checkers after _require
        adaptive = ProviderAdaptiveStrategy(
            coordinator, NeuroRouteXAdaptiveConfig(accept_rate=accept_rate), **identity
        )
        strategies[adaptive.spec.strategy_id] = adaptive
    _require(bool(strategies), "at least one of orchestrator/coordinator is required")
    return strategies


__all__ = [
    "CONFIDENCE_SOURCE_FIXTURE_SELF_REPORT",
    "AlwaysCheapStrategy",
    "ConfidenceThresholdConfig",
    "ConfidenceThresholdStrategy",
    "FixedTrustedVerificationStrategy",
    "NeuroRouteXAdaptiveConfig",
    "NeuroRouteXAdaptiveStrategy",
    "ProviderAdaptiveStrategy",
    "ProviderInitialOnlyStrategy",
    "StrategyCaseResult",
    "StrategySpec",
    "build_provider_evaluation_strategies",
]
