"""Unit tests for the typed execution result and minimal orchestrator.

Async code is driven with ``asyncio.run`` so the suite keeps working without
``pytest-asyncio`` or any other installed plugin. No network, clock or random
source is involved.
"""

from __future__ import annotations

import asyncio
import math

import pytest

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import (
    AnswerStage,
    FinishReason,
    ProviderFailureKind,
    TaskType,
)
from neuroroute.domain.models import Answer, Budget, CostEstimate
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.execution.orchestrator import DEFAULT_TIMEOUT_S, ExecutionOrchestrator
from neuroroute.execution.results import (
    ExecutionFailure,
    ExecutionFailureCode,
    ExecutionResult,
    ExecutionStatus,
)
from neuroroute.providers.base import (
    Completion,
    EscalationRequest,
    InitialAnswerRequest,
    RepairRequest,
)
from neuroroute.providers.fake import (
    DEFAULT_BASE_MODEL,
    MockBehavior,
    MockEscalationProvider,
    MockInitialProvider,
    MockRepairProvider,
)


def run(coro: object) -> ExecutionResult:
    return asyncio.run(coro)  # type: ignore[arg-type]


def state(*, usd: float = 0.01, ms: int = 1_000) -> BudgetState:
    return BudgetState(budget=Budget(max_usd=usd, max_ms=ms))


def estimate(*, usd: float = 0.002, ms: int = 100) -> CostEstimate:
    return CostEstimate(usd=usd, latency_ms=ms)


def initial_request() -> InitialAnswerRequest:
    return InitialAnswerRequest(query="2 + 2", task_type=TaskType.MATH)


def prior_answer() -> Answer:
    return Answer(
        text="[mock initial answer] 2 + 2",
        model=DEFAULT_BASE_MODEL,
        stage=AnswerStage.INITIAL,
        latency_ms=25,
    )


def repair_request() -> RepairRequest:
    return RepairRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior_answer(),
        critique="the answer should be 4",
    )


def escalation_request() -> EscalationRequest:
    return EscalationRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior_answer(),
        reason="initial answer failed verification",
    )


def build_orchestrator(
    *,
    initial: object | None = None,
    repair: object | None = None,
    escalation: object | None = None,
    timeout_s: float = 5.0,
) -> ExecutionOrchestrator:
    return ExecutionOrchestrator(
        initial=MockInitialProvider() if initial is None else initial,  # type: ignore[arg-type]
        repair=MockRepairProvider() if repair is None else repair,  # type: ignore[arg-type]
        escalation=(
            MockEscalationProvider() if escalation is None else escalation
        ),  # type: ignore[arg-type]
        timeout_s=timeout_s,
    )


class CountingInitialProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        self.calls += 1
        return Completion(
            text="[mock counted] answer",
            model=DEFAULT_BASE_MODEL,
            stage=AnswerStage.INITIAL,
            latency_ms=1,
            cost_usd=0.0,
        )


class HangingInitialProvider:
    async def generate(self, request: InitialAnswerRequest) -> Completion:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class DiagnosticFailureInitialProvider:
    """Raises a provider error carrying sanitized transport diagnostics."""

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        raise ProviderError(
            "gemini request failed (unavailable) with HTTP status 503",
            provider="gemini",
            model=DEFAULT_BASE_MODEL.name,
            kind=ProviderFailureKind.UNAVAILABLE,
            elapsed_ms=37,
            cost_usd=0.0,
            http_status=503,
            status_name="UNAVAILABLE",
        )


class FixedInitialProvider:
    def __init__(
        self,
        *,
        value: object,
        stage: AnswerStage = AnswerStage.INITIAL,
        text: str = "fixed answer",
        finish_reason: FinishReason = FinishReason.STOP,
        latency_ms: int = 10,
        cost_usd: float = 0.0,
    ) -> None:
        self.value = value
        self.stage = stage
        self.text = text
        self.finish_reason = finish_reason
        self.latency_ms = latency_ms
        self.cost_usd = cost_usd

    async def generate(self, request: InitialAnswerRequest) -> object:
        if self.value == "completion":
            return Completion(
                text=self.text,
                model=DEFAULT_BASE_MODEL,
                stage=self.stage,
                latency_ms=self.latency_ms,
                cost_usd=self.cost_usd,
                finish_reason=self.finish_reason,
            )
        return self.value


# ---------------------------------------------------------------------------
# Successful execution and settlement
# ---------------------------------------------------------------------------


def test_success_returns_completion_and_settles_actual_cost() -> None:
    behavior = MockBehavior(
        model=DEFAULT_BASE_MODEL,
        tokens_in=11,
        tokens_out=7,
        latency_ms=42,
        cost_usd=0.001,
    )
    orchestrator = build_orchestrator(initial=MockInitialProvider(behavior))
    committed = estimate(usd=0.003, ms=200)
    starting = state(usd=0.01, ms=1_000)

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=starting,
            estimate=committed,
        )
    )

    assert result.ok
    assert result.status is ExecutionStatus.SUCCESS
    assert result.stage is AnswerStage.INITIAL
    assert result.completion is not None
    assert result.completion.text == "[mock initial answer] 2 + 2"
    assert result.completion.tokens_in == 11
    assert result.completion.tokens_out == 7
    assert result.estimate == committed
    assert result.actual == CostEstimate(usd=0.001, latency_ms=42)
    assert result.estimate != result.actual
    assert result.budget.spent_usd == pytest.approx(0.001)
    assert result.budget.spent_ms == 42
    assert result.budget.open_reservation_ids == ()
    assert result.failure is None
    assert not result.reservation_is_open


def test_repair_executes_through_the_repair_protocol() -> None:
    result = run(
        build_orchestrator().repair(
            repair_request(),
            state=state(),
            estimate=estimate(),
        )
    )

    assert result.ok
    assert result.stage is AnswerStage.REPAIR
    assert result.completion is not None
    assert result.completion.stage is AnswerStage.REPAIR
    assert "the answer should be 4" in result.completion.text


def test_escalation_executes_through_the_escalation_protocol() -> None:
    result = run(
        build_orchestrator().escalate(
            escalation_request(),
            state=state(),
            estimate=estimate(),
        )
    )

    assert result.ok
    assert result.stage is AnswerStage.ESCALATION
    assert result.completion is not None
    assert result.completion.stage is AnswerStage.ESCALATION
    assert result.completion.model.name == "mock-strong-1"
    assert "initial answer failed verification" in result.completion.text


def test_zero_cost_action_with_zero_budget_is_allowed() -> None:
    behavior = MockBehavior(model=DEFAULT_BASE_MODEL, latency_ms=0, cost_usd=0.0)
    result = run(
        build_orchestrator(initial=MockInitialProvider(behavior)).generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=0),
            estimate=estimate(usd=0.0, ms=0),
        )
    )

    assert result.ok
    assert result.budget.spent_usd == 0.0
    assert result.budget.spent_ms == 0


# ---------------------------------------------------------------------------
# Budget rejection
# ---------------------------------------------------------------------------


def test_budget_rejection_never_calls_the_provider() -> None:
    provider = CountingInitialProvider()
    starting = state(usd=0.0005, ms=1_000)

    result = run(
        build_orchestrator(initial=provider).generate_initial(
            initial_request(),
            state=starting,
            estimate=estimate(usd=0.001, ms=100),
        )
    )

    assert provider.calls == 0
    assert result.status is ExecutionStatus.BUDGET_REJECTED
    assert not result.ok
    assert result.completion is None
    assert result.actual is None
    assert result.reservation_id is None
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.BUDGET_REJECTED
    assert "usd" in result.failure.message
    assert result.budget == starting
    assert result.budget.open_reservation_ids == ()


def test_latency_budget_rejection_names_the_ms_dimension() -> None:
    result = run(
        build_orchestrator().generate_initial(
            initial_request(),
            state=state(usd=1.0, ms=50),
            estimate=estimate(usd=0.0, ms=51),
        )
    )

    assert result.status is ExecutionStatus.BUDGET_REJECTED
    assert result.failure is not None
    assert "ms" in result.failure.message


# ---------------------------------------------------------------------------
# Provider failures and timeouts
# ---------------------------------------------------------------------------


def test_provider_failure_with_unknown_cost_keeps_reservation_open() -> None:
    behavior = MockBehavior(
        model=DEFAULT_BASE_MODEL,
        latency_ms=37,
        failure=ProviderFailureKind.UNAVAILABLE,
    )
    committed = estimate(usd=0.002, ms=100)

    result = run(
        build_orchestrator(initial=MockInitialProvider(behavior)).generate_initial(
            initial_request(),
            state=state(),
            estimate=committed,
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.completion is None
    assert result.actual is None
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_UNAVAILABLE
    assert result.failure.provider_failure_kind is ProviderFailureKind.UNAVAILABLE
    assert result.failure.retryable is True
    assert result.failure.model == "mock-base-1"
    assert result.reservation_is_open
    assert result.budget.spent_usd == pytest.approx(committed.usd)
    assert result.budget.spent_ms == committed.latency_ms


def test_provider_failure_with_known_cost_is_settled_with_actuals() -> None:
    behavior = MockBehavior(
        model=DEFAULT_BASE_MODEL,
        latency_ms=13,
        failure=ProviderFailureKind.INTERNAL,
        failure_cost_usd=0.0005,
    )

    result = run(
        build_orchestrator(initial=MockInitialProvider(behavior)).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(usd=0.002, ms=100),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_INTERNAL
    assert result.failure.retryable is False
    assert result.actual == CostEstimate(usd=0.0005, latency_ms=13)
    assert result.budget.spent_usd == pytest.approx(0.0005)
    assert result.budget.open_reservation_ids == ()
    assert not result.reservation_is_open


def test_provider_transport_diagnostics_reach_the_execution_failure() -> None:
    result = run(
        build_orchestrator(initial=DiagnosticFailureInitialProvider()).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(usd=0.0, ms=100),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.failure is not None
    assert result.failure.provider_failure_kind is ProviderFailureKind.UNAVAILABLE
    assert result.failure.provider_http_status == 503
    assert result.failure.provider_status_name == "UNAVAILABLE"
    assert result.failure.retryable is True
    assert result.actual == CostEstimate(usd=0.0, latency_ms=37)
    assert not result.reservation_is_open


@pytest.mark.parametrize(
    "kwargs",
    [
        {"provider_http_status": 99},
        {"provider_http_status": True},
        {"provider_http_status": "503"},
        {"provider_status_name": "bad status"},
        {"provider_status_name": 503},
    ],
)
def test_execution_failure_rejects_unsafe_transport_diagnostics(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        ExecutionFailure(
            code=ExecutionFailureCode.PROVIDER_UNAVAILABLE,
            message="boom",
            **kwargs,  # type: ignore[arg-type]
        )


def test_execution_failure_normalizes_padded_status_name() -> None:
    failure = ExecutionFailure(
        code=ExecutionFailureCode.PROVIDER_UNAVAILABLE,
        message="boom",
        provider_http_status=503,
        provider_status_name="  UNAVAILABLE  ",
    )

    assert failure.provider_status_name == "UNAVAILABLE"
    assert failure.provider_http_status == 503


def test_execution_failure_keeps_absent_diagnostics_as_none() -> None:
    failure = ExecutionFailure(
        code=ExecutionFailureCode.PROVIDER_UNAVAILABLE,
        message="boom",
    )

    assert failure.provider_http_status is None
    assert failure.provider_status_name is None


def test_provider_reported_timeout_maps_to_timeout_status() -> None:
    behavior = MockBehavior(
        model=DEFAULT_BASE_MODEL,
        latency_ms=5_000,
        failure=ProviderFailureKind.TIMEOUT,
    )

    result = run(
        build_orchestrator(initial=MockInitialProvider(behavior)).generate_initial(
            initial_request(),
            state=state(usd=0.01, ms=10_000),
            estimate=estimate(usd=0.002, ms=6_000),
        )
    )

    assert result.status is ExecutionStatus.TIMEOUT
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_TIMEOUT
    assert result.failure.provider_failure_kind is ProviderFailureKind.TIMEOUT
    assert result.failure.retryable is True
    assert result.actual is None
    assert result.reservation_is_open


def test_orchestrator_wall_clock_timeout_cancels_hanging_provider() -> None:
    result = run(
        build_orchestrator(initial=HangingInitialProvider(), timeout_s=0.01).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(usd=0.002, ms=100),
        )
    )

    assert result.status is ExecutionStatus.TIMEOUT
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_TIMEOUT
    assert result.failure.provider_failure_kind is ProviderFailureKind.TIMEOUT
    assert result.completion is None
    assert result.actual is None
    assert result.reservation_is_open


# ---------------------------------------------------------------------------
# Invalid provider output
# ---------------------------------------------------------------------------


def test_empty_answer_text_is_invalid_output_and_still_meters_measured_cost() -> None:
    provider = FixedInitialProvider(
        value="completion",
        text="   ",
        latency_ms=10,
        cost_usd=0.0005,
    )

    result = run(
        build_orchestrator(initial=provider).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(usd=0.002, ms=100),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.completion is None
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_INVALID_OUTPUT
    assert result.failure.provider_failure_kind is ProviderFailureKind.INVALID_OUTPUT
    assert result.failure.retryable is False
    assert result.actual == CostEstimate(usd=0.0005, latency_ms=10)
    assert result.budget.spent_usd == pytest.approx(0.0005)
    assert not result.reservation_is_open


def test_wrong_stage_is_invalid_output() -> None:
    provider = FixedInitialProvider(
        value="completion",
        stage=AnswerStage.REPAIR,
        latency_ms=10,
        cost_usd=0.0,
    )

    result = run(
        build_orchestrator(initial=provider).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_INVALID_OUTPUT
    assert "expected initial" in result.failure.message
    assert result.actual == CostEstimate(usd=0.0, latency_ms=10)


def test_non_completion_return_is_invalid_output_with_unknown_cost() -> None:
    provider = FixedInitialProvider(value="not a completion")

    result = run(
        build_orchestrator(initial=provider).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_INVALID_OUTPUT
    assert result.actual is None
    assert result.reservation_is_open


def test_finish_reason_error_is_not_a_success() -> None:
    provider = FixedInitialProvider(
        value="completion",
        finish_reason=FinishReason.ERROR,
        latency_ms=10,
        cost_usd=0.0005,
    )

    result = run(
        build_orchestrator(initial=provider).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_FINISHED_WITH_ERROR
    assert result.failure.provider_failure_kind is ProviderFailureKind.INTERNAL
    assert result.actual == CostEstimate(usd=0.0005, latency_ms=10)


def test_length_finish_reason_is_still_a_completed_call() -> None:
    provider = FixedInitialProvider(
        value="completion",
        finish_reason=FinishReason.LENGTH,
    )

    result = run(
        build_orchestrator(initial=provider).generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(),
        )
    )

    assert result.ok
    assert result.completion is not None
    assert result.completion.finish_reason is FinishReason.LENGTH


# ---------------------------------------------------------------------------
# Actual-cost overspend
# ---------------------------------------------------------------------------


def test_actual_cost_overspend_is_surfaced_without_clamping() -> None:
    behavior = MockBehavior(
        model=DEFAULT_BASE_MODEL,
        latency_ms=25,
        cost_usd=0.02,
    )
    committed = estimate(usd=0.001, ms=100)

    result = run(
        build_orchestrator(initial=MockInitialProvider(behavior)).generate_initial(
            initial_request(),
            state=state(usd=0.01, ms=1_000),
            estimate=committed,
        )
    )

    assert result.status is ExecutionStatus.COST_OVERSPEND
    assert not result.ok
    assert result.completion is not None
    assert result.estimate == committed
    assert result.actual == CostEstimate(usd=0.02, latency_ms=25)
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.ACTUAL_COST_OVERSPEND
    assert "must be logged" in result.failure.message
    assert result.reservation_is_open
    assert result.budget.spent_usd == pytest.approx(0.001)


def test_failed_call_that_overspends_is_reported_as_cost_overspend() -> None:
    behavior = MockBehavior(
        model=DEFAULT_BASE_MODEL,
        latency_ms=25,
        failure=ProviderFailureKind.UNAVAILABLE,
        failure_cost_usd=0.02,
    )

    result = run(
        build_orchestrator(initial=MockInitialProvider(behavior)).generate_initial(
            initial_request(),
            state=state(usd=0.01, ms=1_000),
            estimate=estimate(usd=0.001, ms=100),
        )
    )

    assert result.status is ExecutionStatus.COST_OVERSPEND
    assert result.completion is None
    assert result.actual == CostEstimate(usd=0.02, latency_ms=25)
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.ACTUAL_COST_OVERSPEND
    assert result.failure.provider_failure_kind is ProviderFailureKind.UNAVAILABLE
    assert result.reservation_is_open


# ---------------------------------------------------------------------------
# Constructor and configuration validation
# ---------------------------------------------------------------------------


def test_orchestrator_rejects_missing_provider_method() -> None:
    with pytest.raises(ValidationError):
        ExecutionOrchestrator(
            initial=object(),  # type: ignore[arg-type]
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )


def test_orchestrator_rejects_non_callable_provider_attribute() -> None:
    class Broken:
        generate = "not callable"

    with pytest.raises(ValidationError):
        ExecutionOrchestrator(
            initial=Broken(),  # type: ignore[arg-type]
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        )


@pytest.mark.parametrize(
    "timeout_s",
    [0, -1, True, float("inf"), float("nan"), "5"],
)
def test_orchestrator_rejects_invalid_timeout(timeout_s: object) -> None:
    with pytest.raises(ValidationError):
        ExecutionOrchestrator(
            initial=MockInitialProvider(),
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
            timeout_s=timeout_s,  # type: ignore[arg-type]
        )


def test_default_timeout_is_exposed_without_magic_numbers_in_tests() -> None:
    orchestrator = build_orchestrator()
    assert orchestrator.timeout_s == 5.0
    assert DEFAULT_TIMEOUT_S == 30.0


@pytest.mark.parametrize(
    "request_value",
    ["not a request", None, 42],
)
def test_public_methods_reject_wrong_request_types(request_value: object) -> None:
    orchestrator = build_orchestrator()
    with pytest.raises(ValidationError):
        run(
            orchestrator.generate_initial(
                request_value,  # type: ignore[arg-type]
                state=state(),
                estimate=estimate(),
            )
        )
    with pytest.raises(ValidationError):
        run(
            orchestrator.repair(
                request_value,  # type: ignore[arg-type]
                state=state(),
                estimate=estimate(),
            )
        )
    with pytest.raises(ValidationError):
        run(
            orchestrator.escalate(
                request_value,  # type: ignore[arg-type]
                state=state(),
                estimate=estimate(),
            )
        )


def test_public_methods_reject_wrong_state_type() -> None:
    with pytest.raises(ValidationError):
        run(
            build_orchestrator().generate_initial(
                initial_request(),
                state="not a state",  # type: ignore[arg-type]
                estimate=estimate(),
            )
        )


# ---------------------------------------------------------------------------
# Result invariants and stable vocabulary
# ---------------------------------------------------------------------------


def completion_for(stage: AnswerStage = AnswerStage.INITIAL) -> Completion:
    return Completion(text="answer", model=DEFAULT_BASE_MODEL, stage=stage)


def failure_for(
    code: ExecutionFailureCode,
    *,
    kind: ProviderFailureKind | None = ProviderFailureKind.UNAVAILABLE,
) -> ExecutionFailure:
    return ExecutionFailure(
        code=code,
        message="failure fixture",
        provider_failure_kind=kind,
    )


def test_success_requires_completion_actual_and_reservation() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            stage=AnswerStage.INITIAL,
            status=ExecutionStatus.SUCCESS,
            budget=state(),
            estimate=estimate(),
            actual=CostEstimate(usd=0.0, latency_ms=0),
            reservation_id="res-1",
        )


def test_success_rejects_failure_payload() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            stage=AnswerStage.INITIAL,
            status=ExecutionStatus.SUCCESS,
            budget=state(),
            estimate=estimate(),
            completion=completion_for(),
            actual=CostEstimate(usd=0.0, latency_ms=0),
            failure=failure_for(ExecutionFailureCode.PROVIDER_UNAVAILABLE),
            reservation_id="res-1",
        )


def test_success_rejects_error_finish_reason() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            stage=AnswerStage.INITIAL,
            status=ExecutionStatus.SUCCESS,
            budget=state(),
            estimate=estimate(),
            completion=Completion(
                text="partial",
                model=DEFAULT_BASE_MODEL,
                stage=AnswerStage.INITIAL,
                finish_reason=FinishReason.ERROR,
            ),
            actual=CostEstimate(usd=0.0, latency_ms=0),
            reservation_id="res-1",
        )


def test_completion_stage_must_match_result_stage() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            stage=AnswerStage.INITIAL,
            status=ExecutionStatus.SUCCESS,
            budget=state(),
            estimate=estimate(),
            completion=completion_for(AnswerStage.REPAIR),
            actual=CostEstimate(usd=0.0, latency_ms=0),
            reservation_id="res-1",
        )


def test_budget_rejection_must_not_hold_a_reservation() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            stage=AnswerStage.INITIAL,
            status=ExecutionStatus.BUDGET_REJECTED,
            budget=state(),
            estimate=estimate(),
            failure=ExecutionFailure(
                code=ExecutionFailureCode.BUDGET_REJECTED,
                message="too expensive",
            ),
            reservation_id="res-1",
        )


def test_provider_failure_requires_a_failure_kind() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            stage=AnswerStage.INITIAL,
            status=ExecutionStatus.PROVIDER_FAILURE,
            budget=state(),
            estimate=estimate(),
            failure=ExecutionFailure(
                code=ExecutionFailureCode.PROVIDER_UNAVAILABLE,
                message="unavailable",
            ),
            reservation_id="res-1",
        )


def test_cost_overspend_requires_measured_actual_cost() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            stage=AnswerStage.INITIAL,
            status=ExecutionStatus.COST_OVERSPEND,
            budget=state(),
            estimate=estimate(),
            failure=ExecutionFailure(
                code=ExecutionFailureCode.ACTUAL_COST_OVERSPEND,
                message="spent too much",
            ),
            reservation_id="res-1",
        )


def test_execution_status_values_are_stable() -> None:
    assert [status.value for status in ExecutionStatus] == [
        "success",
        "provider_failure",
        "timeout",
        "budget_rejected",
        "cost_overspend",
    ]


def test_failure_codes_cover_every_provider_failure_kind() -> None:
    expected = {
        ProviderFailureKind.TIMEOUT: ExecutionFailureCode.PROVIDER_TIMEOUT,
        ProviderFailureKind.UNAVAILABLE: ExecutionFailureCode.PROVIDER_UNAVAILABLE,
        ProviderFailureKind.INVALID_OUTPUT: ExecutionFailureCode.PROVIDER_INVALID_OUTPUT,
        ProviderFailureKind.RATE_LIMIT: ExecutionFailureCode.PROVIDER_RATE_LIMIT,
        ProviderFailureKind.AUTH: ExecutionFailureCode.PROVIDER_AUTH,
        ProviderFailureKind.INTERNAL: ExecutionFailureCode.PROVIDER_INTERNAL,
    }
    from neuroroute.execution.orchestrator import _KIND_TO_CODE

    assert _KIND_TO_CODE == expected


def test_result_ok_property_is_true_only_for_success() -> None:
    success = run(
        build_orchestrator().generate_initial(
            initial_request(),
            state=state(),
            estimate=estimate(),
        )
    )
    rejected = run(
        build_orchestrator().generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=0),
            estimate=estimate(),
        )
    )
    assert success.ok is True
    assert rejected.ok is False


def test_budget_spend_is_never_negative_even_with_unusual_floats() -> None:
    behavior = MockBehavior(model=DEFAULT_BASE_MODEL, latency_ms=0, cost_usd=0.0)
    result = run(
        build_orchestrator(initial=MockInitialProvider(behavior)).generate_initial(
            initial_request(),
            state=state(usd=math.nextafter(0.0, 1.0), ms=100),
            estimate=estimate(usd=0.0, ms=0),
        )
    )
    assert result.budget.spent_usd >= 0.0
    assert result.budget.spent_usd == 0.0
