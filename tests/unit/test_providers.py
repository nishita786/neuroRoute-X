"""Contract and determinism tests for the Phase 2.1 provider layer.

No model is called. Every mock is a fixed fixture, and all accounting values in
these tests are configured constants, not measurements.
"""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError

import pytest

from neuroroute.domain.enums import (
    AnswerStage,
    CalibrationStatus,
    FinishReason,
    ModelTier,
    ProviderFailureKind,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import Answer, ModelRef, RateEstimate
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.providers.base import (
    Completion,
    EscalationProvider,
    EscalationRequest,
    InitialAnswerProvider,
    InitialAnswerRequest,
    RepairProvider,
    RepairRequest,
)
from neuroroute.providers.fake import (
    DEFAULT_BASE_MODEL,
    DEFAULT_STRONG_MODEL,
    MOCK_MODEL_PREFIX,
    MOCK_PROVIDER_NAME,
    MockBehavior,
    MockEscalationProvider,
    MockInitialProvider,
    MockRepairProvider,
    mock_model,
)


def run(coro: object) -> object:
    return asyncio.run(coro)  # type: ignore[arg-type]


def prior_answer() -> Answer:
    return Answer(
        text="[mock initial answer] 2 + 2",
        model=DEFAULT_BASE_MODEL,
        stage=AnswerStage.INITIAL,
        tokens_in=8,
        tokens_out=16,
        latency_ms=25,
        cost_usd=0.0,
    )


def initial_request() -> InitialAnswerRequest:
    return InitialAnswerRequest(query="2 + 2", task_type=TaskType.MATH)


def repair_request() -> RepairRequest:
    return RepairRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior_answer(),
        critique="the sum should be 4, not 5",
    )


def escalation_request() -> EscalationRequest:
    return EscalationRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior_answer(),
        reason="repair budget exhausted",
    )


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_mock_initial_provider_satisfies_its_protocol() -> None:
    assert isinstance(MockInitialProvider(), InitialAnswerProvider)


def test_mock_repair_provider_satisfies_its_protocol() -> None:
    assert isinstance(MockRepairProvider(), RepairProvider)


def test_mock_escalation_provider_satisfies_its_protocol() -> None:
    assert isinstance(MockEscalationProvider(), EscalationProvider)


def test_protocols_are_narrow_and_not_interchangeable() -> None:
    initial = MockInitialProvider()
    assert not isinstance(initial, RepairProvider)
    assert not isinstance(initial, EscalationProvider)


# ---------------------------------------------------------------------------
# Deterministic output
# ---------------------------------------------------------------------------


def test_initial_completion_is_deterministic_and_clearly_labelled() -> None:
    provider = MockInitialProvider()
    first = run(provider.generate(initial_request()))
    second = run(provider.generate(initial_request()))

    assert isinstance(first, Completion)
    assert first == second
    assert first.stage is AnswerStage.INITIAL
    assert first.model.name.startswith(MOCK_MODEL_PREFIX)
    assert first.text.startswith("[mock initial answer]")
    assert "2 + 2" in first.text
    assert first.finish_reason is FinishReason.STOP
    assert first.cost_usd == 0.0


def test_repair_completion_echoes_the_critique() -> None:
    completion = run(MockRepairProvider().repair(repair_request()))

    assert isinstance(completion, Completion)
    assert completion.stage is AnswerStage.REPAIR
    assert completion.text.startswith("[mock repair]")
    assert "the sum should be 4, not 5" in completion.text
    assert prior_answer().text in completion.text


def test_escalation_completion_records_reason_and_uses_strong_model() -> None:
    completion = run(MockEscalationProvider().escalate(escalation_request()))

    assert isinstance(completion, Completion)
    assert completion.stage is AnswerStage.ESCALATION
    assert completion.model.tier is ModelTier.STRONG
    assert completion.text.startswith("[mock escalation]")
    assert "repair budget exhausted" in completion.text


def test_mock_completion_projects_to_domain_answer() -> None:
    completion = run(MockInitialProvider().generate(initial_request()))
    assert isinstance(completion, Completion)
    answer = completion.as_answer()

    assert isinstance(answer, Answer)
    assert answer.text == completion.text
    assert answer.model == completion.model
    assert answer.stage == completion.stage
    assert answer.tokens_in == completion.tokens_in
    assert answer.tokens_out == completion.tokens_out
    assert answer.latency_ms == completion.latency_ms
    assert answer.cost_usd == completion.cost_usd


def test_mock_behavior_is_immutable() -> None:
    behavior = MockBehavior(model=DEFAULT_BASE_MODEL)
    with pytest.raises(FrozenInstanceError):
        behavior.cost_usd = 1.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Explicit failure scripting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(ProviderFailureKind))
def test_mock_failure_raises_typed_provider_error(kind: ProviderFailureKind) -> None:
    provider = MockInitialProvider(
        MockBehavior(
            model=DEFAULT_BASE_MODEL,
            latency_ms=37,
            failure=kind,
        )
    )

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    error = caught.value
    assert error.kind is kind
    assert error.provider == MOCK_PROVIDER_NAME
    assert error.model == DEFAULT_BASE_MODEL.name
    assert error.elapsed_ms == 37
    assert error.cost_usd is None


def test_mock_failure_can_report_a_known_measured_cost() -> None:
    provider = MockInitialProvider(
        MockBehavior(
            model=DEFAULT_BASE_MODEL,
            failure=ProviderFailureKind.INTERNAL,
            failure_cost_usd=0.0007,
            latency_ms=12,
        )
    )

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.cost_usd == 0.0007
    assert caught.value.elapsed_ms == 12


def test_mock_success_ignores_failure_cost_unless_failure_is_configured() -> None:
    behavior = MockBehavior(model=DEFAULT_BASE_MODEL)
    assert behavior.failure is None
    assert behavior.failure_cost_usd is None


# ---------------------------------------------------------------------------
# Mock identity and fixture validation
# ---------------------------------------------------------------------------


def test_mock_model_requires_mock_prefix() -> None:
    with pytest.raises(ValidationError):
        mock_model("gpt-4o")


def test_mock_model_accepts_mock_prefix() -> None:
    model = mock_model("mock-strong-test", tier=ModelTier.STRONG)
    assert model.name == "mock-strong-test"
    assert model.tier is ModelTier.STRONG


def test_mock_behavior_rejects_non_mock_model_name() -> None:
    with pytest.raises(ValidationError):
        MockBehavior(model=ModelRef(name="real-model", tier=ModelTier.BASE))


def test_mock_behavior_rejects_failure_cost_without_failure() -> None:
    with pytest.raises(ValidationError):
        MockBehavior(model=DEFAULT_BASE_MODEL, failure_cost_usd=0.001)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tokens_in": -1},
        {"tokens_out": -1},
        {"latency_ms": -1},
        {"cost_usd": -0.01},
        {"cost_usd": float("nan")},
        {"tokens_in": True},
        {"failure": "timeout"},
        {"failure_cost_usd": -0.01},
    ],
)
def test_mock_behavior_rejects_invalid_fixtures(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MockBehavior(model=DEFAULT_BASE_MODEL, **kwargs)  # type: ignore[arg-type]


def test_initial_and_repair_mocks_require_base_tier() -> None:
    strong = MockBehavior(model=DEFAULT_STRONG_MODEL)
    with pytest.raises(ValidationError):
        MockInitialProvider(strong)
    with pytest.raises(ValidationError):
        MockRepairProvider(strong)


def test_escalation_mock_requires_strong_tier() -> None:
    base = MockBehavior(model=DEFAULT_BASE_MODEL)
    with pytest.raises(ValidationError):
        MockEscalationProvider(base)


# ---------------------------------------------------------------------------
# Request and completion validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "request_factory",
    [
        lambda: InitialAnswerRequest(query="   ", task_type=TaskType.MATH),
        lambda: InitialAnswerRequest(query="x", task_type="math"),  # type: ignore[arg-type]
        lambda: RepairRequest(
            query="x",
            task_type=TaskType.MATH,
            prior=prior_answer(),
            critique=" ",
        ),
        lambda: RepairRequest(
            query="x",
            task_type=TaskType.MATH,
            prior="not an answer",  # type: ignore[arg-type]
            critique="fix it",
        ),
        lambda: EscalationRequest(
            query="x",
            task_type=TaskType.MATH,
            prior=prior_answer(),
            reason="",
        ),
    ],
)
def test_requests_reject_invalid_fields(request_factory: object) -> None:
    with pytest.raises(ValidationError):
        request_factory()  # type: ignore[operator]


def test_requests_are_frozen() -> None:
    request = initial_request()
    with pytest.raises(FrozenInstanceError):
        request.query = "changed"  # type: ignore[misc]


def test_completion_allows_empty_text_for_execution_layer_to_classify() -> None:
    completion = Completion(
        text="",
        model=DEFAULT_BASE_MODEL,
        stage=AnswerStage.INITIAL,
    )
    assert completion.text == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tokens_in": -1},
        {"tokens_out": -1},
        {"latency_ms": -1},
        {"cost_usd": -0.01},
        {"tokens_in": True},
        {"stage": "initial"},
        {"finish_reason": "stop"},
        {"model": "mock-base-1"},
    ],
)
def test_completion_rejects_invalid_fields(kwargs: dict[str, object]) -> None:
    values: dict[str, object] = {
        "text": "answer",
        "model": DEFAULT_BASE_MODEL,
        "stage": AnswerStage.INITIAL,
    }
    values.update(kwargs)
    with pytest.raises(ValidationError):
        Completion(**values)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ProviderError validation
# ---------------------------------------------------------------------------


def test_provider_error_requires_provider_and_model() -> None:
    with pytest.raises(ValidationError):
        ProviderError("boom", provider="", model="mock-base-1")
    with pytest.raises(ValidationError):
        ProviderError("boom", provider=MOCK_PROVIDER_NAME, model=" ")


def test_provider_error_rejects_negative_elapsed() -> None:
    with pytest.raises(ValidationError):
        ProviderError(
            "boom",
            provider=MOCK_PROVIDER_NAME,
            model="mock-base-1",
            elapsed_ms=-1,
        )


def test_provider_error_measured_cost_requires_elapsed() -> None:
    with pytest.raises(ValidationError):
        ProviderError(
            "boom",
            provider=MOCK_PROVIDER_NAME,
            model="mock-base-1",
            cost_usd=0.001,
        )


def test_provider_error_accepts_measured_zero_cost_with_elapsed() -> None:
    error = ProviderError(
        "boom",
        provider=MOCK_PROVIDER_NAME,
        model="mock-base-1",
        cost_usd=0.0,
        elapsed_ms=0,
    )
    assert error.cost_usd == 0.0
    assert error.elapsed_ms == 0


def test_provider_error_accepts_sanitized_transport_diagnostics() -> None:
    error = ProviderError(
        "boom",
        provider=MOCK_PROVIDER_NAME,
        model="mock-base-1",
        http_status=503,
        status_name="UNAVAILABLE",
    )

    assert error.http_status == 503
    assert error.status_name == "UNAVAILABLE"


@pytest.mark.parametrize("http_status", [99, 600, True, "503", 503.0])
def test_provider_error_rejects_invalid_http_status(http_status: object) -> None:
    with pytest.raises(ValidationError):
        ProviderError(
            "boom",
            provider=MOCK_PROVIDER_NAME,
            model="mock-base-1",
            http_status=http_status,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "status_name",
    ["", "lowercase", "WITH SPACE", "A" * 65, "UNAVAILABLE; DROP", 503],
)
def test_provider_error_rejects_unsafe_status_name(status_name: object) -> None:
    with pytest.raises(ValidationError):
        ProviderError(
            "boom",
            provider=MOCK_PROVIDER_NAME,
            model="mock-base-1",
            status_name=status_name,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Guard against accidentally treating a fixture rate as calibrated
# ---------------------------------------------------------------------------


def test_mock_fixture_rates_cannot_be_calibrated_without_a_calibration_artifact() -> None:
    with pytest.raises(ValidationError):
        RateEstimate(
            success_rate=0.9,
            rate_type=ScoreType.CALIBRATED_PROBABILITY,
            calibration_status=CalibrationStatus.NONE,
        )
