"""Deterministic mock providers for tests and offline wiring.

These are **not language models**. They return fixed, clearly labelled text and
fixed accounting values so the execution layer can be tested without a network
call, an API key, a GPU, or randomness.

Honesty rules enforced here:

- every mock model name starts with ``mock-``;
- every answer starts with ``[mock ...]``;
- token counts, latency and cost are configured fixture values, not
  measurements of any real system;
- a failure is raised only when explicitly configured;
- identical requests produce identical results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from neuroroute.domain.enums import (
    AnswerStage,
    FinishReason,
    ModelTier,
    ProviderFailureKind,
)
from neuroroute.domain.models import ModelRef
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.providers.base import (
    Completion,
    EscalationRequest,
    InitialAnswerRequest,
    RepairRequest,
)

MOCK_PROVIDER_NAME = "deterministic-mock"
MOCK_MODEL_PREFIX = "mock-"

DEFAULT_BASE_MODEL = ModelRef(name="mock-base-1", tier=ModelTier.BASE)
DEFAULT_STRONG_MODEL = ModelRef(name="mock-strong-1", tier=ModelTier.STRONG)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _non_negative_int(value: int, name: str) -> None:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{name} must be int",
    )
    _require(value >= 0, f"{name} must be >= 0")


def mock_model(
    name: str,
    *,
    tier: ModelTier = ModelTier.BASE,
    quantization: str | None = None,
) -> ModelRef:
    """Build a ``ModelRef`` that is structurally marked as a mock."""

    _require(
        isinstance(name, str) and name.startswith(MOCK_MODEL_PREFIX),
        f"mock model names must start with {MOCK_MODEL_PREFIX!r}",
    )
    return ModelRef(name=name, tier=tier, quantization=quantization)


@dataclass(frozen=True, slots=True)
class MockBehavior:
    """Configured output and accounting for one mock provider.

    Values are fixtures, not observations. ``latency_ms`` simulates a provider
    latency so timeout and budget paths can be exercised deterministically; it
    must never be reported as a real benchmark number.

    ``failure`` scripts a raised ``ProviderError``. ``failure_cost_usd`` is the
    spend the mock *claims* the failed call incurred. ``None`` means "unknown",
    which the execution layer must not treat as zero.
    """

    model: ModelRef
    tokens_in: int = 8
    tokens_out: int = 16
    latency_ms: int = 25
    cost_usd: float = 0.0
    failure: ProviderFailureKind | None = None
    failure_cost_usd: float | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.model, ModelRef), "model must be a ModelRef")
        _require(
            self.model.name.startswith(MOCK_MODEL_PREFIX),
            f"mock model names must start with {MOCK_MODEL_PREFIX!r}",
        )
        _non_negative_int(self.tokens_in, "tokens_in")
        _non_negative_int(self.tokens_out, "tokens_out")
        _non_negative_int(self.latency_ms, "latency_ms")
        _require(
            isinstance(self.cost_usd, (int, float)) and not isinstance(self.cost_usd, bool),
            "cost_usd must be numeric",
        )
        _require(math.isfinite(float(self.cost_usd)), "cost_usd must be finite")
        _require(float(self.cost_usd) >= 0.0, "cost_usd must be >= 0")
        if self.failure is not None:
            _require(
                isinstance(self.failure, ProviderFailureKind),
                "failure must be a ProviderFailureKind or None",
            )
        if self.failure_cost_usd is not None:
            _require(
                isinstance(self.failure_cost_usd, (int, float))
                and not isinstance(self.failure_cost_usd, bool),
                "failure_cost_usd must be numeric or None",
            )
            _require(
                math.isfinite(float(self.failure_cost_usd)),
                "failure_cost_usd must be finite",
            )
            _require(float(self.failure_cost_usd) >= 0.0, "failure_cost_usd must be >= 0")
        _require(
            self.failure_cost_usd is None or self.failure is not None,
            "failure_cost_usd is only meaningful when failure is configured",
        )


def _raise_if_configured(behavior: MockBehavior, stage: AnswerStage) -> None:
    if behavior.failure is None:
        return
    raise ProviderError(
        f"mock {stage.value} provider configured to fail with {behavior.failure.value}",
        provider=MOCK_PROVIDER_NAME,
        model=behavior.model.name,
        kind=behavior.failure,
        elapsed_ms=behavior.latency_ms,
        cost_usd=behavior.failure_cost_usd,
    )


def _complete(behavior: MockBehavior, stage: AnswerStage, text: str) -> Completion:
    return Completion(
        text=text,
        model=behavior.model,
        stage=stage,
        tokens_in=behavior.tokens_in,
        tokens_out=behavior.tokens_out,
        latency_ms=behavior.latency_ms,
        cost_usd=behavior.cost_usd,
        finish_reason=FinishReason.STOP,
    )


class _BaseMock:
    """Shared behaviour; subclasses expose exactly one protocol method."""

    _stage: AnswerStage
    _default_model: ModelRef

    def __init__(self, behavior: MockBehavior | None = None) -> None:
        if behavior is None:
            behavior = MockBehavior(model=self._default_model)
        _require(isinstance(behavior, MockBehavior), "behavior must be a MockBehavior")
        _require(
            behavior.model.tier is self._expected_tier,
            f"{type(self).__name__} requires a {self._expected_tier.value} mock model",
        )
        self._behavior = behavior

    @property
    def behavior(self) -> MockBehavior:
        """The configured fixture, exposed read-only for test assertions."""

        return self._behavior


class MockInitialProvider(_BaseMock):
    """Deterministic first answer."""

    _stage = AnswerStage.INITIAL
    _default_model = DEFAULT_BASE_MODEL
    _expected_tier = ModelTier.BASE

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        _require(
            isinstance(request, InitialAnswerRequest),
            "request must be an InitialAnswerRequest",
        )
        _raise_if_configured(self._behavior, self._stage)
        return _complete(
            self._behavior,
            self._stage,
            f"[mock initial answer] {request.query}",
        )


class MockRepairProvider(_BaseMock):
    """Deterministic repair that echoes the critique it was given."""

    _stage = AnswerStage.REPAIR
    _default_model = replace(DEFAULT_BASE_MODEL, name="mock-base-repair-1")
    _expected_tier = ModelTier.BASE

    async def repair(self, request: RepairRequest) -> Completion:
        _require(isinstance(request, RepairRequest), "request must be a RepairRequest")
        _raise_if_configured(self._behavior, self._stage)
        return _complete(
            self._behavior,
            self._stage,
            f"[mock repair] {request.prior.text} || critique: {request.critique}",
        )


class MockEscalationProvider(_BaseMock):
    """Deterministic escalation that records why it was requested."""

    _stage = AnswerStage.ESCALATION
    _default_model = DEFAULT_STRONG_MODEL
    _expected_tier = ModelTier.STRONG

    async def escalate(self, request: EscalationRequest) -> Completion:
        _require(isinstance(request, EscalationRequest), "request must be an EscalationRequest")
        _raise_if_configured(self._behavior, self._stage)
        return _complete(
            self._behavior,
            self._stage,
            f"[mock escalation] {request.prior.text} || reason: {request.reason}",
        )
