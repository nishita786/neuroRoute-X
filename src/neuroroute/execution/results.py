"""Typed outcomes for one provider action.

The execution layer never returns a bare answer or a bare exception. Every call
produces an :class:`ExecutionResult` that says whether it succeeded, which
stage it belongs to, how much budget it committed, what was measured, and what
went wrong. Estimated and actual costs are separate fields and are never merged.

A result is *not* a decision. It records what the execution layer did; the
controller decides what to do next.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import AnswerStage, FinishReason, ProviderFailureKind
from neuroroute.domain.models import CostEstimate
from neuroroute.errors import (
    ValidationError,
    validate_http_status,
    validate_status_name,
)
from neuroroute.providers.base import Completion


class ExecutionStatus(StrEnum):
    """Stable status of one provider action."""

    SUCCESS = "success"
    PROVIDER_FAILURE = "provider_failure"
    TIMEOUT = "timeout"
    BUDGET_REJECTED = "budget_rejected"
    COST_OVERSPEND = "cost_overspend"


class ExecutionFailureCode(StrEnum):
    """Stable machine-readable failure codes.

    Codes are part of the logged record. Add new values instead of renaming
    existing ones.
    """

    BUDGET_REJECTED = "budget_rejected"
    ACTUAL_COST_OVERSPEND = "actual_cost_overspend"
    PROVIDER_TIMEOUT = "provider_timeout"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_INVALID_OUTPUT = "provider_invalid_output"
    PROVIDER_RATE_LIMIT = "provider_rate_limit"
    PROVIDER_AUTH = "provider_auth"
    PROVIDER_INTERNAL = "provider_internal"
    PROVIDER_FINISHED_WITH_ERROR = "provider_finished_with_error"


_PROVIDER_FAILURE_CODES = frozenset(
    {
        ExecutionFailureCode.PROVIDER_UNAVAILABLE,
        ExecutionFailureCode.PROVIDER_INVALID_OUTPUT,
        ExecutionFailureCode.PROVIDER_RATE_LIMIT,
        ExecutionFailureCode.PROVIDER_AUTH,
        ExecutionFailureCode.PROVIDER_INTERNAL,
        ExecutionFailureCode.PROVIDER_FINISHED_WITH_ERROR,
    }
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: str, name: str) -> None:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class ExecutionFailure:
    """Why an execution did not produce a usable answer.

    ``retryable`` is a hint from the adapter, not a promise that a retry will be
    free. Every retry is a new cost record.

    ``provider_http_status`` and ``provider_status_name`` are optional, sanitized
    transport diagnostics carried over from the provider adapter. They are never
    raw SDK text, headers, request bodies, or response bodies.
    """

    code: ExecutionFailureCode
    message: str
    provider: str | None = None
    model: str | None = None
    provider_failure_kind: ProviderFailureKind | None = None
    retryable: bool = False
    provider_http_status: int | None = None
    provider_status_name: str | None = None

    def __post_init__(self) -> None:
        _require(
            isinstance(self.code, ExecutionFailureCode),
            "code must be an ExecutionFailureCode",
        )
        _text(self.message, "failure message")
        if self.provider is not None:
            _text(self.provider, "provider")
        if self.model is not None:
            _text(self.model, "model")
        if self.provider_failure_kind is not None:
            _require(
                isinstance(self.provider_failure_kind, ProviderFailureKind),
                "provider_failure_kind must be a ProviderFailureKind or None",
            )
        _require(isinstance(self.retryable, bool), "retryable must be bool")

        # ``ExecutionFailure`` is frozen, so normalized diagnostics must be
        # written back with ``object.__setattr__``. Validation is unchanged; the
        # normalized values simply replace the raw inputs (for example, a padded
        # provider status name is stored trimmed).
        http_status = validate_http_status(self.provider_http_status)
        status_name = validate_status_name(self.provider_status_name)
        object.__setattr__(self, "provider_http_status", http_status)
        object.__setattr__(self, "provider_status_name", status_name)


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Auditable outcome of one initial, repair or escalation call.

    Budget semantics:

    - ``budget`` is the ledger after the operation, as far as the ledger
      accepted it. On ``COST_OVERSPEND`` reconciliation was refused, so the
      reservation is still open and ``budget`` is the *reserved* state.
    - ``estimate`` is what the caller committed before the call.
    - ``actual`` is measured provider spend when known. ``None`` means
      unmeasured, not zero. On an unmeasured provider failure the reservation is
      deliberately left open instead of being released against an invented zero;
      ``reservation_id`` is returned so a later accounting step can settle it
      once the spend is known.

    ``completion`` is present when a provider returned a structurally valid
    completion for this stage, including the ``COST_OVERSPEND`` case where the
    work happened but the measured cost exceeded the budget. It is absent when
    no valid completion existed: budget rejection, invalid output, timeout, or
    a failed call that also overspent.
    """

    stage: AnswerStage
    status: ExecutionStatus
    budget: BudgetState
    estimate: CostEstimate
    completion: Completion | None = None
    actual: CostEstimate | None = None
    failure: ExecutionFailure | None = None
    reservation_id: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.stage, AnswerStage), "stage must be an AnswerStage")
        _require(isinstance(self.status, ExecutionStatus), "status must be an ExecutionStatus")
        _require(isinstance(self.budget, BudgetState), "budget must be a BudgetState")
        _require(isinstance(self.estimate, CostEstimate), "estimate must be a CostEstimate")

        if self.completion is not None:
            _require(
                isinstance(self.completion, Completion),
                "completion must be a Completion or None",
            )
            _require(
                self.completion.stage is self.stage,
                "completion stage must match the result stage",
            )
        if self.actual is not None:
            _require(isinstance(self.actual, CostEstimate), "actual must be a CostEstimate or None")
        if self.failure is not None:
            _require(
                isinstance(self.failure, ExecutionFailure),
                "failure must be an ExecutionFailure or None",
            )
        if self.reservation_id is not None:
            _text(self.reservation_id, "reservation_id")

        if self.status is ExecutionStatus.SUCCESS:
            _require(self.completion is not None, "success requires a completion")
            _require(self.actual is not None, "success requires measured actual cost")
            _require(self.failure is None, "success must not carry a failure")
            _require(self.reservation_id is not None, "success requires a reservation ID")
            _require(
                self.completion.finish_reason is not FinishReason.ERROR,
                "a completion with finish_reason=ERROR is not a success",
            )
            return

        _require(self.failure is not None, f"{self.status.value} requires a failure")
        assert self.failure is not None  # narrows the type for readers and checkers

        if self.status is ExecutionStatus.BUDGET_REJECTED:
            _require(self.completion is None, "budget rejection has no completion")
            _require(self.actual is None, "budget rejection has no measured cost")
            _require(self.reservation_id is None, "budget rejection never reserves budget")
            _require(
                self.failure.code is ExecutionFailureCode.BUDGET_REJECTED,
                "budget rejection must use the budget_rejected code",
            )
            _require(
                self.failure.provider_failure_kind is None,
                "budget rejection is not a provider failure",
            )
            return

        _require(self.reservation_id is not None, f"{self.status.value} requires a reservation ID")

        if self.status is ExecutionStatus.COST_OVERSPEND:
            _require(self.actual is not None, "cost overrun requires measured actual cost")
            _require(
                self.failure.code is ExecutionFailureCode.ACTUAL_COST_OVERSPEND,
                "cost overrun must use the actual_cost_overspend code",
            )
            return

        _require(self.completion is None, f"{self.status.value} has no usable completion")
        _require(
            self.failure.provider_failure_kind is not None,
            f"{self.status.value} requires a provider failure kind",
        )

        if self.status is ExecutionStatus.TIMEOUT:
            _require(
                self.failure.code is ExecutionFailureCode.PROVIDER_TIMEOUT,
                "timeout must use the provider_timeout code",
            )
            return

        _require(
            self.failure.code in _PROVIDER_FAILURE_CODES,
            "provider failure must use a provider failure code",
        )

    @property
    def ok(self) -> bool:
        """True only for a usable completion that settled inside budget."""

        return self.status is ExecutionStatus.SUCCESS

    @property
    def reservation_is_open(self) -> bool:
        """True when the ledger still holds this result's reservation."""

        return (
            self.reservation_id is not None
            and self.reservation_id in self.budget.open_reservation_ids
        )
