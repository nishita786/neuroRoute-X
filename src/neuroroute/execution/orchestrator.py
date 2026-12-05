"""Minimal execution orchestrator for one provider action at a time.

This is deliberately **not** the decision loop. It does not call the
controller, run challengers, retry, or choose between actions. Its only job is
to execute an action the caller has already chosen, with hard budget
accounting and a typed result.

Flow for every call:

1. reject immediately if the estimate does not fit the remaining budget;
2. reserve the estimate in the immutable ledger;
3. await the provider under a wall-clock timeout;
4. settle the reservation with measured cost, or record why it stays open.

Provider failures are mapped to results, not swallowed: a failed verifier or
model is never treated as evidence that an answer was correct.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import (
    AnswerStage,
    FinishReason,
    ProviderFailureKind,
)
from neuroroute.domain.models import CostEstimate
from neuroroute.errors import BudgetExceeded, ProviderError, ValidationError
from neuroroute.execution.results import (
    ExecutionFailure,
    ExecutionFailureCode,
    ExecutionResult,
    ExecutionStatus,
)
from neuroroute.providers.base import (
    Completion,
    EscalationProvider,
    EscalationRequest,
    InitialAnswerProvider,
    InitialAnswerRequest,
    RepairProvider,
    RepairRequest,
)

DEFAULT_TIMEOUT_S = 30.0

_KIND_TO_CODE: dict[ProviderFailureKind, ExecutionFailureCode] = {
    ProviderFailureKind.TIMEOUT: ExecutionFailureCode.PROVIDER_TIMEOUT,
    ProviderFailureKind.UNAVAILABLE: ExecutionFailureCode.PROVIDER_UNAVAILABLE,
    ProviderFailureKind.INVALID_OUTPUT: ExecutionFailureCode.PROVIDER_INVALID_OUTPUT,
    ProviderFailureKind.RATE_LIMIT: ExecutionFailureCode.PROVIDER_RATE_LIMIT,
    ProviderFailureKind.AUTH: ExecutionFailureCode.PROVIDER_AUTH,
    ProviderFailureKind.INTERNAL: ExecutionFailureCode.PROVIDER_INTERNAL,
}

_RETRYABLE_KINDS = frozenset(
    {
        ProviderFailureKind.TIMEOUT,
        ProviderFailureKind.UNAVAILABLE,
        ProviderFailureKind.RATE_LIMIT,
    }
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _require_provider(obj: object, method: str, label: str) -> None:
    if not callable(getattr(obj, method, None)):
        raise ValidationError(
            f"{label} must implement an async {method}(request) -> Completion method"
        )


class ExecutionOrchestrator:
    """Constructor-injected executor for initial, repair and escalation calls.

    Providers are injected separately so a test or a future configuration can
    assign different adapters to each action. The orchestrator never creates a
    provider, reads configuration, or falls back to another provider.
    """

    def __init__(
        self,
        *,
        initial: InitialAnswerProvider,
        repair: RepairProvider,
        escalation: EscalationProvider,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        _require_provider(initial, "generate", "initial provider")
        _require_provider(repair, "repair", "repair provider")
        _require_provider(escalation, "escalate", "escalation provider")

        _require(
            isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool),
            "timeout_s must be numeric",
        )
        _require(math.isfinite(float(timeout_s)), "timeout_s must be finite")
        _require(float(timeout_s) > 0.0, "timeout_s must be > 0")

        self._initial = initial
        self._repair = repair
        self._escalation = escalation
        self._timeout_s = float(timeout_s)

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    async def generate_initial(
        self,
        request: InitialAnswerRequest,
        *,
        state: BudgetState,
        estimate: CostEstimate,
    ) -> ExecutionResult:
        _require(
            isinstance(request, InitialAnswerRequest),
            "request must be an InitialAnswerRequest",
        )
        return await self._run(
            stage=AnswerStage.INITIAL,
            state=state,
            estimate=estimate,
            invoke=lambda: self._initial.generate(request),
        )

    async def repair(
        self,
        request: RepairRequest,
        *,
        state: BudgetState,
        estimate: CostEstimate,
    ) -> ExecutionResult:
        _require(isinstance(request, RepairRequest), "request must be a RepairRequest")
        return await self._run(
            stage=AnswerStage.REPAIR,
            state=state,
            estimate=estimate,
            invoke=lambda: self._repair.repair(request),
        )

    async def escalate(
        self,
        request: EscalationRequest,
        *,
        state: BudgetState,
        estimate: CostEstimate,
    ) -> ExecutionResult:
        _require(isinstance(request, EscalationRequest), "request must be an EscalationRequest")
        return await self._run(
            stage=AnswerStage.ESCALATION,
            state=state,
            estimate=estimate,
            invoke=lambda: self._escalation.escalate(request),
        )

    async def _run(
        self,
        *,
        stage: AnswerStage,
        state: BudgetState,
        estimate: CostEstimate,
        invoke: Callable[[], Awaitable[Completion]],
    ) -> ExecutionResult:
        _require(isinstance(state, BudgetState), "state must be a BudgetState")
        _require(isinstance(estimate, CostEstimate), "estimate must be a CostEstimate")

        feasible, reason = state.feasibility(estimate)
        if not feasible:
            return ExecutionResult(
                stage=stage,
                status=ExecutionStatus.BUDGET_REJECTED,
                budget=state,
                estimate=estimate,
                failure=ExecutionFailure(
                    code=ExecutionFailureCode.BUDGET_REJECTED,
                    message=f"estimated action exceeds remaining budget: {reason or 'unknown'}",
                    retryable=False,
                ),
            )

        try:
            reserved, reservation_id = state.reserve(estimate)
        except BudgetExceeded as exc:
            return ExecutionResult(
                stage=stage,
                status=ExecutionStatus.BUDGET_REJECTED,
                budget=state,
                estimate=estimate,
                failure=ExecutionFailure(
                    code=ExecutionFailureCode.BUDGET_REJECTED,
                    message=f"estimated action exceeds remaining budget: {exc}",
                    retryable=False,
                ),
            )

        try:
            completion = await asyncio.wait_for(invoke(), timeout=self._timeout_s)
        except TimeoutError:
            return self._provider_failure(
                stage=stage,
                reserved=reserved,
                estimate=estimate,
                reservation_id=reservation_id,
                kind=ProviderFailureKind.TIMEOUT,
                message=f"provider call exceeded the {self._timeout_s:g}s execution timeout",
            )
        except ProviderError as exc:
            return self._provider_failure(
                stage=stage,
                reserved=reserved,
                estimate=estimate,
                reservation_id=reservation_id,
                kind=exc.kind,
                message=str(exc),
                provider=exc.provider,
                model=exc.model,
                elapsed_ms=exc.elapsed_ms,
                cost_usd=exc.cost_usd,
                http_status=exc.http_status,
                status_name=exc.status_name,
            )

        if not isinstance(completion, Completion):
            return self._provider_failure(
                stage=stage,
                reserved=reserved,
                estimate=estimate,
                reservation_id=reservation_id,
                kind=ProviderFailureKind.INVALID_OUTPUT,
                message=f"provider returned {type(completion).__name__}, expected Completion",
            )

        if completion.stage is not stage:
            return self._provider_failure(
                stage=stage,
                reserved=reserved,
                estimate=estimate,
                reservation_id=reservation_id,
                kind=ProviderFailureKind.INVALID_OUTPUT,
                message=(
                    f"provider returned stage {completion.stage.value}, "
                    f"expected {stage.value}"
                ),
                model=completion.model.name,
                elapsed_ms=completion.latency_ms,
                cost_usd=completion.cost_usd,
            )

        if completion.text.strip() == "":
            return self._provider_failure(
                stage=stage,
                reserved=reserved,
                estimate=estimate,
                reservation_id=reservation_id,
                kind=ProviderFailureKind.INVALID_OUTPUT,
                message="provider returned empty answer text",
                model=completion.model.name,
                elapsed_ms=completion.latency_ms,
                cost_usd=completion.cost_usd,
            )

        if completion.finish_reason is FinishReason.ERROR:
            return self._provider_failure(
                stage=stage,
                reserved=reserved,
                estimate=estimate,
                reservation_id=reservation_id,
                kind=ProviderFailureKind.INTERNAL,
                code=ExecutionFailureCode.PROVIDER_FINISHED_WITH_ERROR,
                message="provider reported finish_reason=ERROR",
                model=completion.model.name,
                elapsed_ms=completion.latency_ms,
                cost_usd=completion.cost_usd,
            )

        actual = CostEstimate(
            usd=completion.cost_usd,
            latency_ms=completion.latency_ms,
        )
        try:
            settled = reserved.reconcile(reservation_id, actual)
        except BudgetExceeded as exc:
            return ExecutionResult(
                stage=stage,
                status=ExecutionStatus.COST_OVERSPEND,
                budget=reserved,
                estimate=estimate,
                completion=completion,
                actual=actual,
                failure=ExecutionFailure(
                    code=ExecutionFailureCode.ACTUAL_COST_OVERSPEND,
                    message=(
                        f"measured cost exceeded the declared budget by "
                        f"${exc.usd_over:.6f} / {exc.ms_over} ms; "
                        "the external spend must be logged"
                    ),
                    model=completion.model.name,
                    retryable=False,
                ),
                reservation_id=reservation_id,
            )

        return ExecutionResult(
            stage=stage,
            status=ExecutionStatus.SUCCESS,
            budget=settled,
            estimate=estimate,
            completion=completion,
            actual=actual,
            reservation_id=reservation_id,
        )

    def _provider_failure(
        self,
        *,
        stage: AnswerStage,
        reserved: BudgetState,
        estimate: CostEstimate,
        reservation_id: str,
        kind: ProviderFailureKind,
        message: str,
        code: ExecutionFailureCode | None = None,
        provider: str | None = None,
        model: str | None = None,
        elapsed_ms: int | None = None,
        cost_usd: float | None = None,
        http_status: int | None = None,
        status_name: str | None = None,
    ) -> ExecutionResult:
        status = (
            ExecutionStatus.TIMEOUT
            if kind is ProviderFailureKind.TIMEOUT
            else ExecutionStatus.PROVIDER_FAILURE
        )
        failure = ExecutionFailure(
            code=code if code is not None else _KIND_TO_CODE[kind],
            message=message,
            provider=provider,
            model=model,
            provider_failure_kind=kind,
            retryable=kind in _RETRYABLE_KINDS,
            provider_http_status=http_status,
            provider_status_name=status_name,
        )

        if cost_usd is None:
            # Unmeasured spend is not zero. Keep the reservation committed.
            return ExecutionResult(
                stage=stage,
                status=status,
                budget=reserved,
                estimate=estimate,
                failure=failure,
                reservation_id=reservation_id,
            )

        if elapsed_ms is None:
            # ProviderError enforces this pairing, but keep the invariant local.
            raise ValidationError("a measured failure cost requires elapsed_ms")

        actual = CostEstimate(usd=cost_usd, latency_ms=elapsed_ms)
        try:
            settled = reserved.reconcile(reservation_id, actual)
        except BudgetExceeded as exc:
            return ExecutionResult(
                stage=stage,
                status=ExecutionStatus.COST_OVERSPEND,
                budget=reserved,
                estimate=estimate,
                actual=actual,
                failure=ExecutionFailure(
                    code=ExecutionFailureCode.ACTUAL_COST_OVERSPEND,
                    message=(
                        f"a failed provider call still exceeded the budget by "
                        f"${exc.usd_over:.6f} / {exc.ms_over} ms; "
                        f"original failure: {message}"
                    ),
                    provider=provider,
                    model=model,
                    provider_failure_kind=kind,
                    retryable=False,
                    provider_http_status=http_status,
                    provider_status_name=status_name,
                ),
                reservation_id=reservation_id,
            )

        return ExecutionResult(
            stage=stage,
            status=status,
            budget=settled,
            estimate=estimate,
            actual=actual,
            failure=failure,
            reservation_id=reservation_id,
        )
