"""Challenge execution with hard budget accounting and honest failure mapping.

One already-selected verifier is run for one answer. The executor is
deliberately separate from :class:`~neuroroute.execution.orchestrator.ExecutionOrchestrator`:
provider actions return ``Completion`` values under an ``AnswerStage``, while a
challenger returns a :class:`~neuroroute.challengers.base.ChallengeResult` and
has no answer stage. Adding a challenge stage to the domain schema is out of
scope.

Accounting follows the existing ledger exactly: reserve before the call,
reconcile once with a *complete* actual ``CostEstimate``, and preserve the
pre-settlement state when measured cost overspends. There is no partial
reconciliation. Unknown-cost challengers are rejected by the registry before
execution, so the executor can always form a complete actual for the verifiers it
admits (local marginal API cost is known zero, and elapsed time is measured).

Timeout semantics are cooperative, not preemptive. ``asyncio.wait_for`` cannot
interrupt a coroutine that never yields, and the shipped math verifier is
synchronous inside its ``async def``. The executor measures wall-clock time
independently and records ``deadline_exceeded`` when such a verifier returns after
the configured deadline. It does **not** claim hard preemption.

Two failure modes are classified exactly:

- a challenger that raises ``TimeoutError`` itself is a checker error, not an
  executor deadline;
- a challenger that suppresses cancellation and returns a value after the
  deadline is rejected. Its verdict is discarded and never becomes evidence.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.registry import (
    ADMITTED_COST_BASES,
    ChallengeAvailability,
    EvidenceProjector,
    RegisteredChallenger,
)
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import EvidenceStatus
from neuroroute.domain.models import Answer, CostEstimate, EvidenceItem
from neuroroute.errors import BudgetExceeded, ValidationError

DEFAULT_CHALLENGE_TIMEOUT_S = 5.0
DEFAULT_CANCELLATION_GRACE_S = 1.0
DEFAULT_MAX_ANSWER_CHARS = 200_000


class ChallengeBudgetStatus(StrEnum):
    """How the reservation for one challenge ended.

    ``REJECTED`` means the verifier was never called. ``SETTLED`` means exactly
    one successful reconciliation. ``OVERSPEND`` means reconciliation was
    refused and the reservation is still open. ``OPEN_UNKNOWN_COST`` is the
    defensive state for a challenger whose actual cost cannot be represented;
    it is unreachable for the Phase 3.2 registry.
    """

    SETTLED = "settled"
    OPEN_UNKNOWN_COST = "open_unknown_cost"
    OVERSPEND = "overspend"
    REJECTED = "rejected"


class ChallengeFailureCode(StrEnum):
    """Stable machine-readable reason a challenge produced no trustworthy verdict."""

    TIMEOUT = "timeout"
    CHECKER_ERROR = "checker_error"
    INVALID_RESULT = "invalid_result"
    CANCELLATION_SUPPRESSED = "cancellation_suppressed"
    INPUT_TOO_LARGE = "input_too_large"
    BUDGET_REJECTED = "budget_rejected"
    UNSUPPORTED_COST_BASIS = "unsupported_cost_basis"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _finite_non_negative(value: float, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be numeric",
    )
    number = float(value)
    _require(math.isfinite(number), f"{name} must be finite")
    _require(number >= 0.0, f"{name} must be >= 0")
    return number


def _non_negative_int(value: int, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{name} must be a non-negative int",
    )
    return value


def _consume_task_result(task: asyncio.Future[Any]) -> None:
    """Retrieve an abandoned task's outcome so asyncio does not warn.

    Used only when a challenger ignored cancellation and is left running. The
    result is deliberately discarded: it cannot be trusted.
    """

    if task.cancelled():
        return
    task.exception()


@dataclass(frozen=True, slots=True)
class ChallengeFailure:
    """Why a challenge did not produce a trustworthy verdict.

    ``verification_status`` is always ``UNAVAILABLE``: a failure is "no signal",
    never a PASS and never a FAIL. ``discarded_verdict`` records a verdict that
    was thrown away because cancellation was suppressed; it is evidence of
    misbehaviour, not evidence about the answer.
    """

    code: ChallengeFailureCode
    message: str
    verification_status: EvidenceStatus
    timed_out: bool
    discarded_verdict: VerificationVerdict | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.code, ChallengeFailureCode), "code must be a ChallengeFailureCode")
        _require(
            isinstance(self.message, str) and self.message.strip() != "",
            "failure message must be a non-empty string",
        )
        _require(
            self.verification_status is EvidenceStatus.UNAVAILABLE,
            "a challenge failure must be UNAVAILABLE, never a passing or failing signal",
        )
        _require(isinstance(self.timed_out, bool), "timed_out must be bool")
        _require(
            self.discarded_verdict is None
            or isinstance(self.discarded_verdict, VerificationVerdict),
            "discarded_verdict must be a VerificationVerdict or None",
        )
        if self.code is ChallengeFailureCode.CANCELLATION_SUPPRESSED:
            _require(self.timed_out, "cancellation suppression implies an expired deadline")


@dataclass(frozen=True, slots=True)
class _Settlement:
    budget: BudgetState
    status: ChallengeBudgetStatus
    actual: CostEstimate | None
    overspend_usd: float
    overspend_ms: int


@dataclass(frozen=True, slots=True)
class ChallengeExecutionResult:
    """Auditable outcome of one challenge execution.

    Verification status and budget status are independent fields. A PASS verdict
    never hides an ``OVERSPEND``; both are preserved.
    """

    challenger: str
    challenger_version: str
    planning_cost: CostEstimate
    budget: BudgetState
    budget_status: ChallengeBudgetStatus
    actual_cost: CostEstimate | None
    reservation_id: str | None
    executor_elapsed_ms: int
    verification_latency_ms: int | None
    overspend_usd: float
    overspend_ms: int
    invoked: bool
    deadline_exceeded: bool
    challenge_result: ChallengeResult | None = None
    evidence: EvidenceItem | None = None
    failure: ChallengeFailure | None = None

    def __post_init__(self) -> None:
        _require(
            isinstance(self.challenger, str) and self.challenger.strip() != "",
            "challenger must be a non-empty string",
        )
        _require(
            isinstance(self.challenger_version, str) and self.challenger_version.strip() != "",
            "challenger_version must be a non-empty string",
        )
        _require(
            isinstance(self.planning_cost, CostEstimate),
            "planning_cost must be a CostEstimate",
        )
        _require(isinstance(self.budget, BudgetState), "budget must be a BudgetState")
        _require(
            isinstance(self.budget_status, ChallengeBudgetStatus),
            "budget_status must be a ChallengeBudgetStatus",
        )
        _require(
            self.actual_cost is None or isinstance(self.actual_cost, CostEstimate),
            "actual_cost must be a CostEstimate or None",
        )
        _require(
            self.reservation_id is None
            or (isinstance(self.reservation_id, str) and self.reservation_id.strip() != ""),
            "reservation_id must be a non-empty string or None",
        )
        _non_negative_int(self.executor_elapsed_ms, "executor_elapsed_ms")
        if self.verification_latency_ms is not None:
            _non_negative_int(self.verification_latency_ms, "verification_latency_ms")
        _finite_non_negative(self.overspend_usd, "overspend_usd")
        _non_negative_int(self.overspend_ms, "overspend_ms")
        _require(isinstance(self.invoked, bool), "invoked must be bool")
        _require(isinstance(self.deadline_exceeded, bool), "deadline_exceeded must be bool")
        _require(
            self.challenge_result is None or isinstance(self.challenge_result, ChallengeResult),
            "challenge_result must be a ChallengeResult or None",
        )
        _require(
            self.evidence is None or isinstance(self.evidence, EvidenceItem),
            "evidence must be an EvidenceItem or None",
        )
        _require(
            self.failure is None or isinstance(self.failure, ChallengeFailure),
            "failure must be a ChallengeFailure or None",
        )

        _require(
            (self.challenge_result is None) == (self.evidence is None),
            "evidence is projected iff a challenge result exists",
        )
        if self.challenge_result is not None:
            _require(
                self.verification_latency_ms == self.challenge_result.latency_ms,
                "verification_latency_ms must equal the recorded result latency",
            )
            _require(
                self.challenge_result.challenger == self.challenger
                and self.challenge_result.challenger_version == self.challenger_version,
                "recorded result identity must match the executed challenger",
            )
        else:
            _require(
                self.verification_latency_ms is None,
                "no result means no challenger-measured latency",
            )

        if self.budget_status is ChallengeBudgetStatus.REJECTED:
            _require(not self.invoked, "a rejected challenge was never invoked")
            _require(self.reservation_id is None, "a rejected challenge holds no reservation")
            _require(self.actual_cost is None, "a rejected challenge has no measured cost")
            _require(self.failure is not None, "a rejected challenge needs a reason")
            assert self.failure is not None  # narrows the type for readers and checkers
            _require(
                self.failure.code
                in {
                    ChallengeFailureCode.BUDGET_REJECTED,
                    ChallengeFailureCode.INPUT_TOO_LARGE,
                    ChallengeFailureCode.UNSUPPORTED_COST_BASIS,
                },
                "rejection must be a budget, input-size, or cost-basis rejection",
            )
            _require(
                self.overspend_usd == 0.0 and self.overspend_ms == 0,
                "a rejected challenge carries no overage",
            )
            return

        _require(self.invoked, f"{self.budget_status.value} implies the challenger was invoked")
        _require(self.reservation_id is not None, f"{self.budget_status.value} needs a reservation")

        if self.budget_status is ChallengeBudgetStatus.OVERSPEND:
            _require(
                self.actual_cost is not None,
                "an overspend records the attempted measured cost",
            )
            _require(
                self.reservation_is_open,
                "an overspend preserves the open reservation",
            )
            _require(
                self.overspend_usd > 0.0 or self.overspend_ms > 0,
                "an overspend must report a positive overage",
            )
            return

        _require(
            self.overspend_usd == 0.0 and self.overspend_ms == 0,
            f"{self.budget_status.value} must not carry an overage",
        )

        if self.budget_status is ChallengeBudgetStatus.OPEN_UNKNOWN_COST:
            _require(self.actual_cost is None, "unknown cost must stay unknown, not zero")
            _require(
                self.reservation_is_open,
                "unknown cost leaves the reservation open",
            )
            return

        _require(self.actual_cost is not None, "a settled challenge has measured cost")
        _require(
            not self.reservation_is_open,
            "a settled challenge has no open reservation",
        )

    @property
    def reservation_is_open(self) -> bool:
        """True when the ledger still holds this challenge's reservation."""

        return (
            self.reservation_id is not None
            and self.reservation_id in self.budget.open_reservation_ids
        )

    @property
    def verification_status(self) -> EvidenceStatus | None:
        return None if self.evidence is None else self.evidence.status


class ChallengeExecutor:
    """Runs one selected verifier under a cooperative deadline and a hard ledger."""

    def __init__(
        self,
        *,
        timeout_s: float = DEFAULT_CHALLENGE_TIMEOUT_S,
        cancellation_grace_s: float = DEFAULT_CANCELLATION_GRACE_S,
        max_answer_chars: int = DEFAULT_MAX_ANSWER_CHARS,
        projector: EvidenceProjector | None = None,
    ) -> None:
        _require(
            isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool),
            "timeout_s must be numeric",
        )
        _require(math.isfinite(float(timeout_s)), "timeout_s must be finite")
        _require(float(timeout_s) > 0.0, "timeout_s must be > 0")
        _require(
            isinstance(cancellation_grace_s, (int, float))
            and not isinstance(cancellation_grace_s, bool),
            "cancellation_grace_s must be numeric",
        )
        _require(
            math.isfinite(float(cancellation_grace_s)),
            "cancellation_grace_s must be finite",
        )
        _require(float(cancellation_grace_s) > 0.0, "cancellation_grace_s must be > 0")
        _require(
            isinstance(max_answer_chars, int)
            and not isinstance(max_answer_chars, bool)
            and max_answer_chars > 0,
            "max_answer_chars must be a positive int",
        )
        if projector is not None:
            _require(
                isinstance(projector, EvidenceProjector),
                "projector must be an EvidenceProjector",
            )

        self._timeout_s = float(timeout_s)
        self._cancellation_grace_s = float(cancellation_grace_s)
        self._max_answer_chars = max_answer_chars
        self._projector = EvidenceProjector() if projector is None else projector

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def max_answer_chars(self) -> int:
        return self._max_answer_chars

    async def run(
        self,
        *,
        registered: RegisteredChallenger,
        answer: Answer,
        context: VerificationContext,
        state: BudgetState,
    ) -> ChallengeExecutionResult:
        """Execute one challenge, or return why it was not executed."""

        _require(
            isinstance(registered, RegisteredChallenger),
            "registered must be a RegisteredChallenger",
        )
        _require(isinstance(answer, Answer), "answer must be an Answer")
        _require(isinstance(context, VerificationContext), "context must be a VerificationContext")
        _require(isinstance(state, BudgetState), "state must be a BudgetState")

        offer = registered.offer
        if offer.availability is not ChallengeAvailability.AVAILABLE:
            raise ValidationError(
                f"challenger {offer.challenger!r} is not available for execution"
            )
        _require(
            registered.challenger.applies_to(context.task_type) is True,
            "challenger does not apply to the verification context's task type",
        )
        if offer.cost_basis not in ADMITTED_COST_BASES:
            return self._rejected(
                registered,
                state,
                ChallengeFailure(
                    code=ChallengeFailureCode.UNSUPPORTED_COST_BASIS,
                    message=(
                        "challenge cost basis is not admitted for execution: "
                        f"{offer.cost_basis!r}"
                    ),
                    verification_status=EvidenceStatus.UNAVAILABLE,
                    timed_out=False,
                ),
            )

        if len(answer.text) > self._max_answer_chars:
            return self._rejected(
                registered,
                state,
                ChallengeFailure(
                    code=ChallengeFailureCode.INPUT_TOO_LARGE,
                    message=(
                        f"answer length {len(answer.text)} exceeds the "
                        f"{self._max_answer_chars}-character challenge limit"
                    ),
                    verification_status=EvidenceStatus.UNAVAILABLE,
                    timed_out=False,
                ),
            )

        feasible, reason = state.feasibility(offer.planning_cost)
        if not feasible:
            return self._rejected(
                registered,
                state,
                ChallengeFailure(
                    code=ChallengeFailureCode.BUDGET_REJECTED,
                    message=f"challenge estimate exceeds the remaining budget: {reason}",
                    verification_status=EvidenceStatus.UNAVAILABLE,
                    timed_out=False,
                ),
            )

        try:
            reserved, reservation_id = state.reserve(offer.planning_cost)
        except BudgetExceeded as exc:
            return self._rejected(
                registered,
                state,
                ChallengeFailure(
                    code=ChallengeFailureCode.BUDGET_REJECTED,
                    message=f"challenge reservation exceeds the remaining budget: {exc}",
                    verification_status=EvidenceStatus.UNAVAILABLE,
                    timed_out=False,
                ),
            )

        result, failure, elapsed_ms, deadline_exceeded = await self._invoke(
            registered=registered,
            answer=answer,
            context=context,
        )

        if failure is None:
            failure = self._validate_result(registered, result)
            if failure is not None:
                result = None

        if failure is not None and failure.code is ChallengeFailureCode.CANCELLATION_SUPPRESSED:
            # Never trust a verdict produced after cancellation was requested.
            effective: ChallengeResult | None = None
        elif failure is not None and failure.code in {
            ChallengeFailureCode.TIMEOUT,
            ChallengeFailureCode.CHECKER_ERROR,
        }:
            # The verifier was invoked and produced no verdict. Record
            # "UNAVAILABLE" without inventing a PASS or a FAIL.
            effective = self._synthesized_result(registered, failure, elapsed_ms)
        elif failure is not None:
            # INVALID_RESULT: the shape itself is untrustworthy, so no result and
            # no evidence are emitted. The failure is the whole record.
            effective = None
        else:
            effective = result

        if effective is not None:
            actual: CostEstimate | None = CostEstimate(
                usd=effective.cost_usd,
                latency_ms=effective.latency_ms,
            )
        else:
            actual = self._measured_actual(offer.cost_basis, elapsed_ms)

        settlement = self._settle(
            reserved=reserved,
            reservation_id=reservation_id,
            actual=actual,
        )
        evidence = None if effective is None else self._projector.project(effective)

        return ChallengeExecutionResult(
            challenger=offer.challenger,
            challenger_version=offer.challenger_version,
            planning_cost=offer.planning_cost,
            budget=settlement.budget,
            budget_status=settlement.status,
            actual_cost=settlement.actual,
            reservation_id=reservation_id,
            executor_elapsed_ms=elapsed_ms,
            verification_latency_ms=None if effective is None else effective.latency_ms,
            overspend_usd=settlement.overspend_usd,
            overspend_ms=settlement.overspend_ms,
            invoked=True,
            deadline_exceeded=deadline_exceeded,
            challenge_result=effective,
            evidence=evidence,
            failure=failure,
        )

    async def _invoke(
        self,
        *,
        registered: RegisteredChallenger,
        answer: Answer,
        context: VerificationContext,
    ) -> tuple[ChallengeResult | None, ChallengeFailure | None, int, bool]:
        """Call ``verify`` once and classify how it ended.

        Returns ``(result, failure, elapsed_ms, deadline_exceeded)``. Exactly one
        of ``result``/``failure`` is non-``None``.
        """

        started = time.perf_counter()

        def elapsed_ms() -> int:
            return max(0, int((time.perf_counter() - started) * 1000))

        try:
            coroutine = registered.challenger.verify(answer, context)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return (
                None,
                self._checker_error(f"challenger raised {type(exc).__name__} before awaiting"),
                elapsed_ms(),
                False,
            )

        try:
            task: asyncio.Task[ChallengeResult] = asyncio.ensure_future(coroutine)
        except TypeError:
            close = getattr(coroutine, "close", None)
            if callable(close):
                close()
            return (
                None,
                self._checker_error("challenger.verify did not return an awaitable"),
                elapsed_ms(),
                False,
            )

        try:
            completed = await asyncio.wait_for(
                asyncio.shield(task),
                timeout=self._timeout_s,
            )
        except asyncio.CancelledError:
            task.cancel()
            task.add_done_callback(_consume_task_result)
            raise
        except TimeoutError:
            if task.done():
                # The exception came from the challenger, not from wait_for's
                # deadline. A challenger-raised TimeoutError is a checker error.
                finished, failure = self._classify_finished_task(task)
                # A value that arrives at the deadline boundary is still usable;
                # an exception is a checker error, not an executor timeout.
                return finished, failure, elapsed_ms(), failure is None

            failure = await self._cancel_after_deadline(task)
            return None, failure, elapsed_ms(), True
        except Exception as exc:
            return (
                None,
                self._checker_error(f"challenger raised {type(exc).__name__}"),
                elapsed_ms(),
                False,
            )

        elapsed = elapsed_ms()
        exceeded = (time.perf_counter() - started) > self._timeout_s
        return completed, None, elapsed, exceeded

    def _classify_finished_task(
        self,
        task: asyncio.Task[ChallengeResult],
    ) -> tuple[ChallengeResult | None, ChallengeFailure | None]:
        """Classify a task that finished at the moment the deadline handler ran."""

        if task.cancelled():
            return None, self._checker_error("challenger task was cancelled before completing")

        exception = task.exception()
        if exception is not None:
            return (
                None,
                self._checker_error(f"challenger raised {type(exception).__name__}"),
            )

        # It completed with a value. No cancellation was requested of this task,
        # so the value is usable; the caller records the wall-clock overrun.
        return task.result(), None

    async def _cancel_after_deadline(
        self,
        task: asyncio.Task[ChallengeResult],
    ) -> ChallengeFailure:
        """Cancel a genuinely overdue task and classify its reaction.

        A clean cancellation is a timeout. A challenger that returns a value or
        raises after cancellation was requested has suppressed cancellation, and
        its output is discarded.
        """

        task.cancel()
        try:
            await asyncio.wait_for(task, timeout=self._cancellation_grace_s)
        except TimeoutError:
            # Still running after the grace period. It cannot be killed from
            # here; detach it and report the misbehaviour instead of trusting it.
            task.add_done_callback(_consume_task_result)
            return ChallengeFailure(
                code=ChallengeFailureCode.CANCELLATION_SUPPRESSED,
                message="challenger ignored cancellation and is still running",
                verification_status=EvidenceStatus.UNAVAILABLE,
                timed_out=True,
            )
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                task.cancel()
                raise
            return ChallengeFailure(
                code=ChallengeFailureCode.TIMEOUT,
                message="challenger did not complete before the challenge deadline",
                verification_status=EvidenceStatus.UNAVAILABLE,
                timed_out=True,
            )
        except Exception as exc:
            return ChallengeFailure(
                code=ChallengeFailureCode.CANCELLATION_SUPPRESSED,
                message=(
                    "challenger raised "
                    f"{type(exc).__name__} after cancellation was requested"
                ),
                verification_status=EvidenceStatus.UNAVAILABLE,
                timed_out=True,
            )
        else:
            value = task.result()
            discarded = (
                value.verdict if isinstance(value, ChallengeResult) else None
            )
            return ChallengeFailure(
                code=ChallengeFailureCode.CANCELLATION_SUPPRESSED,
                message="challenger returned a result after cancellation was requested",
                verification_status=EvidenceStatus.UNAVAILABLE,
                timed_out=True,
                discarded_verdict=discarded,
            )

    def _validate_result(
        self,
        registered: RegisteredChallenger,
        result: ChallengeResult | None,
    ) -> ChallengeFailure | None:
        if not isinstance(result, ChallengeResult):
            return ChallengeFailure(
                code=ChallengeFailureCode.INVALID_RESULT,
                message="challenger did not return a ChallengeResult",
                verification_status=EvidenceStatus.UNAVAILABLE,
                timed_out=False,
            )
        if (result.challenger, result.challenger_version) != registered.identity:
            return ChallengeFailure(
                code=ChallengeFailureCode.INVALID_RESULT,
                message="challenger result identity does not match the executed challenger",
                verification_status=EvidenceStatus.UNAVAILABLE,
                timed_out=False,
            )
        return None

    def _synthesized_result(
        self,
        registered: RegisteredChallenger,
        failure: ChallengeFailure,
        elapsed_ms: int,
    ) -> ChallengeResult:
        """Record "no verdict" for a failure without inventing a verdict."""

        reason = (
            VerificationReason.TIMEOUT
            if failure.code is ChallengeFailureCode.TIMEOUT
            else VerificationReason.CHECKER_ERROR
        )
        return ChallengeResult(
            challenger=registered.offer.challenger,
            challenger_version=registered.offer.challenger_version,
            verdict=VerificationVerdict.INCONCLUSIVE,
            reason=reason,
            score=None,
            detail={},
            latency_ms=elapsed_ms,
            cost_usd=0.0,
        )

    def _measured_actual(self, cost_basis: str, elapsed_ms: int) -> CostEstimate | None:
        """Form a complete actual cost, or ``None`` when USD is genuinely unknown.

        Admitted challengers have a known zero marginal USD cost, so elapsed time
        completes the estimate. A non-admitted cost basis must never be filled in
        with a fabricated zero.
        """

        if cost_basis not in ADMITTED_COST_BASES:
            return None
        return CostEstimate(usd=0.0, latency_ms=elapsed_ms)

    def _settle(
        self,
        *,
        reserved: BudgetState,
        reservation_id: str,
        actual: CostEstimate | None,
    ) -> _Settlement:
        """Settle exactly once, or surface why settlement did not happen."""

        if actual is None:
            return _Settlement(
                budget=reserved,
                status=ChallengeBudgetStatus.OPEN_UNKNOWN_COST,
                actual=None,
                overspend_usd=0.0,
                overspend_ms=0,
            )

        try:
            settled = reserved.reconcile(reservation_id, actual)
        except BudgetExceeded as exc:
            return _Settlement(
                budget=reserved,
                status=ChallengeBudgetStatus.OVERSPEND,
                actual=actual,
                overspend_usd=_finite_non_negative(exc.usd_over, "usd_over"),
                overspend_ms=_non_negative_int(exc.ms_over, "ms_over"),
            )

        return _Settlement(
            budget=settled,
            status=ChallengeBudgetStatus.SETTLED,
            actual=actual,
            overspend_usd=0.0,
            overspend_ms=0,
        )

    def _rejected(
        self,
        registered: RegisteredChallenger,
        state: BudgetState,
        failure: ChallengeFailure,
    ) -> ChallengeExecutionResult:
        return ChallengeExecutionResult(
            challenger=registered.offer.challenger,
            challenger_version=registered.offer.challenger_version,
            planning_cost=registered.offer.planning_cost,
            budget=state,
            budget_status=ChallengeBudgetStatus.REJECTED,
            actual_cost=None,
            reservation_id=None,
            executor_elapsed_ms=0,
            verification_latency_ms=None,
            overspend_usd=0.0,
            overspend_ms=0,
            invoked=False,
            deadline_exceeded=False,
            challenge_result=None,
            evidence=None,
            failure=failure,
        )

    def _checker_error(self, message: str) -> ChallengeFailure:
        return ChallengeFailure(
            code=ChallengeFailureCode.CHECKER_ERROR,
            message=message,
            verification_status=EvidenceStatus.UNAVAILABLE,
            timed_out=False,
        )


__all__ = [
    "DEFAULT_CANCELLATION_GRACE_S",
    "DEFAULT_CHALLENGE_TIMEOUT_S",
    "DEFAULT_MAX_ANSWER_CHARS",
    "ChallengeBudgetStatus",
    "ChallengeExecutionResult",
    "ChallengeExecutor",
    "ChallengeFailure",
    "ChallengeFailureCode",
]
