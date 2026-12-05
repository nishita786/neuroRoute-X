"""Unit tests for the Phase 3.2 challenge executor.

All tests are offline. Fake challengers are explicit test fixtures; they do not
prove anything about real verification or execution safety. The executor never
executes candidate code and never makes a network call.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.code import CodeChallenger
from neuroroute.challengers.registry import (
    ChallengeAvailability,
    RegisteredChallenger,
    default_registry,
)
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import AnswerStage, EvidenceStatus, ModelTier, TaskType
from neuroroute.domain.models import Answer, Budget, CostEstimate, ModelRef
from neuroroute.errors import ValidationError
from neuroroute.execution.challenge import (
    ChallengeBudgetStatus,
    ChallengeExecutionResult,
    ChallengeExecutor,
    ChallengeFailureCode,
)

EXECUTOR_SOURCE = (
    Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "execution" / "challenge.py"
)

MODEL = ModelRef(name="mock-base-1", tier=ModelTier.BASE)


def make_answer(text: str = "Answer: 4") -> Answer:
    return Answer(text=text, model=MODEL, stage=AnswerStage.INITIAL)


def math_context() -> VerificationContext:
    return VerificationContext(query="What is 2 + 2?", task_type=TaskType.MATH)


def make_result(
    verdict: VerificationVerdict = VerificationVerdict.VERIFIED,
    reason: VerificationReason = VerificationReason.EXACT_MATCH,
    *,
    challenger: str = "fake_challenger",
    version: str = "v1",
    latency_ms: int = 1,
    cost_usd: float = 0.0,
) -> ChallengeResult:
    score = {
        VerificationVerdict.VERIFIED: 1.0,
        VerificationVerdict.CONTRADICTED: 0.0,
        VerificationVerdict.INCONCLUSIVE: None,
    }[verdict]
    return ChallengeResult(
        challenger=challenger,
        challenger_version=version,
        verdict=verdict,
        reason=reason,
        score=score,
        detail={},
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )


def budget_state(*, usd: float = 1.0, ms: int = 1000) -> BudgetState:
    return BudgetState(budget=Budget(max_usd=usd, max_ms=ms))


def registered(
    challenger: Any,
    *,
    planning_ms: int = 5,
    planning_usd: float = 0.0,
) -> RegisteredChallenger:
    base = default_registry().offers_for(TaskType.MATH)[0]
    offer = replace(
        base,
        challenger=challenger.name,
        challenger_version=challenger.version,
        planning_cost=CostEstimate(usd=planning_usd, latency_ms=planning_ms),
    )
    return RegisteredChallenger(offer=offer, challenger=challenger)


class FakeChallenger:
    """Configurable async verifier used only in tests."""

    name = "fake_challenger"
    version = "v1"

    def __init__(self, action) -> None:
        self._action = action
        self.calls = 0

    def applies_to(self, task_type: TaskType) -> bool:
        return task_type is TaskType.MATH

    async def verify(self, answer: Answer, context: VerificationContext) -> ChallengeResult:
        self.calls += 1
        return await self._action()


def returning(result: ChallengeResult) -> FakeChallenger:
    async def action() -> ChallengeResult:
        return result

    return FakeChallenger(action)


def running(function) -> FakeChallenger:
    async def action() -> ChallengeResult:
        value = function()
        if asyncio.iscoroutine(value):
            return await value
        return value

    return FakeChallenger(action)


def execute(
    executor: ChallengeExecutor,
    entry: RegisteredChallenger,
    *,
    state: BudgetState | None = None,
    answer: Answer | None = None,
    context: VerificationContext | None = None,
) -> ChallengeExecutionResult:
    return asyncio.run(
        executor.run(
            registered=entry,
            answer=make_answer() if answer is None else answer,
            context=math_context() if context is None else context,
            state=budget_state() if state is None else state,
        )
    )


# ---------------------------------------------------------------------------
# Success path and accounting
# ---------------------------------------------------------------------------


def test_successful_verdict_settles_and_projects_non_authoritative_evidence() -> None:
    challenger = returning(make_result(latency_ms=42))
    out = execute(ChallengeExecutor(), registered(challenger))

    assert out.budget_status is ChallengeBudgetStatus.SETTLED
    assert out.invoked is True
    assert out.deadline_exceeded is False
    assert out.failure is None
    assert out.actual_cost == CostEstimate(usd=0.0, latency_ms=42)
    assert out.evidence is not None
    assert out.evidence.status is EvidenceStatus.PASS
    assert out.evidence.authoritative is False
    assert out.verification_status is EvidenceStatus.PASS
    assert out.reservation_is_open is False


def test_reservation_is_committed_and_reconciled_exactly_once() -> None:
    challenger = returning(make_result(latency_ms=7))
    out = execute(ChallengeExecutor(), registered(challenger))

    assert out.budget.reservations == ()
    assert out.budget.spent_usd == 0.0
    assert out.budget.spent_ms == 7
    assert out.budget.next_reservation_seq == 2
    assert out.reservation_id == "res-1"


def test_planning_estimate_is_not_overwritten_by_measured_latency() -> None:
    challenger = returning(make_result(latency_ms=123))
    out = execute(ChallengeExecutor(), registered(challenger, planning_ms=5))

    assert out.planning_cost == CostEstimate(usd=0.0, latency_ms=5)
    assert out.verification_latency_ms == 123
    assert out.actual_cost == CostEstimate(usd=0.0, latency_ms=123)


def test_executor_records_its_own_elapsed_time() -> None:
    out = execute(ChallengeExecutor(), registered(returning(make_result(latency_ms=1))))
    assert out.executor_elapsed_ms >= 0


# ---------------------------------------------------------------------------
# Rejection before invocation
# ---------------------------------------------------------------------------


def test_budget_rejection_happens_before_the_challenger_is_called() -> None:
    challenger = returning(make_result())
    out = execute(
        ChallengeExecutor(),
        registered(challenger, planning_ms=5),
        state=budget_state(ms=1),
    )

    assert challenger.calls == 0
    assert out.invoked is False
    assert out.budget_status is ChallengeBudgetStatus.REJECTED
    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.BUDGET_REJECTED
    assert out.failure.verification_status is EvidenceStatus.UNAVAILABLE
    assert out.reservation_id is None
    assert out.budget.reservations == ()


def test_oversized_answer_is_rejected_before_reservation_or_invocation() -> None:
    challenger = returning(make_result())
    executor = ChallengeExecutor(max_answer_chars=10)
    out = execute(executor, registered(challenger), answer=make_answer("x" * 11))

    assert challenger.calls == 0
    assert out.invoked is False
    assert out.budget_status is ChallengeBudgetStatus.REJECTED
    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.INPUT_TOO_LARGE
    assert out.budget.reservations == ()
    assert out.verification_status is None


def test_answer_at_the_size_limit_is_accepted() -> None:
    challenger = returning(make_result())
    executor = ChallengeExecutor(max_answer_chars=4)
    out = execute(executor, registered(challenger), answer=make_answer("x" * 4))

    assert challenger.calls == 1
    assert out.budget_status is ChallengeBudgetStatus.SETTLED


def test_unavailable_challenger_is_rejected_before_reservation() -> None:
    registry = default_registry()
    entry = registry.resolve(CodeChallenger.name, CodeChallenger.version)
    assert entry.offer.availability is ChallengeAvailability.UNAVAILABLE

    with pytest.raises(ValidationError, match="not available"):
        asyncio.run(
            ChallengeExecutor().run(
                registered=entry,
                answer=make_answer(),
                context=VerificationContext(
                    query="Add two numbers",
                    task_type=TaskType.CODE,
                    case_id="code_add_v1",
                ),
                state=budget_state(),
            )
        )


# ---------------------------------------------------------------------------
# Timeout versus checker-raised TimeoutError
# ---------------------------------------------------------------------------


def test_genuine_deadline_is_a_timeout_and_maps_to_unavailable() -> None:
    async def slow() -> ChallengeResult:
        await asyncio.sleep(0.05)
        return make_result()

    challenger = running(slow)
    out = execute(ChallengeExecutor(timeout_s=0.01), registered(challenger))

    assert challenger.calls == 1
    assert out.budget_status is ChallengeBudgetStatus.SETTLED
    assert out.deadline_exceeded is True
    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.TIMEOUT
    assert out.failure.timed_out is True
    assert out.verification_status is EvidenceStatus.UNAVAILABLE
    assert out.challenge_result is not None
    assert out.challenge_result.reason is VerificationReason.TIMEOUT
    assert out.challenge_result.verdict is VerificationVerdict.INCONCLUSIVE
    assert out.actual_cost is not None
    assert out.actual_cost.usd == 0.0
    assert out.actual_cost.latency_ms >= 10


def test_challenger_raised_timeout_error_is_a_checker_error_not_a_deadline() -> None:
    async def raises() -> ChallengeResult:
        raise TimeoutError("raised by the checker itself")

    challenger = running(raises)
    out = execute(ChallengeExecutor(timeout_s=1.0), registered(challenger))

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.CHECKER_ERROR
    assert out.failure.timed_out is False
    assert out.deadline_exceeded is False
    assert "TimeoutError" in out.failure.message
    assert out.verification_status is EvidenceStatus.UNAVAILABLE


def test_timeout_error_raised_after_yielding_is_still_a_checker_error() -> None:
    async def raises_later() -> ChallengeResult:
        await asyncio.sleep(0)
        raise TimeoutError("not a deadline")

    out = execute(ChallengeExecutor(timeout_s=1.0), registered(running(raises_later)))

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.CHECKER_ERROR
    assert out.failure.timed_out is False


def test_non_yielding_verifier_that_overruns_is_returned_with_a_deadline_flag() -> None:
    def blocking() -> ChallengeResult:
        time.sleep(0.03)
        return make_result(latency_ms=30)

    out = execute(ChallengeExecutor(timeout_s=0.005), registered(running(blocking)))

    assert out.failure is None
    assert out.budget_status is ChallengeBudgetStatus.SETTLED
    assert out.deadline_exceeded is True
    assert out.verification_status is EvidenceStatus.PASS


def test_fast_verifier_does_not_set_the_deadline_flag() -> None:
    out = execute(ChallengeExecutor(timeout_s=5.0), registered(returning(make_result())))
    assert out.deadline_exceeded is False


# ---------------------------------------------------------------------------
# Cancellation suppression
# ---------------------------------------------------------------------------


def test_cancellation_suppression_is_detected_and_the_verdict_is_discarded() -> None:
    async def swallows() -> ChallengeResult:
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            return make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)
        return make_result()

    challenger = running(swallows)
    out = execute(ChallengeExecutor(timeout_s=0.01), registered(challenger))

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.CANCELLATION_SUPPRESSED
    assert out.failure.timed_out is True
    assert out.failure.discarded_verdict is VerificationVerdict.VERIFIED
    assert out.challenge_result is None
    assert out.evidence is None
    assert out.verification_status is None
    assert out.deadline_exceeded is True
    assert out.budget_status is ChallengeBudgetStatus.SETTLED


def test_cancellation_suppression_that_raises_is_rejected() -> None:
    async def swallows_then_raises() -> ChallengeResult:
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            raise ValueError("still working")
        return make_result()

    out = execute(ChallengeExecutor(timeout_s=0.01), registered(running(swallows_then_raises)))

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.CANCELLATION_SUPPRESSED
    assert out.evidence is None


def test_challenger_that_ignores_cancellation_is_not_trusted() -> None:
    async def ignores() -> ChallengeResult:
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
        return make_result()

    executor = ChallengeExecutor(timeout_s=0.01, cancellation_grace_s=0.001)
    out = execute(executor, registered(running(ignores)))

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.CANCELLATION_SUPPRESSED
    assert out.challenge_result is None
    assert out.evidence is None


def test_external_cancellation_propagates_instead_of_becoming_a_result() -> None:
    async def slow() -> ChallengeResult:
        await asyncio.sleep(0.05)
        return make_result()

    executor = ChallengeExecutor(timeout_s=5.0)

    async def scenario() -> None:
        task = asyncio.ensure_future(
            executor.run(
                registered=registered(running(slow)),
                answer=make_answer(),
                context=math_context(),
                state=budget_state(),
            )
        )
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Other failure classifications
# ---------------------------------------------------------------------------


def test_challenger_exception_is_a_checker_error() -> None:
    async def raises() -> ChallengeResult:
        raise ValueError("boom")

    out = execute(ChallengeExecutor(), registered(running(raises)))

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.CHECKER_ERROR
    assert out.verification_status is EvidenceStatus.UNAVAILABLE
    assert out.challenge_result is not None
    assert out.challenge_result.reason is VerificationReason.CHECKER_ERROR


def test_non_result_is_invalid() -> None:
    async def wrong() -> object:
        return object()

    out = execute(ChallengeExecutor(), registered(running(wrong)))

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.INVALID_RESULT
    assert out.evidence is None


def test_mismatched_result_identity_is_invalid() -> None:
    out = execute(
        ChallengeExecutor(),
        registered(returning(make_result(challenger="someone_else"))),
    )

    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.INVALID_RESULT
    assert out.evidence is None


# ---------------------------------------------------------------------------
# Overspend
# ---------------------------------------------------------------------------


def test_actual_cost_overspend_preserves_the_reserved_state_and_the_verdict() -> None:
    challenger = returning(make_result(cost_usd=2.0, latency_ms=3))
    out = execute(
        ChallengeExecutor(),
        registered(challenger),
        state=budget_state(usd=1.0),
    )

    assert out.budget_status is ChallengeBudgetStatus.OVERSPEND
    assert out.reservation_is_open is True
    assert out.budget.spent_usd == 0.0
    assert out.budget.spent_ms == 5
    assert out.actual_cost == CostEstimate(usd=2.0, latency_ms=3)
    assert out.overspend_usd == pytest.approx(1.0)
    assert out.overspend_ms == 0
    assert out.evidence is not None
    assert out.evidence.status is EvidenceStatus.PASS
    assert out.failure is None


def test_latency_overspend_is_recorded_in_milliseconds() -> None:
    challenger = returning(make_result(latency_ms=100))
    out = execute(
        ChallengeExecutor(),
        registered(challenger, planning_ms=5),
        state=budget_state(ms=10),
    )

    assert out.budget_status is ChallengeBudgetStatus.OVERSPEND
    assert out.overspend_usd == 0.0
    # The existing ledger reports overage against the declared budget, not
    # against the reservation: 100 ms actual - 10 ms max_ms.
    assert out.overspend_ms == 90
    assert out.budget is not None
    assert out.budget.spent_ms == 5
    assert out.evidence is not None


def test_overspend_after_timeout_is_still_reported() -> None:
    async def slow() -> ChallengeResult:
        await asyncio.sleep(0.05)
        return make_result()

    out = execute(
        ChallengeExecutor(timeout_s=0.01),
        registered(running(slow), planning_ms=1),
        state=budget_state(ms=5),
    )

    assert out.budget_status is ChallengeBudgetStatus.OVERSPEND
    assert out.overspend_ms > 0
    assert out.verification_status is EvidenceStatus.UNAVAILABLE


# ---------------------------------------------------------------------------
# Defensive open-reservation path
# ---------------------------------------------------------------------------


def test_unknown_actual_cost_leaves_the_reservation_open() -> None:
    executor = ChallengeExecutor()
    state = budget_state()
    reserved, reservation_id = state.reserve(CostEstimate(usd=0.0, latency_ms=5))

    settlement = executor._settle(
        reserved=reserved,
        reservation_id=reservation_id,
        actual=None,
    )

    assert settlement.status is ChallengeBudgetStatus.OPEN_UNKNOWN_COST
    assert settlement.budget is reserved
    assert settlement.actual is None
    assert reservation_id in settlement.budget.open_reservation_ids


def test_admitted_challengers_never_produce_open_unknown_cost() -> None:
    outcomes = [
        execute(ChallengeExecutor(), registered(returning(make_result()))),
        execute(
            ChallengeExecutor(timeout_s=0.01),
            registered(running(lambda: asyncio.sleep(0.05))),
        ),
    ]

    for outcome in outcomes:
        assert outcome.budget_status is not ChallengeBudgetStatus.OPEN_UNKNOWN_COST


def test_non_admitted_cost_basis_is_rejected_before_reserve_or_invoke() -> None:
    # The registry rejects unknown cost bases at construction. The executor keeps
    # its own guard so a manually constructed entry cannot reserve or run.
    base = registered(returning(make_result()))
    bad_offer = replace(base.offer)
    object.__setattr__(bad_offer, "cost_basis", "provider_pricing_table")
    bad = replace(base)
    object.__setattr__(bad, "offer", bad_offer)

    state = budget_state()
    out = execute(ChallengeExecutor(), bad, state=state)

    assert out.invoked is False
    assert out.budget_status is ChallengeBudgetStatus.REJECTED
    assert out.failure is not None
    assert out.failure.code is ChallengeFailureCode.UNSUPPORTED_COST_BASIS
    assert out.reservation_id is None
    assert out.actual_cost is None
    assert out.budget == state
    assert out.budget.reservations == ()


# ---------------------------------------------------------------------------
# Validation and scope
# ---------------------------------------------------------------------------


def test_invalid_configuration_fails_loudly() -> None:
    with pytest.raises(ValidationError):
        ChallengeExecutor(timeout_s=0)
    with pytest.raises(ValidationError):
        ChallengeExecutor(timeout_s=float("inf"))
    with pytest.raises(ValidationError):
        ChallengeExecutor(cancellation_grace_s=0)
    with pytest.raises(ValidationError):
        ChallengeExecutor(max_answer_chars=0)


def test_run_validates_its_inputs() -> None:
    with pytest.raises(ValidationError, match="registered"):
        asyncio.run(
            ChallengeExecutor().run(
                registered=object(),  # type: ignore[arg-type]
                answer=make_answer(),
                context=math_context(),
                state=budget_state(),
            )
        )


def test_challenger_must_apply_to_the_context_task_type() -> None:
    entry = registered(returning(make_result()))

    with pytest.raises(ValidationError, match="does not apply"):
        asyncio.run(
            ChallengeExecutor().run(
                registered=entry,
                answer=make_answer(),
                context=VerificationContext(
                    query="Write a function",
                    task_type=TaskType.CODE,
                    case_id="code_add_v1",
                ),
                state=budget_state(),
            )
        )


def test_execution_is_deterministic() -> None:
    executor = ChallengeExecutor()
    first = execute(executor, registered(returning(make_result(latency_ms=4))))
    second = execute(executor, registered(returning(make_result(latency_ms=4))))

    assert first.budget_status is second.budget_status
    assert first.actual_cost == second.actual_cost
    assert first.verification_status is second.verification_status


def test_executor_source_has_no_code_execution_or_thread_offload() -> None:
    source = EXECUTOR_SOURCE.read_text(encoding="utf-8")

    for forbidden in (
        "subprocess",
        "multiprocessing",
        "os.system",
        "run_in_executor",
        "asyncio.to_thread",
        "exec(",
        "eval(",
    ):
        assert forbidden not in source
