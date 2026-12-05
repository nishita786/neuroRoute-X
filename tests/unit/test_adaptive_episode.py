"""Unit tests for the single-challenge adaptive episode coordinator (Phase 3.2).

All tests are offline. The initial provider and the custom challengers are
explicit test fixtures: they return fixed text and fixed accounting, and they say
nothing about real model or checker behaviour.

Covered guarantees:

- the adaptive controller is asked exactly once and never twice;
- at most one challenge runs per episode;
- a checker PASS accepts but is labelled non-authoritative, never proof;
- a checker FAIL is never silently accepted;
- no verdict is never treated as a passing signal;
- an overspend is never hidden behind a verdict;
- a failed challenge degrades the episode and falls back honestly.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.registry import (
    ChallengeAvailability,
    ChallengerRegistry,
    RegisteredChallenger,
    default_registry,
)
from neuroroute.controller.adaptive import AdaptivePolicy
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import (
    AnswerStage,
    CalibrationStatus,
    EvidenceStatus,
    FinishReason,
    ProviderFailureKind,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import Budget, CostEstimate, RateEstimate
from neuroroute.domain.serialization import dumps, to_jsonable
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.execution.challenge import (
    ChallengeBudgetStatus,
    ChallengeFailureCode,
    ChallengeExecutor,
)
from neuroroute.execution.episode import (
    DEGRADED_INITIAL_FAILURE,
    EpisodeAction,
    EpisodeReason,
    MAX_CHALLENGES_PER_EPISODE,
    AdaptiveEpisodeCoordinator,
    AdaptiveEpisodeResult,
)
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.base import (
    Completion,
    InitialAnswerRequest,
)
from neuroroute.providers.fake import (
    DEFAULT_BASE_MODEL,
    MockEscalationProvider,
    MockRepairProvider,
)

EPISODE_SOURCE = (
    Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "execution" / "episode.py"
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class FakeInitial:
    """Deterministic initial provider. Not a model, and not a measurement."""

    def __init__(
        self,
        text: str = "Answer: 4",
        *,
        finish_reason: FinishReason = FinishReason.STOP,
        cost_usd: float = 0.0,
        latency_ms: int = 5,
        failure: ProviderFailureKind | None = None,
        failure_cost_usd: float | None = None,
    ) -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.cost_usd = cost_usd
        self.latency_ms = latency_ms
        self.failure = failure
        self.failure_cost_usd = failure_cost_usd
        self.calls = 0

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        self.calls += 1
        if self.failure is not None:
            raise ProviderError(
                "fake initial provider configured to fail",
                provider="fake",
                model=DEFAULT_BASE_MODEL.name,
                kind=self.failure,
                elapsed_ms=self.latency_ms,
                cost_usd=self.failure_cost_usd,
            )
        return Completion(
            text=self.text,
            model=DEFAULT_BASE_MODEL,
            stage=AnswerStage.INITIAL,
            tokens_in=3,
            tokens_out=5,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
            finish_reason=self.finish_reason,
        )


class FakeChallenger:
    """Fake verifier used only to exercise failure and overspend paths."""

    name = "fake_challenger"
    version = "v1"

    def __init__(self, action) -> None:
        self._action = action
        self.calls = 0

    def applies_to(self, task_type: TaskType) -> bool:
        return task_type is TaskType.MATH

    async def verify(self, answer, context: VerificationContext) -> ChallengeResult:
        self.calls += 1
        return await self._action()


def result_of(
    verdict: VerificationVerdict = VerificationVerdict.VERIFIED,
    reason: VerificationReason = VerificationReason.EXACT_MATCH,
    *,
    cost_usd: float = 0.0,
    latency_ms: int = 1,
) -> ChallengeResult:
    return ChallengeResult(
        challenger=FakeChallenger.name,
        challenger_version=FakeChallenger.version,
        verdict=verdict,
        reason=reason,
        score={
            VerificationVerdict.VERIFIED: 1.0,
            VerificationVerdict.CONTRADICTED: 0.0,
            VerificationVerdict.INCONCLUSIVE: None,
        }[verdict],
        detail={},
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )


def returning(
    outcome: ChallengeResult,
) -> FakeChallenger:
    async def action() -> ChallengeResult:
        return outcome

    return FakeChallenger(action)


def raising(error: BaseException) -> FakeChallenger:
    async def action() -> ChallengeResult:
        raise error

    return FakeChallenger(action)


def slow(delay: float) -> FakeChallenger:
    async def action() -> ChallengeResult:
        await asyncio.sleep(delay)
        return result_of(latency_ms=int(delay * 1000))

    return FakeChallenger(action)


def custom_registry(
    challenger: FakeChallenger,
    *,
    planning_usd: float = 0.0,
    planning_ms: int = 5,
    availability: ChallengeAvailability = ChallengeAvailability.AVAILABLE,
) -> ChallengerRegistry:
    base = default_registry().offers_for(TaskType.MATH)[0]
    offer = replace(
        base,
        challenger=challenger.name,
        challenger_version=challenger.version,
        availability=availability,
        availability_reason=None if availability is ChallengeAvailability.AVAILABLE else "disabled",
        planning_cost=CostEstimate(usd=planning_usd, latency_ms=planning_ms),
    )
    return ChallengerRegistry((RegisteredChallenger(offer=offer, challenger=challenger),))


def heuristic(rate: float = 0.9) -> RateEstimate:
    return RateEstimate(
        success_rate=rate,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=None,
        note="test fixture rate; no calibration artifact exists",
    )


def budget_state(*, usd: float = 0.01, ms: int = 1_000) -> BudgetState:
    return BudgetState(budget=Budget(max_usd=usd, max_ms=ms))


def make_coordinator(
    *,
    initial: FakeInitial | None = None,
    registry: ChallengerRegistry | None = None,
    executor: ChallengeExecutor | None = None,
    policy: AdaptivePolicy | None = None,
) -> AdaptiveEpisodeCoordinator:
    orchestrator = ExecutionOrchestrator(
        initial=FakeInitial() if initial is None else initial,
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
    )
    return AdaptiveEpisodeCoordinator(
        orchestrator=orchestrator,
        executor=ChallengeExecutor() if executor is None else executor,
        registry=registry,
        policy=policy,
    )


def run_episode(
    *,
    initial: FakeInitial | None = None,
    query: str = "What is 2 + 2?",
    task_type: TaskType = TaskType.MATH,
    context: VerificationContext | None = None,
    rate: RateEstimate | None = None,
    state: BudgetState | None = None,
    estimate: CostEstimate | None = None,
    registry: ChallengerRegistry | None = None,
    executor: ChallengeExecutor | None = None,
    policy: AdaptivePolicy | None = None,
    episode_id: str = "ep-1",
) -> AdaptiveEpisodeResult:
    coordinator = make_coordinator(
        initial=initial,
        registry=registry,
        executor=executor,
        policy=policy,
    )
    verification_context = (
        VerificationContext(query=query, task_type=task_type) if context is None else context
    )
    return asyncio.run(
        coordinator.run(
            episode_id=episode_id,
            request=InitialAnswerRequest(query=query, task_type=task_type),
            state=budget_state() if state is None else state,
            estimate=CostEstimate(usd=0.0, latency_ms=10) if estimate is None else estimate,
            accept_rate=heuristic() if rate is None else rate,
            context=verification_context,
        )
    )


# ---------------------------------------------------------------------------
# PASS
# ---------------------------------------------------------------------------


def test_checker_pass_accepts_but_stays_non_authoritative() -> None:
    initial = FakeInitial("Answer: 4")
    result = run_episode(initial=initial)

    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS
    assert result.answer is not None
    assert result.answer.text == "Answer: 4"
    assert result.post_challenge is not None
    assert result.post_challenge.acceptance_basis == "non_authoritative_checker_pass"


def test_checker_pass_never_claims_proof_or_correctness() -> None:
    result = run_episode()

    assert result.proof is False
    assert result.verification_authoritative is False
    assert result.correctness_claim is None
    assert result.post_challenge is not None
    assert result.post_challenge.proof is False
    assert "checker_pass_is_not_proof" in result.post_challenge.notes


def test_checker_pass_is_projected_as_non_authoritative_evidence() -> None:
    result = run_episode()

    assert len(result.evidence) == 1
    item = result.evidence[0]
    assert item.status is EvidenceStatus.PASS
    assert item.authoritative is False
    assert item.score_type is ScoreType.VERIFIER_SCORE
    assert result.verification_status is EvidenceStatus.PASS


def test_pass_runs_exactly_one_challenge() -> None:
    initial = FakeInitial("Answer: 4")
    result = run_episode(initial=initial)

    assert initial.calls == 1
    assert result.challenges_used == 1
    assert result.challenge is not None
    assert result.challenge.invoked is True
    assert result.challenge.budget_status is ChallengeBudgetStatus.SETTLED
    assert MAX_CHALLENGES_PER_EPISODE == 1


# ---------------------------------------------------------------------------
# FAIL
# ---------------------------------------------------------------------------


def test_contradicted_answer_is_not_returned() -> None:
    result = run_episode(initial=FakeInitial("Answer: 5"))

    assert result.action is EpisodeAction.ABSTAIN
    assert result.reason is EpisodeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE
    assert result.answer is None
    assert result.verification_status is EvidenceStatus.FAIL
    assert result.post_challenge is not None
    assert result.post_challenge.acceptance_basis is None


def test_contradiction_is_not_overridden_by_a_high_baseline_rate() -> None:
    result = run_episode(initial=FakeInitial("Answer: 5"), rate=heuristic(0.9))

    assert result.action is EpisodeAction.ABSTAIN
    assert result.answer is None


# ---------------------------------------------------------------------------
# No verdict: fallback
# ---------------------------------------------------------------------------


def test_inconclusive_query_falls_back_and_says_so() -> None:
    result = run_episode(query="What is 12345 * 6789?")

    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_BASELINE_FALLBACK
    assert result.answer is not None
    assert result.verification_status is EvidenceStatus.INCONCLUSIVE
    assert result.post_challenge is not None
    assert result.post_challenge.acceptance_basis == "baseline_accept_rate"
    assert result.degraded is False


def test_inconclusive_answer_abstains_at_a_low_baseline() -> None:
    # At a 0.2 baseline the controller still challenges (the value of information
    # is positive), but the accept-versus-abstain fallback after the inconclusive
    # verdict prefers abstaining.
    result = run_episode(query="What is 12345 * 6789?", rate=heuristic(0.2))

    assert result.challenge is not None
    assert result.action is EpisodeAction.ABSTAIN
    assert result.reason is EpisodeReason.ABSTAIN_BASELINE_FALLBACK
    assert result.answer is None


def test_truncated_answer_is_not_verified_as_if_complete() -> None:
    initial = FakeInitial("Answer: 4", finish_reason=FinishReason.LENGTH)
    result = run_episode(initial=initial)

    assert result.verification_status is EvidenceStatus.INCONCLUSIVE
    assert result.action is EpisodeAction.ACCEPT
    item = result.evidence[0]
    assert item.detail["output_truncated"] is True


def test_context_finish_reason_must_not_contradict_the_completion() -> None:
    initial = FakeInitial("Answer: 4", finish_reason=FinishReason.LENGTH)
    context = VerificationContext(
        query="What is 2 + 2?",
        task_type=TaskType.MATH,
        finish_reason=FinishReason.STOP,
    )

    with pytest.raises(ValidationError, match="finish_reason"):
        run_episode(initial=initial, context=context)


# ---------------------------------------------------------------------------
# No challenge selected
# ---------------------------------------------------------------------------


def test_task_with_no_available_challenger_accepts_without_a_challenge() -> None:
    result = run_episode(
        query="Add two numbers",
        task_type=TaskType.CODE,
        context=VerificationContext(
            query="Add two numbers",
            task_type=TaskType.CODE,
            case_id="code_add_v1",
        ),
    )

    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_NO_CHALLENGE
    assert result.challenge is None
    assert result.post_challenge is None
    assert result.challenges_used == 0
    assert result.decision is not None
    assert result.decision.chosen_action.value == "accept"
    assert result.budget == result.initial.budget


def test_no_challenge_path_can_abstain() -> None:
    result = run_episode(
        query="Add two numbers",
        task_type=TaskType.CODE,
        context=VerificationContext(
            query="Add two numbers",
            task_type=TaskType.CODE,
            case_id="code_add_v1",
        ),
        rate=heuristic(0.0),
    )

    assert result.action is EpisodeAction.ABSTAIN
    assert result.reason is EpisodeReason.ABSTAIN_NO_CHALLENGE
    assert result.answer is None


def test_budget_blocked_challenge_accepts_without_spending() -> None:
    # The initial call settles at 25 ms of a 27 ms budget, so the 5 ms math
    # challenge no longer fits. The controller accepts without spending more.
    result = run_episode(
        initial=FakeInitial("Answer: 4", latency_ms=25),
        state=budget_state(ms=27),
    )

    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_NO_CHALLENGE
    assert result.challenge is None
    assert result.decision is not None
    assert result.decision.budget_exhausted is True
    assert result.budget == result.initial.budget
    assert result.budget_violation is False


# ---------------------------------------------------------------------------
# Exactly one adaptive decision
# ---------------------------------------------------------------------------


def test_decide_adaptive_is_called_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import neuroroute.execution.episode as episode_module

    calls: list[object] = []
    real = episode_module.decide_adaptive

    def counting(request):
        calls.append(request)
        return real(request)

    monkeypatch.setattr(episode_module, "decide_adaptive", counting)

    run_episode(initial=FakeInitial("Answer: 4"))

    assert len(calls) == 1


def test_decide_adaptive_is_called_exactly_once_without_a_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neuroroute.execution.episode as episode_module

    calls: list[object] = []
    real = episode_module.decide_adaptive

    def counting(request):
        calls.append(request)
        return real(request)

    monkeypatch.setattr(episode_module, "decide_adaptive", counting)

    run_episode(
        query="Add two numbers",
        task_type=TaskType.CODE,
        context=VerificationContext(
            query="Add two numbers",
            task_type=TaskType.CODE,
            case_id="code_add_v1",
        ),
    )

    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Challenge-layer failures degrade honestly
# ---------------------------------------------------------------------------


def test_challenge_timeout_degrades_and_falls_back() -> None:
    registry = custom_registry(slow(0.05))
    result = run_episode(
        registry=registry,
        executor=ChallengeExecutor(timeout_s=0.01),
        rate=heuristic(0.9),
    )

    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_BASELINE_FALLBACK
    assert result.challenge is not None
    assert result.challenge.failure is not None
    assert result.challenge.failure.code is ChallengeFailureCode.TIMEOUT
    assert result.challenge.deadline_exceeded is True
    assert result.verification_status is EvidenceStatus.UNAVAILABLE
    assert result.degraded is True
    assert result.degraded_reason == "challenge:timeout"


def test_challenge_checker_error_degrades_and_falls_back() -> None:
    registry = custom_registry(raising(ValueError("boom")))
    result = run_episode(registry=registry, rate=heuristic(0.9))

    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_BASELINE_FALLBACK
    assert result.degraded_reason == "challenge:checker_error"
    assert result.verification_status is EvidenceStatus.UNAVAILABLE


def test_oversized_answer_never_reaches_the_checker() -> None:
    registry = custom_registry(returning(result_of()))
    result = run_episode(
        initial=FakeInitial("x" * 200_001),
        registry=registry,
        executor=ChallengeExecutor(),
        rate=heuristic(0.9),
    )

    assert result.challenge is not None
    assert result.challenge.budget_status is ChallengeBudgetStatus.REJECTED
    assert result.challenge.failure is not None
    assert result.challenge.failure.code is ChallengeFailureCode.INPUT_TOO_LARGE
    assert result.challenge.challenge_result is None
    assert result.evidence == ()
    assert result.reason is EpisodeReason.ACCEPT_BASELINE_FALLBACK
    assert result.degraded_reason == "challenge:input_too_large"
    assert result.budget == result.initial.budget


def test_result_contract_rejects_a_budget_violation_without_an_overage() -> None:
    # The result contract refuses to lose the overage behind a violation flag.
    with pytest.raises(ValidationError, match="positive overage"):
        replace(run_episode(), budget_violation=True)


def test_open_unknown_cost_challenge_is_degraded_and_surfaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # OPEN_UNKNOWN_COST is defensive: admitted registry offers have known USD
    # cost, and the executor now rejects non-admitted cost bases before reserve.
    # The coordinator still handles the status honestly if a future executor path
    # returns it, so we exercise that branch with a controlled test double.
    from neuroroute.execution.challenge import ChallengeBudgetStatus, ChallengeExecutionResult

    real_run = ChallengeExecutor.run

    async def fake_run(self, *, registered, answer, context, state):
        out = await real_run(
            self,
            registered=registered,
            answer=answer,
            context=context,
            state=state,
        )
        reserved_budget, reservation_id = state.reserve(out.planning_cost)
        return ChallengeExecutionResult(
            challenger=out.challenger,
            challenger_version=out.challenger_version,
            planning_cost=out.planning_cost,
            budget=reserved_budget,
            budget_status=ChallengeBudgetStatus.OPEN_UNKNOWN_COST,
            actual_cost=None,
            reservation_id=reservation_id,
            executor_elapsed_ms=out.executor_elapsed_ms,
            verification_latency_ms=out.verification_latency_ms,
            overspend_usd=0.0,
            overspend_ms=0,
            invoked=True,
            deadline_exceeded=out.deadline_exceeded,
            challenge_result=out.challenge_result,
            evidence=out.evidence,
            failure=out.failure,
        )

    monkeypatch.setattr(ChallengeExecutor, "run", fake_run)

    result = run_episode(rate=heuristic(0.9))

    assert result.challenge is not None
    assert result.challenge.budget_status is ChallengeBudgetStatus.OPEN_UNKNOWN_COST
    assert result.challenge.reservation_is_open is True
    assert result.degraded is True
    assert result.degraded_reason == "challenge:open_unknown_cost"
    assert result.open_reservation_ids == (result.challenge.reservation_id,)
    # The challenge still produced a verdict; the policy outcome is preserved and
    # the open reservation is surfaced, not hidden.
    assert result.reason is EpisodeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS


# ---------------------------------------------------------------------------
# Overspend is never hidden
# ---------------------------------------------------------------------------


def test_overspend_is_flagged_even_when_the_verdict_is_a_pass() -> None:
    # The measured latency (500 ms) blows the 100 ms budget even though the
    # verdict is a PASS. Both facts must survive.
    registry = custom_registry(returning(result_of(latency_ms=500)), planning_ms=5)
    result = run_episode(
        registry=registry,
        state=budget_state(ms=100),
        rate=heuristic(0.9),
    )

    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS
    assert result.verification_status is EvidenceStatus.PASS
    assert result.budget_violation is True
    # The ledger reports the total overage: 5 ms already settled by the initial
    # call, plus the 500 ms challenge actual, minus the 100 ms budget.
    assert result.budget_violation_ms == 405
    assert result.budget_violation_usd == 0.0
    assert result.post_challenge is not None
    assert result.post_challenge.budget_violation is True
    assert "budget_violation_recorded" in result.post_challenge.notes
    assert "checker_pass_is_not_proof" in result.post_challenge.notes


def test_overspend_preserves_the_open_reservation_and_the_pre_settlement_state() -> None:
    registry = custom_registry(returning(result_of(latency_ms=500)), planning_ms=5)
    result = run_episode(registry=registry, state=budget_state(ms=100))

    assert result.challenge is not None
    assert result.challenge.reservation_id is not None
    assert result.open_reservation_ids == (result.challenge.reservation_id,)
    assert result.challenge.reservation_is_open is True
    # 5 ms settled by the initial call plus the challenge's 5 ms reservation.
    assert result.budget.spent_ms == 10
    assert result.challenge.actual_cost == CostEstimate(usd=0.0, latency_ms=500)


# ---------------------------------------------------------------------------
# Initial generation failures
# ---------------------------------------------------------------------------


def test_initial_provider_failure_returns_no_answer_and_no_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neuroroute.execution.episode as episode_module

    calls: list[object] = []
    real = episode_module.decide_adaptive

    def counting(request):
        calls.append(request)
        return real(request)

    monkeypatch.setattr(episode_module, "decide_adaptive", counting)

    result = run_episode(initial=FakeInitial(failure=ProviderFailureKind.UNAVAILABLE))

    assert result.action is EpisodeAction.ABSTAIN
    assert result.reason is EpisodeReason.DEGRADED_INITIAL_FAILURE
    assert result.answer is None
    assert result.decision is None
    assert result.challenge is None
    assert result.degraded is True
    assert result.degraded_reason == DEGRADED_INITIAL_FAILURE
    assert result.controller_degraded is False
    assert calls == []


def test_initial_timeout_returns_no_answer() -> None:
    result = run_episode(initial=FakeInitial(failure=ProviderFailureKind.TIMEOUT))

    assert result.reason is EpisodeReason.DEGRADED_INITIAL_FAILURE
    assert result.answer is None


def test_initial_overspend_keeps_the_answer_and_flags_the_violation() -> None:
    result = run_episode(
        initial=FakeInitial("Answer: 4", cost_usd=0.5),
        state=budget_state(usd=0.1),
        estimate=CostEstimate(usd=0.05, latency_ms=10),
    )

    assert result.reason is EpisodeReason.DEGRADED_INITIAL_OVERSPEND
    assert result.action is EpisodeAction.ACCEPT
    assert result.answer is not None
    assert result.decision is None
    assert result.challenge is None
    assert result.budget_violation is True
    assert result.budget_violation_usd == pytest.approx(0.4)
    assert result.degraded is True
    assert result.open_reservation_ids != ()


# ---------------------------------------------------------------------------
# Wiring, validation and result honesty
# ---------------------------------------------------------------------------


def test_request_and_context_must_agree() -> None:
    with pytest.raises(ValidationError, match="share a task type"):
        run_episode(
            query="What is 2 + 2?",
            context=VerificationContext(
                query="What is 2 + 2?",
                task_type=TaskType.CODE,
                case_id="code_add_v1",
            ),
        )

    with pytest.raises(ValidationError, match="describe the request's query"):
        run_episode(
            query="What is 2 + 2?",
            context=VerificationContext(query="What is 6 * 7?", task_type=TaskType.MATH),
        )


def test_controller_degraded_tracks_the_uncalibrated_rate() -> None:
    result = run_episode()

    assert result.controller_degraded is True
    assert result.decision is not None
    assert result.decision.degraded is True
    assert result.degraded is False


def test_clean_pass_episode_is_not_degraded() -> None:
    result = run_episode()

    assert result.degraded is False
    assert result.degraded_reason is None


def test_available_offers_become_challenge_options() -> None:
    coordinator = make_coordinator()

    math_options = coordinator.challenge_options(TaskType.MATH)
    code_options = coordinator.challenge_options(TaskType.CODE)

    assert [option.challenger for option in math_options] == ["math_benchmark"]
    assert code_options == ()
    assert math_options[0].cost == CostEstimate(usd=0.0, latency_ms=5)


def test_provenance_is_json_safe_and_claim_free() -> None:
    result = run_episode()

    payload = to_jsonable(result)
    text = dumps(result)

    assert '"proof": false' in text
    assert '"correctness_claim": null' in text
    assert payload["provenance"]["evidence_authoritative"] is False
    assert payload["provenance"]["claims_proof"] is False
    assert payload["provenance"]["correctness_claim"] is None
    assert payload["proof"] is False
    assert payload["verification_authoritative"] is False
    assert payload["correctness_claim"] is None
    assert result.provenance["decision"]["chosen_action"] == "challenge"


def test_episode_is_deterministic() -> None:
    first = run_episode(initial=FakeInitial("Answer: 4"))
    second = run_episode(initial=FakeInitial("Answer: 4"))

    assert first.action is second.action
    assert first.reason is second.reason
    assert first.verification_status is second.verification_status
    assert first.answer == second.answer


def test_result_rejects_a_challenge_count_above_the_cap() -> None:
    with pytest.raises(ValidationError, match="challenges_used"):
        replace(run_episode(), challenges_used=2)


def test_result_requires_an_answer_iff_it_accepted() -> None:
    result = run_episode(initial=FakeInitial("Answer: 5"))
    with pytest.raises(ValidationError):
        replace(result, action=EpisodeAction.ACCEPT)  # type: ignore[arg-type]


def test_coordinator_source_has_no_execution_or_network_shortcuts() -> None:
    source = EPISODE_SOURCE.read_text(encoding="utf-8")

    for forbidden in (
        "subprocess",
        "multiprocessing",
        "os.system",
        "run_in_executor",
        "asyncio.to_thread",
        "httpx",
        "openai",
        "anthropic",
        "exec(",
        "eval(",
    ):
        assert forbidden not in source


def test_package_still_imports_without_the_episode_module() -> None:
    # The coordinator is an integration module: the challenger and controller
    # packages must not depend on it, so their source may not import it.
    relative_paths = (
        "challengers/registry.py",
        "controller/adaptive.py",
        "controller/post_challenge.py",
    )
    for relative in relative_paths:
        source = (
            Path(__file__).resolve().parents[2] / "src" / "neuroroute" / relative
        ).read_text(encoding="utf-8")
        assert "execution.episode" not in source
        assert "neuroroute.execution" not in source
