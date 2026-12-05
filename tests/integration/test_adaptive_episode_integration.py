"""Integration tests for the Phase 3.2 single-challenge episode.

These tests wire the real registry, the real math challenger and the real
challenge executor together with a fake initial provider. They are offline and
touch no files or subprocesses, so they are not marked ``integration``; they live
in this directory because they exercise several modules at once.

They do **not** demonstrate model quality, real checking performance, or
execution safety. The fixture answers and the mock provider are test data.
"""

from __future__ import annotations

import asyncio

from neuroroute.challengers.base import VerificationContext
from neuroroute.domain.enums import (
    AnswerStage,
    CalibrationStatus,
    EvidenceStatus,
    FinishReason,
    ScoreType,
    TaskType,
)
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.models import Budget, CostEstimate, RateEstimate
from neuroroute.domain.serialization import dumps, to_jsonable
from neuroroute.execution.challenge import ChallengeExecutor
from neuroroute.execution.episode import (
    AdaptiveEpisodeCoordinator,
    EpisodeAction,
    EpisodeReason,
)
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.base import Completion, InitialAnswerRequest
from neuroroute.providers.fake import (
    DEFAULT_BASE_MODEL,
    MockEscalationProvider,
    MockRepairProvider,
)


class ScriptedInitial:
    """Returns one fixed completion per call, in order. Not a model."""

    def __init__(self, texts: tuple[str, ...]) -> None:
        self._texts = texts
        self._index = 0
        self.calls = 0

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        text = self._texts[self._index]
        self._index += 1
        self.calls += 1
        return Completion(
            text=text,
            model=DEFAULT_BASE_MODEL,
            stage=AnswerStage.INITIAL,
            tokens_in=4,
            tokens_out=6,
            latency_ms=5,
            cost_usd=0.0,
            finish_reason=FinishReason.STOP,
        )


def rate(value: float = 0.5) -> RateEstimate:
    return RateEstimate(
        success_rate=value,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=None,
        note="integration fixture rate; uncalibrated by construction",
    )


def coordinator(initial: ScriptedInitial) -> AdaptiveEpisodeCoordinator:
    return AdaptiveEpisodeCoordinator(
        orchestrator=ExecutionOrchestrator(
            initial=initial,
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
        ),
        executor=ChallengeExecutor(),
    )


def budget_state() -> BudgetState:
    return BudgetState(budget=Budget(max_usd=0.01, max_ms=1_000))


def test_three_episodes_produce_three_distinct_auditable_outcomes() -> None:
    initial = ScriptedInitial(("Answer: 4", "Answer: 5", "no arithmetic here"))
    orchestrator = coordinator(initial)
    state: BudgetState | None = None
    results = []

    for index, query in enumerate(
        ("What is 2 + 2?", "What is 2 + 2?", "What is 12345 * 6789?")
    ):
        result = asyncio.run(
            orchestrator.run(
                episode_id=f"ep-{index}",
                request=InitialAnswerRequest(query=query, task_type=TaskType.MATH),
                state=budget_state() if state is None else state,
                estimate=CostEstimate(usd=0.0, latency_ms=10),
                accept_rate=rate(0.9),
                context=VerificationContext(query=query, task_type=TaskType.MATH),
            )
        )
        results.append(result)
        state = result.budget

    passed, contradicted, inconclusive = results

    assert passed.action is EpisodeAction.ACCEPT
    assert passed.reason is EpisodeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS
    assert passed.verification_status is EvidenceStatus.PASS

    assert contradicted.action is EpisodeAction.ABSTAIN
    assert contradicted.reason is EpisodeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE
    assert contradicted.verification_status is EvidenceStatus.FAIL

    assert inconclusive.action is EpisodeAction.ACCEPT
    assert inconclusive.reason is EpisodeReason.ACCEPT_BASELINE_FALLBACK
    assert inconclusive.verification_status is EvidenceStatus.INCONCLUSIVE

    for result in results:
        assert result.challenges_used == 1
        assert result.decision is not None
        assert result.proof is False
        assert result.verification_authoritative is False
        assert result.correctness_claim is None
        assert result.budget_violation is False
        assert result.open_reservation_ids == ()


def test_episode_budget_accounting_accumulates_across_episodes() -> None:
    initial = ScriptedInitial(("Answer: 4", "Answer: 4"))
    orchestrator = coordinator(initial)

    first = asyncio.run(
        orchestrator.run(
            episode_id="ep-a",
            request=InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH),
            state=budget_state(),
            estimate=CostEstimate(usd=0.0, latency_ms=10),
            accept_rate=rate(0.9),
            context=VerificationContext(query="What is 2 + 2?", task_type=TaskType.MATH),
        )
    )
    second = asyncio.run(
        orchestrator.run(
            episode_id="ep-b",
            request=InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH),
            state=first.budget,
            estimate=CostEstimate(usd=0.0, latency_ms=10),
            accept_rate=rate(0.9),
            context=VerificationContext(query="What is 2 + 2?", task_type=TaskType.MATH),
        )
    )

    assert first.budget.reservations == ()
    assert second.budget.reservations == ()
    assert second.budget.spent_ms > first.budget.spent_ms
    assert second.budget.spent_usd == 0.0
    assert second.budget.next_reservation_seq == 5


def test_code_episode_never_offers_the_unavailable_code_challenger() -> None:
    initial = ScriptedInitial(("def add(a, b): return a + b",))
    orchestrator = coordinator(initial)

    result = asyncio.run(
        orchestrator.run(
            episode_id="ep-code",
            request=InitialAnswerRequest(query="Add two numbers", task_type=TaskType.CODE),
            state=budget_state(),
            estimate=CostEstimate(usd=0.0, latency_ms=10),
            accept_rate=rate(0.9),
            context=VerificationContext(
                query="Add two numbers",
                task_type=TaskType.CODE,
                case_id="code_add_v1",
            ),
        )
    )

    assert result.challenge is None
    assert result.challenges_used == 0
    assert result.evidence == ()
    assert result.action is EpisodeAction.ACCEPT
    assert result.reason is EpisodeReason.ACCEPT_NO_CHALLENGE
    assert orchestrator.challenge_options(TaskType.CODE) == ()


def test_each_episode_record_is_json_serializable() -> None:
    initial = ScriptedInitial(("Answer: 4",))
    result = asyncio.run(
        coordinator(initial).run(
            episode_id="ep-json",
            request=InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH),
            state=budget_state(),
            estimate=CostEstimate(usd=0.0, latency_ms=10),
            accept_rate=rate(),
            context=VerificationContext(query="What is 2 + 2?", task_type=TaskType.MATH),
        )
    )

    payload = to_jsonable(result)
    text = dumps(result)

    assert payload["action"] == "accept"
    assert payload["proof"] is False
    assert payload["verification_authoritative"] is False
    assert payload["correctness_claim"] is None
    assert payload["challenge"]["budget_status"] == "settled"
    assert payload["provenance"]["evidence_authoritative"] is False
    assert '"proof": false' in text
    assert "Answer: 4" in text
