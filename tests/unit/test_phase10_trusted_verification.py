"""Phase 10 trusted-verification tests (offline; no provider calls)."""

from __future__ import annotations

import asyncio

import pytest

from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.math import MathChallenger
from neuroroute.challengers.registry import (
    TRUSTED_CHECKERS,
    TRUSTED_EXACT_CHECKERS,
    CheckerTrustLevel,
    EvidenceProjector,
    default_registry,
    project_trusted_evidence,
    trust_level_for,
    trusted_evidence_projector,
)
from neuroroute.controller.budget import BudgetState
from neuroroute.controller.post_challenge import apply_post_challenge
from neuroroute.domain.enums import (
    AnswerStage,
    CalibrationStatus,
    EvidenceStatus,
    FinishReason,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import (
    Answer,
    Budget,
    CostEstimate,
    RateEstimate,
)
from neuroroute.execution.challenge import ChallengeExecutor
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator, EpisodeReason
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.base import Completion, InitialAnswerRequest
from neuroroute.providers.fake import (
    DEFAULT_BASE_MODEL,
    MockEscalationProvider,
    MockRepairProvider,
)

MODEL = DEFAULT_BASE_MODEL


def make_result(
    verdict: VerificationVerdict,
    reason: VerificationReason,
    *,
    challenger: str = "math_benchmark",
) -> ChallengeResult:
    return ChallengeResult(
        challenger=challenger,
        challenger_version="v1",
        verdict=verdict,
        reason=reason,
        score={
            VerificationVerdict.VERIFIED: 1.0,
            VerificationVerdict.CONTRADICTED: 0.0,
            VerificationVerdict.INCONCLUSIVE: None,
        }[verdict],
        detail={"case_id": "case-1", "expected": "4", "observed": "4"}
        if verdict is not VerificationVerdict.INCONCLUSIVE
        else {"case_id": "case-1", "expected": "4"},
        latency_ms=3,
        cost_usd=0.0,
    )


def heuristic(rate: float = 0.9) -> RateEstimate:
    return RateEstimate(
        success_rate=rate,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=None,
        note="test fixture; uncalibrated",
    )


def answer(text: str) -> Answer:
    return Answer(text=text, model=MODEL, stage=AnswerStage.INITIAL)


def math_context(query: str) -> VerificationContext:
    return VerificationContext(query=query, task_type=TaskType.MATH)


# ---------------------------------------------------------------------------
# Trust levels and projection provenance
# ---------------------------------------------------------------------------


def test_default_projector_stays_non_authoritative() -> None:
    assert TRUSTED_CHECKERS == frozenset()
    item = EvidenceProjector().project(
        make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)
    )
    assert item.authoritative is False
    assert item.detail["checker_trust_level"] == "untrusted"
    assert item.detail["verification_authoritative"] is False


def test_trusted_exact_projector_marks_pass_and_fail_with_provenance() -> None:
    assert "math_benchmark" in TRUSTED_EXACT_CHECKERS
    assert (
        trust_level_for("math_benchmark", TRUSTED_EXACT_CHECKERS) is CheckerTrustLevel.TRUSTED_EXACT
    )

    passed = project_trusted_evidence(
        make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)
    )
    assert passed.authoritative is True
    assert passed.is_authoritative_pass is True
    assert passed.detail["checker_trust_level"] == "trusted_exact"
    assert passed.detail["verification_authoritative"] is True
    assert passed.score_type is ScoreType.VERIFIER_SCORE

    failed = project_trusted_evidence(
        make_result(VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH)
    )
    assert failed.authoritative is True
    assert failed.is_authoritative_failure is True
    assert failed.detail["verification_authoritative"] is True


def test_trusted_projector_never_promotes_inconclusive_or_unavailable() -> None:
    inconclusive = trusted_evidence_projector().project(
        make_result(VerificationVerdict.INCONCLUSIVE, VerificationReason.UNSUPPORTED_QUERY)
    )
    assert inconclusive.status is EvidenceStatus.INCONCLUSIVE
    assert inconclusive.detail["verification_authoritative"] is False
    assert inconclusive.is_authoritative_pass is False
    assert inconclusive.is_authoritative_failure is False

    unavailable = trusted_evidence_projector().project(
        make_result(VerificationVerdict.INCONCLUSIVE, VerificationReason.EXECUTION_NOT_ENABLED)
    )
    assert unavailable.status is EvidenceStatus.UNAVAILABLE
    assert unavailable.detail["verification_authoritative"] is False


def test_registry_trust_level_is_explicit_and_default_untrusted() -> None:
    default_math = default_registry().offers_for(TaskType.MATH)[0]
    trusted_math = default_registry(trusted_exact_math=True).offers_for(TaskType.MATH)[0]
    code = default_registry().offers_for(TaskType.CODE)[0]

    assert default_math.trust_level is CheckerTrustLevel.UNTRUSTED
    assert trusted_math.trust_level is CheckerTrustLevel.TRUSTED_EXACT
    assert code.trust_level is CheckerTrustLevel.UNTRUSTED
    assert code.is_available is False

    status = default_registry(trusted_exact_math=True).status_for(TaskType.MATH)[0]
    assert status.trust_level is CheckerTrustLevel.TRUSTED_EXACT


# ---------------------------------------------------------------------------
# Exact math challenger outcomes
# ---------------------------------------------------------------------------


def test_math_challenger_exact_decimal_and_fraction_answers() -> None:
    challenger = MathChallenger()

    decimal = asyncio.run(
        challenger.verify(answer("Answer: 0.3"), math_context("What is 0.1 + 0.2?"))
    )
    assert decimal.verdict is VerificationVerdict.VERIFIED
    assert decimal.detail["expected"] == "3/10"
    assert decimal.detail["observed"] == "3/10"

    fraction = asyncio.run(challenger.verify(answer("Answer: 2/6"), math_context("What is 1 / 3?")))
    assert fraction.verdict is VerificationVerdict.VERIFIED
    assert fraction.detail["observed"] == "1/3"


def test_math_challenger_contradiction_and_unsupported_outcomes() -> None:
    challenger = MathChallenger()

    wrong = asyncio.run(challenger.verify(answer("Answer: 41"), math_context("What is 6 * 7?")))
    assert wrong.verdict is VerificationVerdict.CONTRADICTED
    assert wrong.reason is VerificationReason.VALUE_MISMATCH

    unsupported = asyncio.run(
        challenger.verify(answer("Answer: 4"), math_context("What is sqrt(16)?"))
    )
    assert unsupported.verdict is VerificationVerdict.INCONCLUSIVE
    assert unsupported.reason is VerificationReason.UNSUPPORTED_QUERY

    ambiguous = asyncio.run(
        challenger.verify(answer("Answer: 4\n\\boxed{5}"), math_context("What is 2 + 2?"))
    )
    assert ambiguous.verdict is VerificationVerdict.INCONCLUSIVE
    assert ambiguous.reason is VerificationReason.AMBIGUOUS_ANSWER

    invalid = asyncio.run(challenger.verify(answer("Answer: 1/0"), math_context("What is 2 + 2?")))
    assert invalid.verdict is VerificationVerdict.INCONCLUSIVE
    assert invalid.reason is VerificationReason.INVALID_EXPRESSION


# ---------------------------------------------------------------------------
# Controller integration only when the trusted projector is configured
# ---------------------------------------------------------------------------


class FixedInitial:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        self.calls += 1
        return Completion(
            text=self.text,
            model=MODEL,
            stage=AnswerStage.INITIAL,
            tokens_in=3,
            tokens_out=2,
            latency_ms=5,
            cost_usd=0.0,
            finish_reason=FinishReason.STOP,
        )


def trusted_coordinator(text: str) -> AdaptiveEpisodeCoordinator:
    orchestrator = ExecutionOrchestrator(
        initial=FixedInitial(text),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
        timeout_s=2.0,
    )
    return AdaptiveEpisodeCoordinator(
        orchestrator=orchestrator,
        executor=ChallengeExecutor(timeout_s=1.0, projector=trusted_evidence_projector()),
        registry=default_registry(trusted_exact_math=True),
    )


def run_trusted_episode(text: str, query: str):
    return asyncio.run(
        trusted_coordinator(text).run(
            episode_id="phase10-test",
            request=InitialAnswerRequest(query=query, task_type=TaskType.MATH),
            state=BudgetState(budget=Budget(max_usd=0.01, max_ms=10_000)),
            estimate=CostEstimate(usd=0.0005, latency_ms=50),
            accept_rate=heuristic(0.9),
            context=math_context(query),
        )
    )


def test_trusted_coordinator_accepts_authoritative_pass_without_proof_claim() -> None:
    result = run_trusted_episode("Answer: 4", "What is 2 + 2?")

    assert result.reason is EpisodeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS
    assert result.verification_authoritative is True
    assert result.proof is False
    assert result.correctness_claim is None
    assert result.answer is not None and result.answer.text == "Answer: 4"
    assert result.provenance["evidence_authoritative"] is True
    assert result.evidence[0].detail["checker_trust_level"] == "trusted_exact"


def test_trusted_coordinator_abstains_on_authoritative_fail() -> None:
    result = run_trusted_episode("Answer: 41", "What is 6 * 7?")

    assert result.reason is EpisodeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED
    assert result.verification_authoritative is True
    assert result.answer is None


def test_default_coordinator_semantics_remain_non_authoritative() -> None:
    # The Phase 9 demo construction (default registry + default projector) is
    # unchanged: PASS still accepts as a non-authoritative checker pass.
    orchestrator = ExecutionOrchestrator(
        initial=FixedInitial("Answer: 4"),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
        timeout_s=2.0,
    )
    coordinator = AdaptiveEpisodeCoordinator(
        orchestrator=orchestrator,
        executor=ChallengeExecutor(timeout_s=1.0),
        registry=default_registry(),
    )
    result = asyncio.run(
        coordinator.run(
            episode_id="phase10-default",
            request=InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH),
            state=BudgetState(budget=Budget(max_usd=0.01, max_ms=10_000)),
            estimate=CostEstimate(usd=0.0005, latency_ms=50),
            accept_rate=heuristic(0.9),
            context=math_context("What is 2 + 2?"),
        )
    )

    from neuroroute.execution.episode import EpisodeReason as _ER

    assert result.reason is _ER.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS
    assert result.verification_authoritative is False


def test_post_challenge_rejects_mismatched_authority_metadata() -> None:
    from neuroroute.domain.models import EvidenceItem

    evidence = EvidenceItem(
        challenger="math_benchmark",
        status=EvidenceStatus.PASS,
        score=1.0,
        authoritative=True,
        detail={"challenger_version": "v1"},
    )
    outcome = apply_post_challenge(evidence=evidence, accept_rate=heuristic())
    assert outcome.verification_authoritative is True

    with pytest.raises(Exception) as caught:
        # A trustworthy PASS outcome cannot be hand-built as non-authoritative.
        from neuroroute.controller.post_challenge import (
            PostChallengeAction,
            PostChallengeOutcome,
            PostChallengeReason,
        )

        PostChallengeOutcome(
            action=PostChallengeAction.ACCEPT,
            reason=PostChallengeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS,
            verification_status=EvidenceStatus.PASS,
            evidence=evidence,
            accept_rate=heuristic(),
            accept_utility=0.6,
            abstain_utility=-0.05,
            acceptance_basis="non_authoritative_checker_pass",
            notes=("checker_pass_is_not_proof",),
            verification_authoritative=False,
        )
    assert "authoritative" in str(caught.value).lower()
