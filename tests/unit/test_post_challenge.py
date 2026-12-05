"""Unit tests for the post-challenge outcome policy (Phase 3.2).

The policy is pure. These tests pin the honesty rules: a checker PASS accepts but
is never proof, a FAIL is never silently accepted, no verdict is not a passing
signal, and a budget violation is never lost behind a successful verdict.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from neuroroute.controller.adaptive import AdaptivePolicy
from neuroroute.controller.post_challenge import (
    BASELINE_ACCEPT_RATE,
    BUDGET_VIOLATION_RECORDED,
    CHECKER_PASS_IS_NOT_PROOF,
    NON_AUTHORITATIVE_CHECKER_PASS,
    PostChallengeAction,
    PostChallengeOutcome,
    PostChallengeReason,
    apply_post_challenge,
)
from neuroroute.domain.enums import CalibrationStatus, EvidenceStatus, ScoreType
from neuroroute.domain.models import EvidenceItem, RateEstimate
from neuroroute.errors import ValidationError

POLICY_SOURCE = (
    Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "controller" / "post_challenge.py"
)


def heuristic(rate: float = 0.75) -> RateEstimate:
    return RateEstimate(
        success_rate=rate,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=None,
        note="test fixture rate; no calibration artifact exists",
    )


def evidence(
    status: EvidenceStatus,
    *,
    score: float | None = None,
    authoritative: bool = False,
) -> EvidenceItem:
    return EvidenceItem(
        challenger="math_benchmark",
        status=status,
        score=score,
        authoritative=authoritative,
        detail={"challenger_version": "v1"},
        cost_usd=0.0,
        latency_ms=5,
    )


def apply(**overrides: object) -> PostChallengeOutcome:
    kwargs: dict[str, object] = {
        "evidence": evidence(EvidenceStatus.PASS, score=1.0),
        "accept_rate": heuristic(),
    }
    kwargs.update(overrides)
    return apply_post_challenge(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# PASS: accept, but never as proof
# ---------------------------------------------------------------------------


def test_pass_accepts_with_a_non_authoritative_basis() -> None:
    outcome = apply()

    assert outcome.action is PostChallengeAction.ACCEPT
    assert outcome.reason is PostChallengeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS
    assert outcome.acceptance_basis == NON_AUTHORITATIVE_CHECKER_PASS
    assert outcome.returns_answer is True


def test_pass_never_claims_proof_authority_or_correctness() -> None:
    outcome = apply()

    assert outcome.proof is False
    assert outcome.verification_authoritative is False
    assert outcome.correctness_claim is None
    assert CHECKER_PASS_IS_NOT_PROOF in outcome.notes


def test_pass_is_recorded_as_a_verifier_score_not_a_rate() -> None:
    outcome = apply()

    assert outcome.evidence is not None
    assert outcome.verification_status is EvidenceStatus.PASS
    assert outcome.evidence.score_type is ScoreType.VERIFIER_SCORE
    assert outcome.accept_rate.success_rate == 0.75


def test_pass_accepts_even_when_the_baseline_would_abstain() -> None:
    # A checker pass is positive evidence; it is not gated by the baseline rate.
    outcome = apply(accept_rate=heuristic(0.0))

    assert outcome.action is PostChallengeAction.ACCEPT


# ---------------------------------------------------------------------------
# FAIL: never silently accepted
# ---------------------------------------------------------------------------


def test_fail_abstains_and_returns_no_answer() -> None:
    outcome = apply(evidence=evidence(EvidenceStatus.FAIL, score=0.0))

    assert outcome.action is PostChallengeAction.ABSTAIN
    assert outcome.reason is PostChallengeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE
    assert outcome.acceptance_basis is None
    assert outcome.returns_answer is False


def test_fail_is_not_overridden_by_a_confident_baseline() -> None:
    outcome = apply(
        evidence=evidence(EvidenceStatus.FAIL, score=0.0),
        accept_rate=heuristic(1.0),
        policy=AdaptivePolicy(abstain_penalty=0.0),
    )

    assert outcome.action is PostChallengeAction.ABSTAIN


def test_fail_records_the_contradiction_not_a_correctness_claim() -> None:
    outcome = apply(evidence=evidence(EvidenceStatus.FAIL, score=0.0))

    assert outcome.verification_status is EvidenceStatus.FAIL
    assert outcome.correctness_claim is None
    assert outcome.proof is False
    assert outcome.verification_authoritative is False


# ---------------------------------------------------------------------------
# No verdict: baseline fallback
# ---------------------------------------------------------------------------


def test_inconclusive_falls_back_to_accept_at_a_normal_rate() -> None:
    outcome = apply(evidence=evidence(EvidenceStatus.INCONCLUSIVE))

    assert outcome.action is PostChallengeAction.ACCEPT
    assert outcome.reason is PostChallengeReason.ACCEPT_BASELINE_FALLBACK
    assert outcome.acceptance_basis == BASELINE_ACCEPT_RATE
    assert "challenge_is_not_evidence_of_correctness" in outcome.notes


def test_inconclusive_falls_back_to_abstain_at_a_very_low_rate() -> None:
    outcome = apply(evidence=evidence(EvidenceStatus.INCONCLUSIVE), accept_rate=heuristic(0.0))

    assert outcome.action is PostChallengeAction.ABSTAIN
    assert outcome.reason is PostChallengeReason.ABSTAIN_BASELINE_FALLBACK
    assert outcome.acceptance_basis is None


def test_unavailable_falls_back_like_inconclusive() -> None:
    noisy = apply(evidence=evidence(EvidenceStatus.UNAVAILABLE))
    unknown = apply(evidence=evidence(EvidenceStatus.INCONCLUSIVE))

    assert noisy.action is unknown.action
    assert noisy.reason is unknown.reason


def test_missing_evidence_is_unavailable_and_never_a_pass() -> None:
    outcome = apply(
        evidence=None,
        verification_status=EvidenceStatus.UNAVAILABLE,
    )

    assert outcome.evidence is None
    assert outcome.verification_status is EvidenceStatus.UNAVAILABLE
    assert outcome.reason in {
        PostChallengeReason.ACCEPT_BASELINE_FALLBACK,
        PostChallengeReason.ABSTAIN_BASELINE_FALLBACK,
    }


def test_the_fallback_matches_the_adaptive_controller_baseline() -> None:
    # Pinned so the post-challenge fallback cannot silently diverge from
    # ``decide_adaptive``'s accept-versus-abstain comparison.
    accepting = apply(evidence=evidence(EvidenceStatus.INCONCLUSIVE), accept_rate=heuristic(0.9))
    abstaining = apply(evidence=evidence(EvidenceStatus.INCONCLUSIVE), accept_rate=heuristic(0.001))

    assert accepting.accept_utility == pytest.approx(0.9 * 1.0 - 0.1 * 3.0)
    assert accepting.abstain_utility == pytest.approx(-0.05)
    assert accepting.action is PostChallengeAction.ACCEPT
    assert abstaining.action is PostChallengeAction.ABSTAIN


def test_abstain_wins_only_strictly() -> None:
    # With no penalty for wrong answers and a zero abstain penalty, ACCEPT and
    # ABSTAIN tie and ACCEPT must win.
    outcome = apply(
        evidence=evidence(EvidenceStatus.INCONCLUSIVE),
        accept_rate=heuristic(0.0),
        policy=AdaptivePolicy(penalty_wrong=0.0, abstain_penalty=0.0),
    )

    assert outcome.accept_utility == pytest.approx(0.0)
    assert outcome.abstain_utility == pytest.approx(0.0)
    assert outcome.action is PostChallengeAction.ACCEPT


# ---------------------------------------------------------------------------
# Budget violations are recorded, never hidden
# ---------------------------------------------------------------------------


def test_a_pass_does_not_hide_a_budget_violation() -> None:
    outcome = apply(budget_violation=True, budget_violation_usd=1.5, budget_violation_ms=0)

    assert outcome.action is PostChallengeAction.ACCEPT
    assert outcome.verification_status is EvidenceStatus.PASS
    assert outcome.budget_violation is True
    assert outcome.budget_violation_usd == 1.5
    assert BUDGET_VIOLATION_RECORDED in outcome.notes
    assert CHECKER_PASS_IS_NOT_PROOF in outcome.notes


def test_a_latency_overspend_is_recorded_in_milliseconds() -> None:
    outcome = apply(budget_violation=True, budget_violation_ms=95)

    assert outcome.budget_violation is True
    assert outcome.budget_violation_ms == 95
    assert outcome.budget_violation_usd == 0.0


def test_a_fail_with_an_overspend_keeps_both_facts() -> None:
    outcome = apply(
        evidence=evidence(EvidenceStatus.FAIL, score=0.0),
        budget_violation=True,
        budget_violation_usd=2.0,
    )

    assert outcome.action is PostChallengeAction.ABSTAIN
    assert outcome.budget_violation is True
    assert outcome.budget_violation_usd == 2.0


def test_a_claimed_violation_needs_a_positive_overage() -> None:
    with pytest.raises(ValidationError, match="positive overage"):
        apply(budget_violation=True)


def test_an_overage_without_the_flag_is_rejected() -> None:
    with pytest.raises(ValidationError, match="no budget violation"):
        apply(budget_violation_usd=1.0)


# ---------------------------------------------------------------------------
# Fail loudly on inputs the phase does not admit
# ---------------------------------------------------------------------------


def test_missing_evidence_without_a_status_is_rejected() -> None:
    with pytest.raises(ValidationError, match="explicit verification_status"):
        apply(evidence=None)


def test_missing_evidence_cannot_claim_pass_or_fail() -> None:
    for status in (EvidenceStatus.PASS, EvidenceStatus.FAIL):
        with pytest.raises(ValidationError, match="verification_status|UNAVAILABLE"):
            apply(evidence=None, verification_status=status)


def test_error_status_is_rejected() -> None:
    with pytest.raises(ValidationError, match="ERROR"):
        apply(evidence=evidence(EvidenceStatus.ERROR))


def test_authoritative_pass_accepts_with_authoritative_basis_but_never_proof() -> None:
    outcome = apply(evidence=evidence(EvidenceStatus.PASS, score=1.0, authoritative=True))

    assert outcome.action is PostChallengeAction.ACCEPT
    assert outcome.reason is PostChallengeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS
    assert outcome.acceptance_basis == "authoritative_checker_pass"
    assert outcome.verification_authoritative is True
    assert outcome.proof is False
    assert outcome.correctness_claim is None
    assert "authoritative_exact_checker_pass_within_supported_domain" in outcome.notes


def test_authoritative_fail_abstains_with_authoritative_reason() -> None:
    outcome = apply(evidence=evidence(EvidenceStatus.FAIL, score=0.0, authoritative=True))

    assert outcome.action is PostChallengeAction.ABSTAIN
    assert outcome.reason is PostChallengeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED
    assert outcome.verification_authoritative is True
    assert outcome.proof is False


def test_authoritative_inconclusive_is_still_no_verdict() -> None:
    outcome = apply(evidence=evidence(EvidenceStatus.INCONCLUSIVE, authoritative=True))

    assert outcome.verification_authoritative is False
    assert outcome.reason in {
        PostChallengeReason.ACCEPT_BASELINE_FALLBACK,
        PostChallengeReason.ABSTAIN_BASELINE_FALLBACK,
    }


def test_conflicting_verification_status_is_rejected() -> None:
    with pytest.raises(ValidationError, match="disagrees"):
        apply(
            evidence=evidence(EvidenceStatus.INCONCLUSIVE),
            verification_status=EvidenceStatus.FAIL,
        )


def test_accept_rate_must_be_a_rate_estimate() -> None:
    with pytest.raises(ValidationError, match="RateEstimate"):
        apply(accept_rate=0.5)


def test_policy_must_be_an_adaptive_policy() -> None:
    with pytest.raises(ValidationError, match="AdaptivePolicy"):
        apply(policy="default")


# ---------------------------------------------------------------------------
# Outcome invariants
# ---------------------------------------------------------------------------


def test_outcome_rejects_an_abstain_with_an_acceptance_basis() -> None:
    with pytest.raises(ValidationError, match="no acceptance basis"):
        PostChallengeOutcome(
            action=PostChallengeAction.ABSTAIN,
            reason=PostChallengeReason.ABSTAIN_BASELINE_FALLBACK,
            verification_status=EvidenceStatus.UNAVAILABLE,
            evidence=None,
            accept_rate=heuristic(),
            accept_utility=0.0,
            abstain_utility=-0.05,
            acceptance_basis=BASELINE_ACCEPT_RATE,
        )


def test_outcome_rejects_an_accept_without_a_basis() -> None:
    with pytest.raises(ValidationError, match="state the basis"):
        PostChallengeOutcome(
            action=PostChallengeAction.ACCEPT,
            reason=PostChallengeReason.ACCEPT_BASELINE_FALLBACK,
            verification_status=EvidenceStatus.INCONCLUSIVE,
            evidence=None,
            accept_rate=heuristic(),
            accept_utility=0.0,
            abstain_utility=-0.05,
            acceptance_basis=None,
        )


def test_outcome_evidence_detail_stays_read_only() -> None:
    outcome = apply()

    assert outcome.evidence is not None
    assert isinstance(outcome.evidence.detail, MappingProxyType)
    with pytest.raises(TypeError):
        outcome.evidence.detail["challenger_version"] = "tampered"  # type: ignore[index]


def test_policy_is_deterministic() -> None:
    first = apply()
    second = apply()

    assert first == second


def test_policy_does_not_import_execution_or_providers() -> None:
    source = POLICY_SOURCE.read_text(encoding="utf-8")

    for forbidden in (
        "neuroroute.execution",
        "neuroroute.providers",
        "subprocess",
        "httpx",
        "asyncio",
    ):
        assert forbidden not in source
