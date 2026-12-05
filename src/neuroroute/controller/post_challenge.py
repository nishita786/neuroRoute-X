"""Post-challenge outcome policy (Phase 3.2).

One challenge has just been executed for the initial answer. This module decides
what the episode does next. It is a **pure function**: no I/O, no model call, no
second controller invocation, and no evidence-to-rate conversion.

The policy is deliberately blunt, and every branch is auditable:

``PASS``
    The checker agreed with the answer. The episode accepts it. With default
    (non-authoritative) evidence the basis is recorded as a
    *non-authoritative checker pass*. With evidence projected by the Phase 10
    trusted-exact projector, the basis is an *authoritative checker pass*
    within the checker's supported domain. Either way it is never formal proof
    and never a calibrated correctness claim (``proof`` stays ``False`` and
    ``correctness_claim`` stays ``None``).

``FAIL``
    The checker contradicted the answer. Accepting it silently is exactly the
    failure mode this project exists to prevent, so the episode abstains. The
    contradicted answer is not returned as if nothing happened. Authoritative
    FAIL evidence is recorded distinctly from non-authoritative FAIL evidence.

``INCONCLUSIVE`` / ``UNAVAILABLE``
    The checker reached no verdict or did not run. That is *no signal*, not a
    passing signal, so the episode falls back to the same accept-versus-abstain
    comparison the adaptive controller uses (``accept`` wins ties).

Budget violations are orthogonal. A measured overspend is never hidden by a
successful verdict: the action can still be ``ACCEPT`` (the verdict is about the
answer, not the ledger), but the outcome carries ``budget_violation=True`` plus
the overage so the final episode result cannot lose it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from neuroroute.controller.adaptive import AdaptivePolicy
from neuroroute.domain.enums import EvidenceStatus
from neuroroute.domain.models import EvidenceItem, RateEstimate
from neuroroute.domain.scoring import EPS, abstain_utility, expected_utility
from neuroroute.errors import ValidationError

#: Basis string recorded when an ACCEPT rests on a checker that is not trusted.
#: This is a label, not a reliability claim.
NON_AUTHORITATIVE_CHECKER_PASS = "non_authoritative_checker_pass"

#: Basis string recorded when an ACCEPT rests on trusted-exact checker evidence.
AUTHORITATIVE_CHECKER_PASS = "authoritative_checker_pass"

#: Note recorded when a trusted-exact checker contradicts an answer.
AUTHORITATIVE_CHECKER_FAIL = "authoritative_checker_fail"

#: Basis string recorded when an ACCEPT falls back to the baseline accept rate
#: because the challenge produced no verdict.
BASELINE_ACCEPT_RATE = "baseline_accept_rate"

#: Recorded next to a non-authoritative pass so no reader can mistake a checker
#: verdict for proof or for a calibrated correctness probability.
CHECKER_PASS_IS_NOT_PROOF = "checker_pass_is_not_proof"

#: Recorded when the ledger refused to reconcile the measured challenge cost.
BUDGET_VIOLATION_RECORDED = "budget_violation_recorded"


class PostChallengeAction(StrEnum):
    """What the episode does after the single challenge."""

    ACCEPT = "accept"
    ABSTAIN = "abstain"


class PostChallengeReason(StrEnum):
    """Auditable reason for the post-challenge action."""

    ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS = "accept_non_authoritative_checker_pass"
    ACCEPT_AUTHORITATIVE_CHECKER_PASS = "accept_authoritative_checker_pass"
    ABSTAIN_CONTRADICTED_BY_CHALLENGE = "abstain_contradicted_by_challenge"
    ABSTAIN_AUTHORITATIVELY_CONTRADICTED = "abstain_authoritatively_contradicted"
    ACCEPT_BASELINE_FALLBACK = "accept_baseline_fallback"
    ABSTAIN_BASELINE_FALLBACK = "abstain_baseline_fallback"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _finite(value: float, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be numeric",
    )
    number = float(value)
    _require(math.isfinite(number), f"{name} must be finite")
    return number


def _non_negative(value: float, name: str) -> float:
    number = _finite(value, name)
    _require(number >= 0.0, f"{name} must be >= 0")
    return number


def _non_negative_int(value: int, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{name} must be a non-negative int",
    )
    return value


def _require_rate(rate: RateEstimate, name: str) -> RateEstimate:
    _require(isinstance(rate, RateEstimate), f"{name} must be a RateEstimate")
    return rate


@dataclass(frozen=True, slots=True)
class PostChallengeOutcome:
    """Auditable result of the post-challenge policy.

    ``proof``, ``correctness_claim`` and ``verification_authoritative`` exist so
    the honest answer is explicit rather than implied. ``proof`` is always
    ``False`` and ``correctness_claim`` always ``None`` (no calibration artifact
    exists); ``verification_authoritative`` is ``True`` only when the evidence
    is an authoritative PASS/FAIL verdict from a trusted-exact checker.
    """

    action: PostChallengeAction
    reason: PostChallengeReason
    verification_status: EvidenceStatus
    evidence: EvidenceItem | None
    accept_rate: RateEstimate
    accept_utility: float
    abstain_utility: float
    acceptance_basis: str | None
    budget_violation: bool = False
    budget_violation_usd: float = 0.0
    budget_violation_ms: int = 0
    notes: tuple[str, ...] = ()
    proof: bool = False
    verification_authoritative: bool = False
    correctness_claim: str | None = None

    def __post_init__(self) -> None:
        _require(
            isinstance(self.action, PostChallengeAction),
            "action must be a PostChallengeAction",
        )
        _require(
            isinstance(self.reason, PostChallengeReason),
            "reason must be a PostChallengeReason",
        )
        _require(
            isinstance(self.verification_status, EvidenceStatus),
            "verification_status must be an EvidenceStatus",
        )
        _require(
            self.verification_status is not EvidenceStatus.ERROR,
            "EvidenceStatus.ERROR is a bug, not an outcome; it must never be projected",
        )
        _require(
            self.evidence is None or isinstance(self.evidence, EvidenceItem),
            "evidence must be an EvidenceItem or None",
        )
        _require_rate(self.accept_rate, "accept_rate")
        _finite(self.accept_utility, "accept_utility")
        _finite(self.abstain_utility, "abstain_utility")
        _require(
            self.acceptance_basis is None
            or (isinstance(self.acceptance_basis, str) and self.acceptance_basis.strip() != ""),
            "acceptance_basis must be a non-empty string or None",
        )
        _require(isinstance(self.budget_violation, bool), "budget_violation must be bool")
        _non_negative(self.budget_violation_usd, "budget_violation_usd")
        _non_negative_int(self.budget_violation_ms, "budget_violation_ms")
        _require(
            isinstance(self.notes, tuple)
            and all(isinstance(note, str) and note.strip() != "" for note in self.notes),
            "notes must be a tuple of non-empty strings",
        )
        _require(
            self.proof is False,
            "checker verification is evidence within a supported domain, never formal proof",
        )
        _require(
            isinstance(self.verification_authoritative, bool),
            "verification_authoritative must be a bool",
        )
        _require(
            self.correctness_claim is None,
            "no calibration artifact exists, so no correctness claim is allowed",
        )

        if self.evidence is not None:
            _require(
                self.evidence.status is self.verification_status,
                "verification_status must match the evidence status",
            )
            _require(
                self.verification_authoritative
                is (
                    self.evidence.authoritative
                    and self.verification_status in {EvidenceStatus.PASS, EvidenceStatus.FAIL}
                ),
                "verification_authoritative must reflect an authoritative PASS/FAIL verdict",
            )
        else:
            _require(
                self.verification_authoritative is False,
                "without evidence nothing can be authoritative",
            )

        if self.budget_violation:
            _require(
                self.budget_violation_usd > 0.0 or self.budget_violation_ms > 0,
                "a budget violation must report a positive overage",
            )
            _require(
                BUDGET_VIOLATION_RECORDED in self.notes,
                "a budget violation must be recorded in the notes",
            )
        else:
            _require(
                self.budget_violation_usd == 0.0 and self.budget_violation_ms == 0,
                "no budget violation means no overage",
            )
            _require(
                BUDGET_VIOLATION_RECORDED not in self.notes,
                "a recorded budget violation needs budget_violation=True",
            )

        if self.action is PostChallengeAction.ACCEPT:
            _require(
                self.acceptance_basis is not None,
                "an ACCEPT must state the basis of acceptance",
            )
        else:
            _require(
                self.acceptance_basis is None,
                "an ABSTAIN returns no answer, so it has no acceptance basis",
            )

        if self.reason in {
            PostChallengeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS,
            PostChallengeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS,
        }:
            _require(
                self.action is PostChallengeAction.ACCEPT,
                "a checker pass accepts",
            )
            _require(
                self.verification_status is EvidenceStatus.PASS,
                "a checker-pass acceptance needs PASS evidence",
            )
            _require(self.evidence is not None, "a checker pass carries evidence")
            assert self.evidence is not None
            if self.reason is PostChallengeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS:
                _require(
                    self.verification_authoritative is False,
                    "a non-authoritative pass cannot claim authoritative verification",
                )
                _require(
                    self.evidence.authoritative is False,
                    "a non-authoritative pass needs non-authoritative evidence",
                )
                _require(
                    self.acceptance_basis == NON_AUTHORITATIVE_CHECKER_PASS,
                    "a checker pass must be labelled non-authoritative",
                )
            else:
                _require(
                    self.verification_authoritative is True,
                    "an authoritative pass must claim authoritative verification",
                )
                _require(
                    self.evidence.authoritative is True,
                    "an authoritative pass needs authoritative evidence",
                )
                _require(
                    self.acceptance_basis == AUTHORITATIVE_CHECKER_PASS,
                    "an authoritative pass must state its authoritative basis",
                )
                _require(
                    "authoritative_exact_checker_pass_within_supported_domain" in self.notes,
                    "an authoritative pass must state its supported-domain scope",
                )
            _require(
                CHECKER_PASS_IS_NOT_PROOF in self.notes,
                "a checker pass must state that it is not proof",
            )
        elif self.reason in {
            PostChallengeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE,
            PostChallengeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED,
        }:
            _require(
                self.action is PostChallengeAction.ABSTAIN,
                "a contradicted answer is not accepted",
            )
            _require(
                self.verification_status is EvidenceStatus.FAIL,
                "a contradiction abstention needs FAIL evidence",
            )
            _require(self.evidence is not None, "a contradiction carries evidence")
            assert self.evidence is not None
            if self.reason is PostChallengeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED:
                _require(
                    self.verification_authoritative is True,
                    "an authoritative contradiction must claim authoritative verification",
                )
                _require(
                    self.evidence.authoritative is True,
                    "an authoritative contradiction needs authoritative evidence",
                )
                _require(
                    AUTHORITATIVE_CHECKER_FAIL in self.notes,
                    "an authoritative contradiction must be recorded as such",
                )
            else:
                _require(
                    self.verification_authoritative is False,
                    "a non-authoritative contradiction cannot claim authority",
                )
                _require(
                    self.evidence.authoritative is False,
                    "a non-authoritative contradiction needs non-authoritative evidence",
                )
        elif self.reason is PostChallengeReason.ACCEPT_BASELINE_FALLBACK:
            _require(
                self.verification_authoritative is False,
                "a no-verdict fallback cannot claim authoritative verification",
            )
            _require(
                self.action is PostChallengeAction.ACCEPT,
                "the accept fallback accepts",
            )
            _require(
                self.verification_status
                in {EvidenceStatus.INCONCLUSIVE, EvidenceStatus.UNAVAILABLE},
                "the fallback applies only when the challenge produced no verdict",
            )
            _require(
                self.acceptance_basis == BASELINE_ACCEPT_RATE,
                "the fallback must state that it rests on the baseline rate",
            )
        else:
            _require(
                self.verification_authoritative is False,
                "a no-verdict fallback cannot claim authoritative verification",
            )
            _require(
                self.action is PostChallengeAction.ABSTAIN,
                "the abstain fallback abstains",
            )
            _require(
                self.verification_status
                in {EvidenceStatus.INCONCLUSIVE, EvidenceStatus.UNAVAILABLE},
                "the fallback applies only when the challenge produced no verdict",
            )

    @property
    def returns_answer(self) -> bool:
        return self.action is PostChallengeAction.ACCEPT


def _accept_utility(rate: float, policy: AdaptivePolicy) -> float:
    """The adaptive controller's baseline ACCEPT utility, unchanged.

    Kept identical on purpose: the fallback must not silently change the model
    used to choose the original action.
    """

    return expected_utility(
        success_rate=rate,
        value_correct=policy.value_correct,
        penalty_wrong=policy.penalty_wrong,
        cost_usd=0.0,
        latency_ms=0,
        lambda_usd=policy.lambda_usd,
        lambda_ms=policy.lambda_ms,
    )


def apply_post_challenge(
    *,
    evidence: EvidenceItem | None,
    verification_status: EvidenceStatus | None = None,
    accept_rate: RateEstimate,
    policy: AdaptivePolicy | None = None,
    budget_violation: bool = False,
    budget_violation_usd: float = 0.0,
    budget_violation_ms: int = 0,
) -> PostChallengeOutcome:
    """Decide what to do after one challenge. Pure and deterministic.

    Args:
        evidence: The projected evidence for the challenge, if a verdict was
            produced. ``None`` is allowed only for a challenge that produced no
            result at all (invalid result, suppressed cancellation).
        verification_status: The status to use when ``evidence`` is ``None``.
            Must be ``UNAVAILABLE`` in that case.
        accept_rate: The baseline accept rate supplied to the adaptive
            controller. Used only by the no-verdict fallback.
        policy: The adaptive policy whose utilities define the fallback. Defaults
            to :class:`AdaptivePolicy`, exactly as ``decide_adaptive`` does.
        budget_violation: True when measured challenge cost exceeded the ledger's
            hard limit. Recorded, never used to reinterpret the verdict.

    Returns:
        A :class:`PostChallengeOutcome` whose ``action`` is ``ACCEPT`` or
        ``ABSTAIN``. A PASS outcome is a checker pass (authoritative only when
        the evidence carries an authoritative verdict), never formal proof, and
        ``correctness_claim`` is always ``None``.
    """

    _require_rate(accept_rate, "accept_rate")
    resolved_policy = AdaptivePolicy() if policy is None else policy
    _require(isinstance(resolved_policy, AdaptivePolicy), "policy must be an AdaptivePolicy")
    _require(isinstance(budget_violation, bool), "budget_violation must be bool")
    _non_negative(budget_violation_usd, "budget_violation_usd")
    _non_negative_int(budget_violation_ms, "budget_violation_ms")

    status: EvidenceStatus
    if evidence is not None:
        _require(isinstance(evidence, EvidenceItem), "evidence must be an EvidenceItem")
        _require(
            evidence.status is not EvidenceStatus.ERROR,
            "EvidenceStatus.ERROR must never reach the post-challenge policy",
        )
        _require(
            verification_status is None or verification_status is evidence.status,
            "verification_status disagrees with the evidence status",
        )
        status = evidence.status
    else:
        _require(
            verification_status is not None,
            "no evidence requires an explicit verification_status",
        )
        assert verification_status is not None  # narrows the type for readers and checkers
        status = verification_status
        _require(
            status is EvidenceStatus.UNAVAILABLE,
            "without evidence the challenge produced no verdict, which is UNAVAILABLE",
        )

    authoritative_verdict = bool(
        evidence is not None
        and evidence.authoritative
        and status in {EvidenceStatus.PASS, EvidenceStatus.FAIL}
    )

    overage_notes: list[str] = []
    _require(
        status not in {EvidenceStatus.PASS, EvidenceStatus.FAIL} or evidence is not None,
        "a PASS or FAIL status requires the projected evidence that justifies it",
    )
    if budget_violation:
        _require(
            budget_violation_usd > 0.0 or budget_violation_ms > 0,
            "a budget violation must report a positive overage",
        )
        overage_notes.append(BUDGET_VIOLATION_RECORDED)
    else:
        _require(
            budget_violation_usd == 0.0 and budget_violation_ms == 0,
            "no budget violation means no overage",
        )

    accept_utility = _accept_utility(accept_rate.success_rate, resolved_policy)
    abstain = abstain_utility(penalty=resolved_policy.abstain_penalty)

    def build(
        *,
        action: PostChallengeAction,
        reason: PostChallengeReason,
        basis: str | None,
        notes: tuple[str, ...],
    ) -> PostChallengeOutcome:
        return PostChallengeOutcome(
            action=action,
            reason=reason,
            verification_status=status,
            evidence=evidence,
            accept_rate=accept_rate,
            accept_utility=accept_utility,
            abstain_utility=abstain,
            acceptance_basis=basis,
            budget_violation=budget_violation,
            budget_violation_usd=budget_violation_usd,
            budget_violation_ms=budget_violation_ms,
            notes=(*notes, *overage_notes),
            verification_authoritative=authoritative_verdict,
        )

    if status is EvidenceStatus.PASS:
        if authoritative_verdict:
            return build(
                action=PostChallengeAction.ACCEPT,
                reason=PostChallengeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS,
                basis=AUTHORITATIVE_CHECKER_PASS,
                notes=(
                    "authoritative_exact_checker_pass_within_supported_domain",
                    CHECKER_PASS_IS_NOT_PROOF,
                ),
            )
        return build(
            action=PostChallengeAction.ACCEPT,
            reason=PostChallengeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS,
            basis=NON_AUTHORITATIVE_CHECKER_PASS,
            notes=(CHECKER_PASS_IS_NOT_PROOF,),
        )

    if status is EvidenceStatus.FAIL:
        if authoritative_verdict:
            return build(
                action=PostChallengeAction.ABSTAIN,
                reason=PostChallengeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED,
                basis=None,
                notes=("contradicted_answer_not_returned", AUTHORITATIVE_CHECKER_FAIL),
            )
        return build(
            action=PostChallengeAction.ABSTAIN,
            reason=PostChallengeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE,
            basis=None,
            notes=("contradicted_answer_not_returned",),
        )

    # INCONCLUSIVE / UNAVAILABLE: no signal. Fall back to the baseline comparison
    # the adaptive controller already uses; ACCEPT wins ties.
    if abstain > accept_utility + EPS:
        return build(
            action=PostChallengeAction.ABSTAIN,
            reason=PostChallengeReason.ABSTAIN_BASELINE_FALLBACK,
            basis=None,
            notes=("challenge_produced_no_verdict",),
        )
    return build(
        action=PostChallengeAction.ACCEPT,
        reason=PostChallengeReason.ACCEPT_BASELINE_FALLBACK,
        basis=BASELINE_ACCEPT_RATE,
        notes=("challenge_produced_no_verdict", "challenge_is_not_evidence_of_correctness"),
    )


__all__ = [
    "AUTHORITATIVE_CHECKER_FAIL",
    "AUTHORITATIVE_CHECKER_PASS",
    "BASELINE_ACCEPT_RATE",
    "BUDGET_VIOLATION_RECORDED",
    "CHECKER_PASS_IS_NOT_PROOF",
    "NON_AUTHORITATIVE_CHECKER_PASS",
    "PostChallengeAction",
    "PostChallengeOutcome",
    "PostChallengeReason",
    "apply_post_challenge",
]
