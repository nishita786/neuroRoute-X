"""The pure intervention controller.

Inputs are fully materialised value objects: evidence, a success-rate estimate
for accepting the current answer, priced offers for repair/escalation, and the
remaining budget. Output is an auditable ``Decision``.

This module has no I/O and imports nothing outside ``neuroroute`` and the
standard library. It deliberately does not know how answers are produced.

**Phase 1 evidence limitation.** Evidence currently affects the decision in
exactly one place: an authoritative PASS (with no authoritative FAIL/ERROR) can
force acceptance through the verified-correct guard. Evidence does *not* yet
change the utility of accept/repair/escalate. The caller supplies those rates;
mapping evidence to rates (``empirical_group_rate`` per evidence pattern) is
Phase 4/5 work and must not be described as implemented.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import (
    Action,
    CalibrationStatus,
    DecisionReason,
    EvidenceStatus,
    ScoreType,
)
from neuroroute.domain.models import (
    CandidateEvaluation,
    CostEstimate,
    Decision,
    EvidenceItem,
    RateEstimate,
)
from neuroroute.domain.scoring import EPS, abstain_utility, expected_utility
from neuroroute.errors import ValidationError

_ACTION_ORDER: dict[Action, int] = {
    Action.ACCEPT: 0,
    Action.REPAIR: 1,
    Action.ESCALATE: 2,
    Action.ABSTAIN: 3,
}

_VERIFIED_CORRECT_GUARD = "authoritative_verifier_pass"

PROVISIONAL_POLICY_VERSION = "greedy-v1"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _non_negative(value: float, name: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be numeric")
    value = float(value)
    _require(math.isfinite(value), f"{name} must be finite")
    _require(value >= 0.0, f"{name} must be >= 0")
    return value


def _unit_interval(value: float, name: str) -> float:
    """Validate a finite numeric value in [0, 1]; booleans are rejected."""

    value = _non_negative(value, name)
    _require(value <= 1.0, f"{name} must be in [0, 1]")
    return value


@dataclass(frozen=True, slots=True)
class DecisionPolicy:
    """Utility weights and gating parameters.

    The defaults are **provisional design parameters**, not measured values.
    They will be fixed on the dev split before any evaluation claim. Values are
    logged with every decision so a result can be reproduced.
    """

    value_correct: float = 1.0
    penalty_wrong: float = 3.0
    lambda_usd: float = 100.0
    lambda_ms: float = 0.00005
    tau_gain: float = 0.05
    abstain_penalty: float = 0.05
    guard_enabled: bool = True
    guard_min_score: float = 0.90
    policy_version: str = PROVISIONAL_POLICY_VERSION

    def __post_init__(self) -> None:
        v = _non_negative(self.value_correct, "value_correct")
        w = _non_negative(self.penalty_wrong, "penalty_wrong")
        _require(v + w > 0.0, "value_correct + penalty_wrong must be > 0")
        _non_negative(self.lambda_usd, "lambda_usd")
        _non_negative(self.lambda_ms, "lambda_ms")
        _non_negative(self.tau_gain, "tau_gain")
        _non_negative(self.abstain_penalty, "abstain_penalty")
        _require(isinstance(self.guard_enabled, bool), "guard_enabled must be bool")
        _unit_interval(self.guard_min_score, "guard_min_score")
        _require(
            isinstance(self.policy_version, str) and self.policy_version.strip() != "",
            "policy_version must be non-empty",
        )


@dataclass(frozen=True, slots=True)
class ActionOffer:
    """A priced intervention the graph may take."""

    action: Action
    rate: RateEstimate
    cost: CostEstimate

    def __post_init__(self) -> None:
        _require(
            self.action in (Action.REPAIR, Action.ESCALATE),
            "offers must be interventions (repair or escalate)",
        )
        _require(isinstance(self.rate, RateEstimate), "rate must be a RateEstimate")
        _require(isinstance(self.cost, CostEstimate), "cost must be a CostEstimate")


def _utility(
    *,
    rate: float,
    cost_usd: float,
    latency_ms: int,
    policy: DecisionPolicy,
) -> float:
    return expected_utility(
        success_rate=rate,
        value_correct=policy.value_correct,
        penalty_wrong=policy.penalty_wrong,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        lambda_usd=policy.lambda_usd,
        lambda_ms=policy.lambda_ms,
    )


def _prefer(candidate: CandidateEvaluation, incumbent: CandidateEvaluation) -> bool:
    """Strict utility win, with a deterministic priority tie-break.

    An exact utility tie is broken by the fixed action order
    ``ACCEPT < REPAIR < ESCALATE < ABSTAIN``: the earlier action wins. This is a
    *priority order*, not a comparison of estimated cost or latency. Both
    candidates already have the same expected utility, and the order exists only
    to make the result reproducible; it is not a claim that the preferred action
    is cheaper in general.
    """

    if candidate.expected_utility > incumbent.expected_utility + EPS:
        return True
    if abs(candidate.expected_utility - incumbent.expected_utility) <= EPS:
        return _ACTION_ORDER[candidate.action] < _ACTION_ORDER[incumbent.action]
    return False


def decide(
    *,
    evidence: Sequence[EvidenceItem],
    accept_rate: RateEstimate,
    offers: Sequence[ActionOffer],
    state: BudgetState,
    policy: DecisionPolicy | None = None,
) -> Decision:
    """Choose accept, repair, escalate or abstain for one episode.

    Guards, in order:

    1. authoritative verifier PASS (and no authoritative failure) -> accept;
    2. budget feasibility filter;
    3. intervention must beat acceptance by more than ``tau_gain``;
    4. abstain wins only if it beats the chosen action.
    """

    if policy is None:
        policy = DecisionPolicy()
    else:
        _require(
            isinstance(policy, DecisionPolicy),
            "policy must be a DecisionPolicy or None",
        )

    _require(isinstance(accept_rate, RateEstimate), "accept_rate must be a RateEstimate")
    _require(isinstance(state, BudgetState), "state must be a BudgetState")

    try:
        evidence_items = tuple(evidence)
    except TypeError as exc:
        raise ValidationError("evidence must be an iterable of EvidenceItem values") from exc
    for item in evidence_items:
        _require(
            isinstance(item, EvidenceItem),
            "evidence must contain EvidenceItem values",
        )

    seen_actions: set[Action] = set()
    for offer in offers:
        _require(isinstance(offer, ActionOffer), "offers must contain ActionOffer values")
        _require(offer.action not in seen_actions, f"duplicate offer for {offer.action.value}")
        seen_actions.add(offer.action)

    accept_utility = _utility(
        rate=accept_rate.success_rate,
        cost_usd=0.0,
        latency_ms=0,
        policy=policy,
    )
    accept_candidate = CandidateEvaluation(
        action=Action.ACCEPT,
        success_rate=accept_rate.success_rate,
        rate_type=accept_rate.rate_type,
        calibration_status=accept_rate.calibration_status,
        estimated_cost_usd=0.0,
        estimated_latency_ms=0,
        expected_utility=accept_utility,
        feasible=True,
        sample_size=accept_rate.sample_size,
    )

    intervention_candidates: list[CandidateEvaluation] = []
    for offer in offers:
        feasible, infeasible_reason = state.feasibility(offer.cost)
        intervention_candidates.append(
            CandidateEvaluation(
                action=offer.action,
                success_rate=offer.rate.success_rate,
                rate_type=offer.rate.rate_type,
                calibration_status=offer.rate.calibration_status,
                estimated_cost_usd=offer.cost.usd,
                estimated_latency_ms=offer.cost.latency_ms,
                expected_utility=_utility(
                    rate=offer.rate.success_rate,
                    cost_usd=offer.cost.usd,
                    latency_ms=offer.cost.latency_ms,
                    policy=policy,
                ),
                feasible=feasible,
                infeasible_reason=infeasible_reason,
                sample_size=offer.rate.sample_size,
            )
        )

    abstain_candidate = CandidateEvaluation(
        action=Action.ABSTAIN,
        success_rate=None,
        rate_type=None,
        calibration_status=CalibrationStatus.NONE,
        estimated_cost_usd=0.0,
        estimated_latency_ms=0,
        expected_utility=abstain_utility(penalty=policy.abstain_penalty),
        feasible=True,
    )

    candidates: tuple[CandidateEvaluation, ...] = (
        accept_candidate,
        *intervention_candidates,
        abstain_candidate,
    )

    feasible_interventions = [c for c in intervention_candidates if c.feasible]
    budget_exhausted = bool(intervention_candidates) and not feasible_interventions

    verified_pass = any(
        e.authoritative
        and e.status is EvidenceStatus.PASS
        and (e.score is None or e.score >= policy.guard_min_score)
        for e in evidence_items
    )
    authoritative_failure = any(e.is_authoritative_failure for e in evidence_items)

    if policy.guard_enabled and verified_pass and not authoritative_failure:
        return Decision(
            chosen_action=Action.ACCEPT,
            candidates=candidates,
            reason=DecisionReason.ACCEPT_VERIFIED_CORRECT,
            guard=_VERIFIED_CORRECT_GUARD,
            propensity=1.0,
            policy_version=policy.policy_version,
            budget_exhausted=budget_exhausted,
        )

    chosen = accept_candidate
    reason = (
        DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED
        if not intervention_candidates
        else DecisionReason.ACCEPT_BELOW_GAIN_THRESHOLD
    )

    if feasible_interventions:
        best = feasible_interventions[0]
        for candidate in feasible_interventions[1:]:
            if _prefer(candidate, best):
                best = candidate
        if best.expected_utility - accept_utility > policy.tau_gain + EPS:
            chosen = best
            reason = (
                DecisionReason.REPAIR_EXPECTED_GAIN
                if best.action is Action.REPAIR
                else DecisionReason.ESCALATE_EXPECTED_GAIN
            )
    elif intervention_candidates:
        reason = DecisionReason.ACCEPT_NO_FEASIBLE_INTERVENTION

    if abstain_candidate.expected_utility > chosen.expected_utility + EPS:
        chosen = abstain_candidate
        reason = DecisionReason.ABSTAIN_LOW_SUCCESS_PROBABILITY

    return Decision(
        chosen_action=chosen.action,
        candidates=candidates,
        reason=reason,
        propensity=1.0,
        policy_version=policy.policy_version,
        budget_exhausted=budget_exhausted,
    )
