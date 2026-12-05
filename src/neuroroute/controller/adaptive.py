"""Pure adaptive routing controller (Phase 3.1).

This module is a deterministic, side-effect-free *next-action* selector. It is
additive: Phase 1 :func:`neuroroute.controller.decision.decide` and its
semantics are unchanged.

Scope of Phase 3.1:

- actions: ``ACCEPT``, ``CHALLENGE`` and ``ABSTAIN`` only;
- ``CHALLENGE`` is a controller-local action, not a new global
  :class:`neuroroute.domain.enums.Action`;
- ``STOP`` is a terminal *reason* on an ``ACCEPT`` decision, not an action;
- repair and escalation are not offered, priced or executed here;
- the authoritative-evidence guard is deliberately disabled (deferred).

All rates are :class:`~neuroroute.domain.models.RateEstimate` values, so the
caller must declare whether a number is an empirical group rate, an
uncalibrated heuristic, or a calibrated probability. Nothing in this module
converts a verifier score into a correctness probability, and nothing here
claims that an empirical rate is reliable or calibrated.

The simplified outcome model (see :func:`_evaluate_challenge`) assumes
``P(PASS | wrong) = 0`` and ``P(FAIL | correct) = 0``. Those are idealized
heuristic assumptions used to keep the value-of-information arithmetic
tractable. They are **not** measured challenger properties, and the resulting
posteriors are model-internal decision quantities, never empirical certainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import ScoreType
from neuroroute.domain.models import CostEstimate, EvidenceItem, RateEstimate
from neuroroute.domain.scoring import EPS, abstain_utility, expected_utility
from neuroroute.errors import ValidationError

__all__ = [
    "AdaptiveAction",
    "AdaptiveCandidate",
    "AdaptiveDecision",
    "AdaptivePolicy",
    "AdaptiveRequest",
    "AdaptiveTerminalReason",
    "ChallengeOption",
    "decide_adaptive",
]

#: Phase 3.1 does not model non-monetary damage from running a verifier.
#: Monetary and latency penalties are charged exactly once in ``_cost_penalty``;
#: this placeholder exists so a future harm term has an explicit home and cannot
#: be silently double-counted against cost/latency.
_INTERVENTION_HARM = 0.0

_RATE_TYPES = frozenset(
    {
        ScoreType.EMPIRICAL_GROUP_RATE,
        ScoreType.UNCALIBRATED_HEURISTIC,
        ScoreType.CALIBRATED_PROBABILITY,
    }
)


class AdaptiveAction(StrEnum):
    """Controller-local action for Phase 3.1.

    Deliberately separate from :class:`neuroroute.domain.enums.Action` so the
    persisted Phase 1 schema does not change. ``CHALLENGE`` has no global
    equivalent yet.
    """

    ACCEPT = "accept"
    CHALLENGE = "challenge"
    ABSTAIN = "abstain"


class AdaptiveTerminalReason(StrEnum):
    """Auditable reason for an adaptive decision.

    ``STOP_NO_WORTHWHILE_ACTION`` is a terminal reason attached to ``ACCEPT``;
    it is not a global action.
    """

    ACCEPT_BASELINE = "accept_baseline"
    ACCEPT_NO_POSITIVE_CHALLENGE = "accept_no_positive_challenge"
    ACCEPT_BUDGET_BLOCKED = "accept_budget_blocked"
    ACCEPT_CHALLENGE_CAP_REACHED = "accept_challenge_cap_reached"
    CHALLENGE_POSITIVE_VOI = "challenge_positive_voi"
    ABSTAIN_LOW_EXPECTED_UTILITY = "abstain_low_expected_utility"
    STOP_NO_WORTHWHILE_ACTION = "stop_no_worthwhile_action"


_ACCEPT_REASONS = frozenset(
    {
        AdaptiveTerminalReason.ACCEPT_BASELINE,
        AdaptiveTerminalReason.ACCEPT_NO_POSITIVE_CHALLENGE,
        AdaptiveTerminalReason.ACCEPT_BUDGET_BLOCKED,
        AdaptiveTerminalReason.ACCEPT_CHALLENGE_CAP_REACHED,
        AdaptiveTerminalReason.STOP_NO_WORTHWHILE_ACTION,
    }
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be numeric")
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValidationError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValidationError(f"{name} must be finite")
    return number


def _non_negative(value: float, name: str) -> float:
    value = _finite(value, name)
    _require(value >= 0.0, f"{name} must be >= 0")
    return value


def _non_empty_str(value: str | None, name: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise ValidationError(f"{name} must be a non-empty string")
    return value


def _freeze(value: Any, name: str = "metadata") -> Any:
    """Recursively validate and freeze JSON-safe metadata.

    Allowed values are ``None``, strings, booleans, finite integers/floats,
    mappings with string keys, and lists/tuples of allowed values. Unsupported
    values fail loudly, and mapping keys are never coerced to strings.
    """

    if value is None or isinstance(value, bool):
        return value
    if type(value) is str:
        return value
    if type(value) is int:
        try:
            float(value)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ValidationError(f"{name} must be a finite number") from exc
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValidationError(f"{name} must be a finite number")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValidationError(
                    f"{name} keys must be strings, got {type(key).__name__}"
                )
            frozen[key] = _freeze(item, f"{name}.{key}")
        return MappingProxyType(frozen)
    if type(value) in (list, tuple):
        return tuple(
            _freeze(item, f"{name}[{index}]") for index, item in enumerate(value)
        )
    raise ValidationError(f"{name} is not a JSON-safe value: {type(value).__name__}")


def _mapping(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    return _freeze(dict(value), name)


def _validate_rate(rate: RateEstimate, name: str) -> None:
    """Validate a rate and the provenance it claims.

    ``RateEstimate`` already enforces the score-type/calibration pairing. This
    adds the Phase 3.1 rule that an explicitly uncalibrated heuristic must not
    carry a sample size, so a hand-set number cannot masquerade as a frequency.
    """

    _require(isinstance(rate, RateEstimate), f"{name} must be a RateEstimate")
    _require(rate.rate_type in _RATE_TYPES, f"{name} must be a success-rate type")
    if rate.rate_type is ScoreType.UNCALIBRATED_HEURISTIC:
        _require(
            rate.sample_size is None,
            f"{name}: an uncalibrated heuristic must not carry a sample_size",
        )


def _rate_provenance(rate: RateEstimate) -> dict[str, Any]:
    """JSON-safe provenance record. A rate type is not a reliability claim."""

    return {
        "success_rate": rate.success_rate,
        "rate_type": rate.rate_type.value,
        "calibration_status": rate.calibration_status.value,
        "sample_size": rate.sample_size,
        "note": rate.note,
    }


@dataclass(frozen=True, slots=True)
class AdaptivePolicy:
    """Utility weights and gating parameters for the adaptive controller.

    The defaults are provisional design parameters, not measured values. They
    must be fixed on a dev split before any evaluation claim.
    """

    value_correct: float = 1.0
    penalty_wrong: float = 3.0
    lambda_usd: float = 100.0
    lambda_ms: float = 0.00005
    tau_gain: float = 0.05
    tau_challenge: float = 0.0
    abstain_penalty: float = 0.05
    max_challenges: int = 1
    policy_version: str = "adaptive-v0"

    def __post_init__(self) -> None:
        value = _non_negative(self.value_correct, "value_correct")
        penalty = _non_negative(self.penalty_wrong, "penalty_wrong")
        _require(value + penalty > 0.0, "value_correct + penalty_wrong must be > 0")
        _non_negative(self.lambda_usd, "lambda_usd")
        _non_negative(self.lambda_ms, "lambda_ms")
        _non_negative(self.tau_gain, "tau_gain")
        _non_negative(self.tau_challenge, "tau_challenge")
        _non_negative(self.abstain_penalty, "abstain_penalty")
        _require(
            isinstance(self.max_challenges, int)
            and not isinstance(self.max_challenges, bool)
            and self.max_challenges >= 0,
            "max_challenges must be a non-negative int",
        )
        _non_empty_str(self.policy_version, "policy_version")


@dataclass(frozen=True, slots=True)
class ChallengeOption:
    """One priced verification option with explicitly labelled outcome priors.

    Only two informative priors are stored. Under the documented simplified
    model, the inconclusive/unavailable probabilities are derived as
    ``1 - p_pass_given_correct`` (given correct) and
    ``1 - p_fail_given_wrong`` (given wrong). There is no separate
    ``p_inconclusive`` field.
    """

    challenger: str
    challenger_version: str
    cost: CostEstimate
    p_pass_given_correct: RateEstimate
    p_fail_given_wrong: RateEstimate

    def __post_init__(self) -> None:
        _non_empty_str(self.challenger, "challenger")
        _non_empty_str(self.challenger_version, "challenger_version")
        _require(isinstance(self.cost, CostEstimate), "cost must be a CostEstimate")
        _validate_rate(self.p_pass_given_correct, "p_pass_given_correct")
        _validate_rate(self.p_fail_given_wrong, "p_fail_given_wrong")

    @property
    def identity(self) -> tuple[str, str]:
        return (self.challenger, self.challenger_version)


@dataclass(frozen=True, slots=True)
class AdaptiveCandidate:
    """One scored candidate action in an adaptive decision trace.

    A ``CHALLENGE`` candidate must name its challenger and version, and must
    carry the same identity in ``detail`` so an execution layer never has to
    guess which challenger to run.
    """

    action: AdaptiveAction
    expected_utility: float
    feasible: bool
    infeasible_reason: str | None = None
    net_gain_over_best_now: float | None = None
    estimated_cost_usd: float = 0.0
    estimated_latency_ms: int = 0
    challenger: str | None = None
    challenger_version: str | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(isinstance(self.action, AdaptiveAction), "action must be an AdaptiveAction")
        _finite(self.expected_utility, "expected_utility")
        _require(isinstance(self.feasible, bool), "feasible must be bool")
        _require(
            self.feasible == (self.infeasible_reason is None),
            "infeasible_reason must be set iff the candidate is infeasible",
        )
        _non_negative(self.estimated_cost_usd, "estimated_cost_usd")
        _require(
            isinstance(self.estimated_latency_ms, int)
            and not isinstance(self.estimated_latency_ms, bool)
            and self.estimated_latency_ms >= 0,
            "estimated_latency_ms must be a non-negative int",
        )
        object.__setattr__(self, "detail", _mapping(self.detail, "detail"))

        if self.action is AdaptiveAction.CHALLENGE:
            _non_empty_str(self.challenger, "candidate challenger")
            _non_empty_str(self.challenger_version, "candidate challenger_version")
            net_gain = self.net_gain_over_best_now
            if net_gain is None:
                raise ValidationError("a challenge candidate requires net_gain_over_best_now")
            _finite(net_gain, "net_gain_over_best_now")
            _require(
                self.detail.get("challenger") == self.challenger,
                "challenge detail must name the same challenger",
            )
            _require(
                self.detail.get("challenger_version") == self.challenger_version,
                "challenge detail must name the same challenger_version",
            )
            return

        _require(self.challenger is None, "only CHALLENGE candidates carry a challenger")
        _require(
            self.challenger_version is None,
            "only CHALLENGE candidates carry a challenger_version",
        )
        _require(
            self.net_gain_over_best_now is None,
            "only CHALLENGE candidates carry net_gain_over_best_now",
        )


@dataclass(frozen=True, slots=True)
class AdaptiveDecision:
    """Auditable output of one adaptive next-action selection.

    ``challenger``/``challenger_version`` are populated iff
    ``chosen_action is CHALLENGE``. The same values also appear in ``detail``.
    ``evidence`` preserves the caller's records for audit only: this controller
    never converts verifier scores into correctness probabilities and never
    treats unavailable/inconclusive evidence as a successful verification.
    """

    chosen_action: AdaptiveAction
    terminal_reason: AdaptiveTerminalReason
    candidates: tuple[AdaptiveCandidate, ...]
    policy_version: str
    budget_exhausted: bool
    degraded: bool
    provenance: Mapping[str, Any]
    evidence: tuple[EvidenceItem, ...] = ()
    challenger: str | None = None
    challenger_version: str | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(
            isinstance(self.chosen_action, AdaptiveAction),
            "chosen_action must be an AdaptiveAction",
        )
        _require(
            isinstance(self.terminal_reason, AdaptiveTerminalReason),
            "terminal_reason must be an AdaptiveTerminalReason",
        )
        _require(
            isinstance(self.candidates, tuple) and len(self.candidates) > 0,
            "candidates must be a non-empty tuple",
        )
        _require(
            all(isinstance(c, AdaptiveCandidate) for c in self.candidates),
            "candidates must contain AdaptiveCandidate values",
        )
        _non_empty_str(self.policy_version, "policy_version")
        _require(isinstance(self.budget_exhausted, bool), "budget_exhausted must be bool")
        _require(isinstance(self.degraded, bool), "degraded must be bool")
        object.__setattr__(self, "provenance", _mapping(self.provenance, "provenance"))
        object.__setattr__(self, "detail", _mapping(self.detail, "detail"))
        _require(
            isinstance(self.evidence, tuple)
            and all(isinstance(e, EvidenceItem) for e in self.evidence),
            "evidence must be a tuple of EvidenceItem values",
        )

        by_action: dict[AdaptiveAction, list[AdaptiveCandidate]] = {
            action: [c for c in self.candidates if c.action is action] for action in AdaptiveAction
        }
        if self.chosen_action is AdaptiveAction.CHALLENGE:
            _non_empty_str(self.challenger, "decision challenger")
            _non_empty_str(self.challenger_version, "decision challenger_version")
            _require(
                self.terminal_reason is AdaptiveTerminalReason.CHALLENGE_POSITIVE_VOI,
                "a CHALLENGE decision must carry CHALLENGE_POSITIVE_VOI",
            )
            matching = [
                c
                for c in by_action[AdaptiveAction.CHALLENGE]
                if c.challenger == self.challenger
                and c.challenger_version == self.challenger_version
            ]
            _require(len(matching) == 1, "chosen challenger must appear exactly once in candidates")
            _require(matching[0].feasible, "the chosen challenger must be feasible")
            _require(
                self.detail.get("challenger") == self.challenger
                and self.detail.get("challenger_version") == self.challenger_version,
                "decision detail must name the chosen challenger and version",
            )
            return

        _require(self.challenger is None, "only a CHALLENGE decision names a challenger")
        _require(
            self.challenger_version is None,
            "only a CHALLENGE decision names a challenger_version",
        )
        if self.chosen_action is AdaptiveAction.ACCEPT:
            _require(
                self.terminal_reason in _ACCEPT_REASONS,
                "terminal_reason does not match ACCEPT",
            )
        else:
            _require(
                self.terminal_reason is AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY,
                "terminal_reason does not match ABSTAIN",
            )
        chosen = by_action[self.chosen_action]
        _require(len(chosen) == 1, f"chosen {self.chosen_action.value} must appear exactly once")
        _require(chosen[0].feasible, "the chosen action must be feasible")


@dataclass(frozen=True, slots=True)
class AdaptiveRequest:
    """Fully materialised inputs for one adaptive next-action selection."""

    accept_rate: RateEstimate
    state: BudgetState
    challenge_options: tuple[ChallengeOption, ...] = ()
    evidence: tuple[EvidenceItem, ...] = ()
    challenges_used: int = 0
    policy: AdaptivePolicy = field(default_factory=AdaptivePolicy)

    def __post_init__(self) -> None:
        _validate_rate(self.accept_rate, "accept_rate")
        _require(isinstance(self.state, BudgetState), "state must be a BudgetState")
        _require(isinstance(self.policy, AdaptivePolicy), "policy must be an AdaptivePolicy")
        _require(
            isinstance(self.challenges_used, int)
            and not isinstance(self.challenges_used, bool)
            and self.challenges_used >= 0,
            "challenges_used must be a non-negative int",
        )

        try:
            options = tuple(self.challenge_options)
        except TypeError as exc:
            raise ValidationError(
                "challenge_options must be an iterable of ChallengeOption values"
            ) from exc
        try:
            evidence = tuple(self.evidence)
        except TypeError as exc:
            raise ValidationError("evidence must be an iterable of EvidenceItem values") from exc

        _require(
            all(isinstance(option, ChallengeOption) for option in options),
            "challenge_options must contain ChallengeOption values",
        )
        _require(
            all(isinstance(item, EvidenceItem) for item in evidence),
            "evidence must contain EvidenceItem values",
        )

        seen: set[tuple[str, str]] = set()
        for option in options:
            _require(
                option.identity not in seen,
                f"duplicate challenge option {option.identity!r}",
            )
            seen.add(option.identity)

        object.__setattr__(self, "challenge_options", options)
        object.__setattr__(self, "evidence", evidence)


@dataclass(frozen=True, slots=True)
class _ChallengeEvaluation:
    option: ChallengeOption
    candidate: AdaptiveCandidate
    voi_net: float
    budget_feasible: bool


def _accept_utility(rate: float, policy: AdaptivePolicy) -> float:
    return expected_utility(
        success_rate=rate,
        value_correct=policy.value_correct,
        penalty_wrong=policy.penalty_wrong,
        cost_usd=0.0,
        latency_ms=0,
        lambda_usd=policy.lambda_usd,
        lambda_ms=policy.lambda_ms,
    )


def _cost_penalty(cost: CostEstimate, policy: AdaptivePolicy) -> float:
    """Monetary plus latency penalty, charged exactly once."""

    return policy.lambda_usd * cost.usd + policy.lambda_ms * cost.latency_ms


def _post_challenge_utility(
    *,
    correct_rate: float,
    abstain: float,
    policy: AdaptivePolicy,
) -> float:
    return max(_accept_utility(correct_rate, policy), abstain)


def _evaluate_challenge(
    *,
    option: ChallengeOption,
    accept_rate: float,
    best_now: float,
    abstain: float,
    policy: AdaptivePolicy,
    state: BudgetState,
    cap_ok: bool,
) -> _ChallengeEvaluation:
    """Value of information for one challenge under the simplified model.

    Outcome model and its idealized assumptions are documented in the module
    docstring. Cost and latency appear only once, inside ``_cost_penalty``.
    """

    q_pass = option.p_pass_given_correct.success_rate
    q_fail = option.p_fail_given_wrong.success_rate

    p_pass = accept_rate * q_pass
    p_fail = (1.0 - accept_rate) * q_fail
    # Mathematically non-negative; the clamp only absorbs floating-point noise.
    p_inconclusive = max(0.0, 1.0 - p_pass - p_fail)

    inconclusive_numerator = accept_rate * (1.0 - q_pass)
    inconclusive_denominator = inconclusive_numerator + (1.0 - accept_rate) * (1.0 - q_fail)
    if inconclusive_denominator > 0.0:
        correct_given_inconclusive = inconclusive_numerator / inconclusive_denominator
    else:
        correct_given_inconclusive = accept_rate

    expected_post = math.fsum(
        (
            p_pass * _post_challenge_utility(correct_rate=1.0, abstain=abstain, policy=policy),
            p_fail * _post_challenge_utility(correct_rate=0.0, abstain=abstain, policy=policy),
            p_inconclusive
            * _post_challenge_utility(
                correct_rate=correct_given_inconclusive,
                abstain=abstain,
                policy=policy,
            ),
        )
    )

    penalty = _cost_penalty(option.cost, policy)
    challenge_utility = expected_post - penalty - _INTERVENTION_HARM
    voi_net = challenge_utility - best_now

    budget_feasible, budget_reason = state.feasibility(option.cost)
    feasible = budget_feasible and cap_ok
    if feasible:
        infeasible_reason = None
    elif not cap_ok:
        infeasible_reason = "challenge_cap_reached"
    else:
        infeasible_reason = budget_reason

    detail = {
        "challenger": option.challenger,
        "challenger_version": option.challenger_version,
        "challenge_harm": _INTERVENTION_HARM,
        "cost_penalty": penalty,
        "expected_post_challenge_utility": expected_post,
        "outcome_probabilities": {
            "pass": p_pass,
            "fail": p_fail,
            "inconclusive_or_unavailable": p_inconclusive,
        },
        "posterior_correct": {
            "pass": 1.0,
            "fail": 0.0,
            "inconclusive_or_unavailable": correct_given_inconclusive,
        },
        "p_pass_given_correct": _rate_provenance(option.p_pass_given_correct),
        "p_fail_given_wrong": _rate_provenance(option.p_fail_given_wrong),
        "voi_net": voi_net,
        "outcome_model": "simplified_bayes_v0",
        "posterior_status": "model_internal_uncalibrated",
        "assumption": "idealized: P(PASS|wrong)=0 and P(FAIL|correct)=0",
    }

    candidate = AdaptiveCandidate(
        action=AdaptiveAction.CHALLENGE,
        expected_utility=challenge_utility,
        feasible=feasible,
        infeasible_reason=infeasible_reason,
        net_gain_over_best_now=voi_net,
        estimated_cost_usd=option.cost.usd,
        estimated_latency_ms=option.cost.latency_ms,
        challenger=option.challenger,
        challenger_version=option.challenger_version,
        detail=detail,
    )
    return _ChallengeEvaluation(
        option=option,
        candidate=candidate,
        voi_net=voi_net,
        budget_feasible=budget_feasible,
    )


def _challenge_eligible(evaluation: _ChallengeEvaluation, policy: AdaptivePolicy) -> bool:
    voi = evaluation.voi_net
    return (
        evaluation.candidate.feasible
        and voi > EPS
        and voi > policy.tau_gain + EPS
        and voi >= policy.tau_challenge - EPS
    )


def _challenge_priority(evaluation: _ChallengeEvaluation) -> tuple[float, float, int, str, str]:
    """Canonical tie-break for challenge selection."""

    candidate = evaluation.candidate
    return (
        -candidate.expected_utility,
        candidate.estimated_cost_usd,
        candidate.estimated_latency_ms,
        evaluation.option.challenger,
        evaluation.option.challenger_version,
    )


def _degraded_reasons(
    *,
    accept_rate: RateEstimate,
    options: tuple[ChallengeOption, ...],
) -> list[str]:
    reasons: list[str] = []
    if accept_rate.rate_type is ScoreType.UNCALIBRATED_HEURISTIC:
        reasons.append("accept_rate:uncalibrated_heuristic")
    for option in options:
        prefix = f"{option.challenger}@{option.challenger_version}"
        if option.p_pass_given_correct.rate_type is ScoreType.UNCALIBRATED_HEURISTIC:
            reasons.append(f"{prefix}:p_pass_given_correct:uncalibrated_heuristic")
        if option.p_fail_given_wrong.rate_type is ScoreType.UNCALIBRATED_HEURISTIC:
            reasons.append(f"{prefix}:p_fail_given_wrong:uncalibrated_heuristic")
    return reasons


def _provenance(
    *,
    accept_rate: RateEstimate,
    options: tuple[ChallengeOption, ...],
    degraded_reasons: list[str],
) -> dict[str, Any]:
    return {
        "accept_rate": _rate_provenance(accept_rate),
        "challenge_priors": {
            f"{option.challenger}@{option.challenger_version}": {
                "challenger": option.challenger,
                "challenger_version": option.challenger_version,
                "p_pass_given_correct": _rate_provenance(option.p_pass_given_correct),
                "p_fail_given_wrong": _rate_provenance(option.p_fail_given_wrong),
            }
            for option in options
        },
        "degraded_reasons": degraded_reasons,
        "evidence_guard": "deferred",
        "outcome_model": "simplified_bayes_v0",
    }


def _build_decision(
    *,
    chosen_action: AdaptiveAction,
    terminal_reason: AdaptiveTerminalReason,
    candidates: tuple[AdaptiveCandidate, ...],
    options: tuple[ChallengeOption, ...],
    evidence: tuple[EvidenceItem, ...],
    policy: AdaptivePolicy,
    budget_exhausted: bool,
    degraded: bool,
    accept_rate: RateEstimate,
    degraded_reasons: list[str],
    selected: _ChallengeEvaluation | None = None,
) -> AdaptiveDecision:
    if selected is None:
        challenger = None
        challenger_version = None
        detail: dict[str, Any] = {"selected_action": chosen_action.value}
    else:
        challenger = selected.option.challenger
        challenger_version = selected.option.challenger_version
        detail = {
            "challenger": challenger,
            "challenger_version": challenger_version,
            "voi_net": selected.voi_net,
            "expected_utility": selected.candidate.expected_utility,
        }

    return AdaptiveDecision(
        chosen_action=chosen_action,
        terminal_reason=terminal_reason,
        candidates=candidates,
        policy_version=policy.policy_version,
        budget_exhausted=budget_exhausted,
        degraded=degraded,
        provenance=_provenance(
            accept_rate=accept_rate,
            options=options,
            degraded_reasons=degraded_reasons,
        ),
        evidence=evidence,
        challenger=challenger,
        challenger_version=challenger_version,
        detail=detail,
    )


def decide_adaptive(request: AdaptiveRequest) -> AdaptiveDecision:
    """Choose the next action for one episode. Pure and deterministic.

    Order of operations:

    1. score the baseline ``ACCEPT`` and ``ABSTAIN`` actions;
    2. score every ``CHALLENGE`` option with the simplified value-of-information
       model and mark it infeasible under budget or the challenge cap;
    3. select the eligible challenge with the highest expected utility if its
       net value clears ``tau_gain``/``tau_challenge``;
    4. otherwise return ``ACCEPT`` or ``ABSTAIN`` by utility.

    Evidence is preserved in the result for audit only. The authoritative
    evidence guard is deferred: no evidence status changes the utility model or
    forces acceptance in Phase 3.1.
    """

    _require(isinstance(request, AdaptiveRequest), "request must be an AdaptiveRequest")

    policy = request.policy
    accept_rate = request.accept_rate
    options = request.challenge_options
    state = request.state

    accept_utility = _accept_utility(accept_rate.success_rate, policy)
    abstain = abstain_utility(penalty=policy.abstain_penalty)
    best_now = max(accept_utility, abstain)

    cap_ok = request.challenges_used < policy.max_challenges
    evaluations = [
        _evaluate_challenge(
            option=option,
            accept_rate=accept_rate.success_rate,
            best_now=best_now,
            abstain=abstain,
            policy=policy,
            state=state,
            cap_ok=cap_ok,
        )
        for option in options
    ]
    budget_exhausted = bool(options) and not any(ev.budget_feasible for ev in evaluations)

    accept_candidate = AdaptiveCandidate(
        action=AdaptiveAction.ACCEPT,
        expected_utility=accept_utility,
        feasible=True,
    )
    abstain_candidate = AdaptiveCandidate(
        action=AdaptiveAction.ABSTAIN,
        expected_utility=abstain,
        feasible=True,
    )
    challenge_candidates = tuple(
        ev.candidate
        for ev in sorted(
            evaluations,
            key=lambda e: (e.option.challenger, e.option.challenger_version),
        )
    )
    candidates: tuple[AdaptiveCandidate, ...] = (
        accept_candidate,
        *challenge_candidates,
        abstain_candidate,
    )

    degraded_reasons = _degraded_reasons(accept_rate=accept_rate, options=options)
    degraded = bool(degraded_reasons)

    eligible = [ev for ev in evaluations if _challenge_eligible(ev, policy)]
    if eligible:
        selected = min(eligible, key=_challenge_priority)
        return _build_decision(
            chosen_action=AdaptiveAction.CHALLENGE,
            terminal_reason=AdaptiveTerminalReason.CHALLENGE_POSITIVE_VOI,
            candidates=candidates,
            options=options,
            evidence=request.evidence,
            policy=policy,
            budget_exhausted=budget_exhausted,
            degraded=degraded,
            accept_rate=accept_rate,
            degraded_reasons=degraded_reasons,
            selected=selected,
        )

    if abstain > accept_utility + EPS:
        return _build_decision(
            chosen_action=AdaptiveAction.ABSTAIN,
            terminal_reason=AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY,
            candidates=candidates,
            options=options,
            evidence=request.evidence,
            policy=policy,
            budget_exhausted=budget_exhausted,
            degraded=degraded,
            accept_rate=accept_rate,
            degraded_reasons=degraded_reasons,
        )

    if not options:
        reason = AdaptiveTerminalReason.ACCEPT_BASELINE
    elif not cap_ok:
        reason = AdaptiveTerminalReason.ACCEPT_CHALLENGE_CAP_REACHED
    elif budget_exhausted:
        reason = AdaptiveTerminalReason.ACCEPT_BUDGET_BLOCKED
    else:
        feasible_voi = [ev.voi_net for ev in evaluations if ev.budget_feasible]
        if not feasible_voi or max(feasible_voi) <= EPS:
            reason = AdaptiveTerminalReason.ACCEPT_NO_POSITIVE_CHALLENGE
        else:
            reason = AdaptiveTerminalReason.STOP_NO_WORTHWHILE_ACTION

    return _build_decision(
        chosen_action=AdaptiveAction.ACCEPT,
        terminal_reason=reason,
        candidates=candidates,
        options=options,
        evidence=request.evidence,
        policy=policy,
        budget_exhausted=budget_exhausted,
        degraded=degraded,
        accept_rate=accept_rate,
        degraded_reasons=degraded_reasons,
    )
