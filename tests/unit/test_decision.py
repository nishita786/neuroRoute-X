"""Unit tests for the pure intervention controller.

All scenarios are deterministic. No model is called; success rates are
explicitly labelled empirical group rates.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

import pytest

from neuroroute.controller.budget import BudgetState
from neuroroute.controller.decision import ActionOffer, DecisionPolicy, decide
from neuroroute.domain.enums import (
    Action,
    CalibrationStatus,
    DecisionReason,
    EvidenceStatus,
    ScoreType,
)
from neuroroute.domain.models import Budget, CostEstimate, EvidenceItem, RateEstimate
from neuroroute.errors import ValidationError

POLICY = DecisionPolicy(
    value_correct=1.0,
    penalty_wrong=3.0,
    lambda_usd=100.0,
    lambda_ms=0.0001,
    tau_gain=0.05,
    abstain_penalty=0.05,
    guard_min_score=0.90,
)


def empirical(value: float, *, n: int = 50) -> RateEstimate:
    return RateEstimate(
        success_rate=value,
        rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
        calibration_status=CalibrationStatus.NONE,
        sample_size=n,
    )


def offer(
    action: Action,
    value: float,
    *,
    usd: float = 0.0,
    ms: int = 0,
    n: int = 50,
) -> ActionOffer:
    return ActionOffer(
        action=action,
        rate=empirical(value, n=n),
        cost=CostEstimate(usd=usd, latency_ms=ms),
    )


def evidence(
    status: EvidenceStatus,
    *,
    score: float | None = 0.99,
    authoritative: bool = True,
) -> EvidenceItem:
    return EvidenceItem(
        challenger="math_symbolic",
        status=status,
        score=score,
        authoritative=authoritative,
        detail={"note": "test fixture"},
    )


def state(*, usd: float = 1.0, ms: int = 10_000) -> BudgetState:
    return BudgetState(budget=Budget(max_usd=usd, max_ms=ms))


# ---------------------------------------------------------------------------
# Verified-correct guard
# ---------------------------------------------------------------------------


def test_verified_correct_answer_is_accepted_without_escalation() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.PASS, score=0.98)],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.002, ms=5_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.reason is DecisionReason.ACCEPT_VERIFIED_CORRECT
    assert decision.guard == "authoritative_verifier_pass"
    assert decision.chosen.estimated_cost_usd == 0.0


def test_non_authoritative_pass_does_not_trigger_guard() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.PASS, score=0.99, authoritative=False)],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.002, ms=5_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE


def test_authoritative_failure_blocks_the_guard() -> None:
    decision = decide(
        evidence=[
            evidence(EvidenceStatus.PASS, score=0.99),
            evidence(EvidenceStatus.FAIL, score=0.01),
        ],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE
    assert decision.guard is None


def test_pass_below_guard_score_does_not_trigger_guard() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.PASS, score=0.50)],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE


def test_authoritative_pass_without_score_triggers_guard() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.PASS, score=None)],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.reason is DecisionReason.ACCEPT_VERIFIED_CORRECT
    assert decision.guard == "authoritative_verifier_pass"


def test_authoritative_error_blocks_the_guard() -> None:
    """An errored trusted checker is a conflict, not a silent PASS."""

    decision = decide(
        evidence=[
            evidence(EvidenceStatus.PASS, score=0.99),
            evidence(EvidenceStatus.ERROR, score=None),
        ],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE
    assert decision.guard is None


def test_authoritative_inconclusive_does_not_contradict_a_pass() -> None:
    """INCONCLUSIVE reports "no verdict", so it does not block a trusted PASS."""

    decision = decide(
        evidence=[
            evidence(EvidenceStatus.PASS, score=0.99),
            evidence(EvidenceStatus.INCONCLUSIVE, score=None),
        ],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.reason is DecisionReason.ACCEPT_VERIFIED_CORRECT


def test_authoritative_unavailable_does_not_contradict_a_pass() -> None:
    """UNAVAILABLE is "did not run", not "found wrong", so it cannot veto a PASS.

    Treating a checker outage as a FAIL would impute a failure signal, which the
    project rules forbid. An explicit FAIL or ERROR is still treated as a
    conflict (see the tests above); this asymmetry is recorded as open
    decision D46 in ``docs/PHASE1_REPORT.md``.
    """

    decision = decide(
        evidence=[
            evidence(EvidenceStatus.PASS, score=0.99),
            evidence(EvidenceStatus.UNAVAILABLE, score=None),
        ],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.reason is DecisionReason.ACCEPT_VERIFIED_CORRECT


@pytest.mark.parametrize(
    "status",
    [
        EvidenceStatus.FAIL,
        EvidenceStatus.INCONCLUSIVE,
        EvidenceStatus.UNAVAILABLE,
        EvidenceStatus.PASS,
    ],
)
def test_evidence_status_does_not_change_ranking_with_identical_rates(
    status: EvidenceStatus,
) -> None:
    """Documented Phase 1 limitation: evidence does not feed the utility model.

    With identical supplied rates, only the (non-authoritative) evidence label
    changes, and the candidate ranking must be byte-for-byte identical.
    """

    scene = dict(
        accept_rate=empirical(0.60),
        offers=[offer(Action.ESCALATE, 0.90, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    without_evidence = decide(evidence=[], **scene)
    with_evidence = decide(
        evidence=[evidence(status, score=0.0, authoritative=False)],
        **scene,
    )

    assert with_evidence.chosen_action is without_evidence.chosen_action
    assert [
        (c.action, c.expected_utility, c.feasible) for c in with_evidence.candidates
    ] == [(c.action, c.expected_utility, c.feasible) for c in without_evidence.candidates]


# ---------------------------------------------------------------------------
# Utility-based intervention
# ---------------------------------------------------------------------------


def test_low_initial_rate_with_failing_evidence_escalates() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.05)],
        accept_rate=empirical(0.30),
        offers=[offer(Action.ESCALATE, 0.90, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE
    assert decision.reason is DecisionReason.ESCALATE_EXPECTED_GAIN


def test_intervention_below_gain_threshold_is_skipped() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.40)],
        accept_rate=empirical(0.90),
        offers=[offer(Action.ESCALATE, 0.94, usd=0.0015, ms=0)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.reason is DecisionReason.ACCEPT_BELOW_GAIN_THRESHOLD


def test_no_offers_means_accept() -> None:
    decision = decide(
        evidence=[],
        accept_rate=empirical(0.90),
        offers=[],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.reason is DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED


def test_repair_beats_escalation_on_utility_tie() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.05)],
        accept_rate=empirical(0.50),
        offers=[
            offer(Action.ESCALATE, 0.90, usd=0.0, ms=0),
            offer(Action.REPAIR, 0.90, usd=0.0, ms=0),
        ],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.REPAIR


def test_accept_wins_utility_tie_with_escalation() -> None:
    decision = decide(
        evidence=[],
        accept_rate=empirical(0.80),
        offers=[offer(Action.ESCALATE, 0.80, usd=0.0, ms=0)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT


# ---------------------------------------------------------------------------
# Budget enforcement
# ---------------------------------------------------------------------------


def test_zero_budget_blocks_escalation_and_flags_exhaustion() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.05)],
        accept_rate=empirical(0.90),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.01, ms=100)],
        state=state(usd=0.0, ms=10_000),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.budget_exhausted is True
    assert decision.reason is DecisionReason.ACCEPT_NO_FEASIBLE_INTERVENTION
    escalate = next(c for c in decision.candidates if c.action is Action.ESCALATE)
    assert escalate.feasible is False
    assert escalate.infeasible_reason is not None
    assert "usd" in escalate.infeasible_reason


def test_latency_budget_blocks_escalation() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.05)],
        accept_rate=empirical(0.90),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.0, ms=1_000)],
        state=state(usd=1.0, ms=100),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.budget_exhausted is True
    escalate = next(c for c in decision.candidates if c.action is Action.ESCALATE)
    assert escalate.infeasible_reason is not None
    assert "ms" in escalate.infeasible_reason


def test_infeasible_high_utility_action_is_never_chosen() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.0)],
        accept_rate=empirical(0.10),
        offers=[offer(Action.ESCALATE, 1.0, usd=0.01, ms=0)],
        state=state(usd=0.0, ms=10_000),
        policy=POLICY,
    )
    assert decision.chosen_action is not Action.ESCALATE
    assert decision.chosen.feasible


def test_guard_reports_budget_exhaustion_honestly() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.PASS, score=0.99)],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.01, ms=0)],
        state=state(usd=0.0, ms=10_000),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.budget_exhausted is True
    assert decision.reason is DecisionReason.ACCEPT_VERIFIED_CORRECT


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------


def test_abstains_when_no_action_beats_the_abstain_penalty() -> None:
    decision = decide(
        evidence=[],
        accept_rate=empirical(0.0),
        offers=[],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ABSTAIN
    assert decision.reason is DecisionReason.ABSTAIN_LOW_SUCCESS_PROBABILITY
    assert decision.chosen.success_rate is None


def test_abstain_beats_a_weak_intervention() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.0)],
        accept_rate=empirical(0.0),
        offers=[offer(Action.ESCALATE, 0.05, usd=0.0, ms=0)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ABSTAIN


# ---------------------------------------------------------------------------
# Provenance, inputs, determinism
# ---------------------------------------------------------------------------


def test_decision_records_rate_provenance_and_propensity() -> None:
    decision = decide(
        evidence=[],
        accept_rate=empirical(0.90, n=137),
        offers=[],
        state=state(),
        policy=POLICY,
    )
    assert decision.propensity == 1.0
    assert decision.policy_version == POLICY.policy_version
    assert decision.chosen.rate_type is ScoreType.EMPIRICAL_GROUP_RATE
    assert decision.chosen.calibration_status is CalibrationStatus.NONE
    assert decision.chosen.sample_size == 137


def test_duplicate_offers_are_rejected() -> None:
    with pytest.raises(ValidationError):
        decide(
            evidence=[],
            accept_rate=empirical(0.5),
            offers=[
                offer(Action.ESCALATE, 0.9, usd=0.0, ms=0),
                offer(Action.ESCALATE, 0.8, usd=0.0, ms=0),
            ],
            state=state(),
            policy=POLICY,
        )


@pytest.mark.parametrize("action", [Action.ACCEPT, Action.ABSTAIN, Action.REJECT])
def test_offers_must_be_interventions(action: Action) -> None:
    with pytest.raises(ValidationError):
        ActionOffer(
            action=action,
            rate=empirical(0.9),
            cost=CostEstimate(usd=0.0, latency_ms=0),
        )


def test_decision_is_deterministic() -> None:
    kwargs = dict(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.1)],
        accept_rate=empirical(0.4),
        offers=[offer(Action.ESCALATE, 0.9, usd=0.001, ms=500)],
        state=state(),
        policy=POLICY,
    )
    assert decide(**kwargs) == decide(**kwargs)


def test_candidates_always_include_accept_and_abstain() -> None:
    decision = decide(
        evidence=[],
        accept_rate=empirical(0.9),
        offers=[offer(Action.ESCALATE, 0.9, usd=0.0, ms=0)],
        state=state(),
        policy=POLICY,
    )
    actions = [c.action for c in decision.candidates]
    assert Action.ACCEPT in actions
    assert Action.ABSTAIN in actions


def test_randomized_invariants() -> None:
    """Budget adherence and determinism across 200 pseudo-random scenes."""

    rng = random.Random(20261207)
    usd_choices = [0.0, 0.0005, 0.01, 1.0]
    ms_choices = [0, 100, 1_000, 10_000]
    cost_choices = [0.0, 0.0002, 0.001, 0.02]
    latency_choices = [0, 200, 2_000, 20_000]

    for _ in range(200):
        current = state(usd=rng.choice(usd_choices), ms=rng.choice(ms_choices))
        accept = empirical(round(rng.random(), 3), n=rng.randint(1, 200))

        offers: list[ActionOffer] = []
        if rng.random() < 0.7:
            offers.append(
                offer(
                    Action.REPAIR,
                    round(rng.random(), 3),
                    usd=rng.choice(cost_choices),
                    ms=rng.choice(latency_choices),
                )
            )
        if rng.random() < 0.7:
            offers.append(
                offer(
                    Action.ESCALATE,
                    round(rng.random(), 3),
                    usd=rng.choice(cost_choices),
                    ms=rng.choice(latency_choices),
                )
            )

        scene_evidence: list[EvidenceItem] = []
        if rng.random() < 0.4:
            scene_evidence.append(
                evidence(
                    EvidenceStatus.PASS if rng.random() < 0.5 else EvidenceStatus.FAIL,
                    score=round(rng.random(), 3),
                    authoritative=rng.random() < 0.8,
                )
            )

        decision = decide(
            evidence=scene_evidence,
            accept_rate=accept,
            offers=offers,
            state=current,
            policy=POLICY,
        )

        assert decision.chosen.feasible
        assert decision.chosen.action in {
            Action.ACCEPT,
            Action.REPAIR,
            Action.ESCALATE,
            Action.ABSTAIN,
        }
        if decision.chosen.action in {Action.REPAIR, Action.ESCALATE}:
            assert decision.chosen.estimated_cost_usd <= current.remaining_usd + 1e-9
            assert decision.chosen.estimated_latency_ms <= current.remaining_ms
        else:
            assert decision.chosen.estimated_cost_usd == 0.0

        again = decide(
            evidence=scene_evidence,
            accept_rate=accept,
            offers=offers,
            state=current,
            policy=POLICY,
        )
        assert again == decision


def test_guard_overrides_abstention() -> None:
    """A proven-correct answer must not be withheld just because the prior is low."""

    decision = decide(
        evidence=[evidence(EvidenceStatus.PASS, score=0.99)],
        accept_rate=empirical(0.0),
        offers=[],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ACCEPT
    assert decision.reason is DecisionReason.ACCEPT_VERIFIED_CORRECT


def test_guard_can_be_disabled() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.PASS, score=0.99)],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.0, ms=0)],
        state=state(),
        policy=replace(POLICY, guard_enabled=False),
    )
    assert decision.chosen_action is Action.ESCALATE
    assert decision.guard is None


def test_inconclusive_evidence_does_not_trigger_the_guard() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.INCONCLUSIVE, score=0.5)],
        accept_rate=empirical(0.50),
        offers=[offer(Action.ESCALATE, 0.99, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE


def test_zero_cost_intervention_is_allowed_under_zero_usd_budget() -> None:
    decision = decide(
        evidence=[evidence(EvidenceStatus.FAIL, score=0.05)],
        accept_rate=empirical(0.40),
        offers=[offer(Action.ESCALATE, 0.95, usd=0.0, ms=0)],
        state=state(usd=0.0, ms=1_000),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE
    assert decision.budget_exhausted is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"tau_gain": -0.1},
        {"guard_min_score": 1.5},
        {"penalty_wrong": -1.0},
        {"lambda_usd": -1.0},
        {"policy_version": "  "},
    ],
)
def test_policy_rejects_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DecisionPolicy(**overrides)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Phase 1.2 input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", [0, 1, False, True, "greedy", {}, object()])
def test_policy_must_be_a_decision_policy_or_none(policy: object) -> None:
    """A falsy non-policy must not be silently replaced by the default policy."""

    with pytest.raises(ValidationError):
        decide(
            evidence=[],
            accept_rate=empirical(0.90),
            offers=[],
            state=state(),
            policy=policy,  # type: ignore[arg-type]
        )


def test_policy_none_uses_the_default_policy() -> None:
    decision = decide(
        evidence=[],
        accept_rate=empirical(0.90),
        offers=[],
        state=state(),
        policy=None,
    )
    assert decision.policy_version == DecisionPolicy().policy_version


def test_evidence_must_contain_evidence_items() -> None:
    with pytest.raises(ValidationError):
        decide(
            evidence=[{"status": EvidenceStatus.PASS}],  # type: ignore[list-item]
            accept_rate=empirical(0.90),
            offers=[],
            state=state(),
            policy=POLICY,
        )


@pytest.mark.parametrize("evidence_input", [None, 42])
def test_evidence_must_be_iterable(evidence_input: object) -> None:
    with pytest.raises(ValidationError):
        decide(
            evidence=evidence_input,  # type: ignore[arg-type]
            accept_rate=empirical(0.90),
            offers=[],
            state=state(),
            policy=POLICY,
        )


def test_evidence_items_are_materialised_once() -> None:
    """A generator cannot be half-consumed by the two guard scans.

    The failure comes first, so a streaming first scan would stop at the later
    PASS, leave the generator exhausted, and miss the failure — wrongly firing
    the guard.
    """

    generated = (
        item
        for item in (
            evidence(EvidenceStatus.FAIL, score=0.05),
            evidence(EvidenceStatus.PASS, score=0.99),
        )
    )
    decision = decide(
        evidence=generated,  # type: ignore[arg-type]
        accept_rate=empirical(0.40),
        offers=[offer(Action.ESCALATE, 0.90, usd=0.001, ms=1_000)],
        state=state(),
        policy=POLICY,
    )
    assert decision.chosen_action is Action.ESCALATE
    assert decision.guard is None


@pytest.mark.parametrize("value", [1, 0, "true", "false", None])
def test_guard_enabled_must_be_a_strict_bool(value: object) -> None:
    with pytest.raises(ValidationError):
        DecisionPolicy(guard_enabled=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [True, False, -0.01, 1.01, math.nan, math.inf, "0.9", None],
)
def test_guard_min_score_must_be_a_finite_unit_interval_number(value: object) -> None:
    with pytest.raises(ValidationError):
        DecisionPolicy(guard_min_score=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0.0, 0.5, 0.90, 1.0])
def test_guard_min_score_accepts_unit_interval_bounds(value: float) -> None:
    assert DecisionPolicy(guard_min_score=value).guard_min_score == value
