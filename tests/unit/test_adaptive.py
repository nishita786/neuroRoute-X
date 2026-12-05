"""Deterministic unit tests for the Phase 3.1 adaptive controller.

No model, network, filesystem or subprocess access. Every rate is explicitly
labelled, and all numbers are either hand-computed or simple boundary cases.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest

from neuroroute.controller.adaptive import (
    AdaptiveAction,
    AdaptiveCandidate,
    AdaptiveDecision,
    AdaptivePolicy,
    AdaptiveRequest,
    AdaptiveTerminalReason,
    ChallengeOption,
    decide_adaptive,
)
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import CalibrationStatus, EvidenceStatus, ScoreType
from neuroroute.domain.models import Budget, CostEstimate, EvidenceItem, RateEstimate
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError

ZERO_COST = AdaptivePolicy(lambda_usd=0.0, lambda_ms=0.0)


def empirical(value: float, *, n: int = 50, note: str = "fixture group") -> RateEstimate:
    return RateEstimate(
        success_rate=value,
        rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
        calibration_status=CalibrationStatus.NONE,
        sample_size=n,
        note=note,
    )


def heuristic(value: float, *, note: str = "fixture heuristic") -> RateEstimate:
    return RateEstimate(
        success_rate=value,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        note=note,
    )


def calibrated(value: float, *, n: int = 200) -> RateEstimate:
    return RateEstimate(
        success_rate=value,
        rate_type=ScoreType.CALIBRATED_PROBABILITY,
        calibration_status=CalibrationStatus.CALIBRATED,
        sample_size=n,
        note="fixture calibration artifact",
    )


def budget_state(*, usd: float = 1.0, ms: int = 10_000) -> BudgetState:
    return BudgetState(budget=Budget(max_usd=usd, max_ms=ms))


def option(
    name: str = "math_benchmark",
    version: str = "1",
    *,
    p_pass: float | RateEstimate = 0.8,
    p_fail: float | RateEstimate = 0.8,
    usd: float = 0.0,
    ms: int = 0,
) -> ChallengeOption:
    return ChallengeOption(
        challenger=name,
        challenger_version=version,
        cost=CostEstimate(usd=usd, latency_ms=ms),
        p_pass_given_correct=p_pass if isinstance(p_pass, RateEstimate) else empirical(p_pass),
        p_fail_given_wrong=p_fail if isinstance(p_fail, RateEstimate) else empirical(p_fail),
    )


def request(
    accept_rate: RateEstimate | None = None,
    *,
    options: tuple[ChallengeOption, ...] = (),
    state: BudgetState | None = None,
    evidence: tuple[EvidenceItem, ...] = (),
    used: int = 0,
    policy: AdaptivePolicy = ZERO_COST,
) -> AdaptiveRequest:
    return AdaptiveRequest(
        accept_rate=empirical(0.8) if accept_rate is None else accept_rate,
        state=budget_state() if state is None else state,
        challenge_options=options,
        evidence=evidence,
        challenges_used=used,
        policy=policy,
    )


def challenge_candidate(
    *,
    name: str = "checker",
    version: str = "1",
    detail: Mapping[str, Any] | None = None,
) -> AdaptiveCandidate:
    payload = {"challenger": name, "challenger_version": version}
    if detail is not None:
        payload = dict(detail)
    return AdaptiveCandidate(
        action=AdaptiveAction.CHALLENGE,
        expected_utility=0.1,
        feasible=True,
        net_gain_over_best_now=0.1,
        challenger=name,
        challenger_version=version,
        detail=payload,
    )


def accept_candidate(*, feasible: bool = True) -> AdaptiveCandidate:
    return AdaptiveCandidate(
        action=AdaptiveAction.ACCEPT,
        expected_utility=0.0,
        feasible=feasible,
        infeasible_reason=None if feasible else "test",
    )


def abstain_candidate() -> AdaptiveCandidate:
    return AdaptiveCandidate(
        action=AdaptiveAction.ABSTAIN,
        expected_utility=-0.05,
        feasible=True,
    )


def make_decision(**overrides: Any) -> AdaptiveDecision:
    values: dict[str, Any] = {
        "chosen_action": AdaptiveAction.ACCEPT,
        "terminal_reason": AdaptiveTerminalReason.ACCEPT_BASELINE,
        "candidates": (accept_candidate(),),
        "policy_version": "test-v0",
        "budget_exhausted": False,
        "degraded": False,
        "provenance": {},
    }
    values.update(overrides)
    return AdaptiveDecision(**values)


def _mapping_keys(mapping: Mapping[str, Any]) -> list[str]:
    keys: list[str] = []
    for key, value in mapping.items():
        keys.append(key)
        if isinstance(value, Mapping):
            keys.extend(_mapping_keys(value))
    return keys


# ---------------------------------------------------------------------------
# Selection behaviour
# ---------------------------------------------------------------------------


def test_high_accept_rate_rejects_low_value_challenge() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.95),
            options=(option(usd=0.01),),
            policy=AdaptivePolicy(lambda_usd=100.0, lambda_ms=0.0),
        )
    )

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_NO_POSITIVE_CHALLENGE
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.net_gain_over_best_now is not None
    assert challenge.net_gain_over_best_now <= 0.0


def test_low_accept_rate_selects_informative_challenge() -> None:
    decision = decide_adaptive(request(empirical(0.4), options=(option(),)))

    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    assert decision.terminal_reason is AdaptiveTerminalReason.CHALLENGE_POSITIVE_VOI
    assert decision.challenger == "math_benchmark"
    assert decision.challenger_version == "1"
    assert decision.detail["challenger"] == "math_benchmark"
    assert decision.detail["challenger_version"] == "1"

    chosen = next(
        c
        for c in decision.candidates
        if c.action is AdaptiveAction.CHALLENGE and c.challenger == "math_benchmark"
    )
    assert chosen.feasible
    assert chosen.detail["challenger"] == "math_benchmark"
    assert chosen.detail["challenger_version"] == "1"


def test_negative_voi_is_not_selected() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.9),
            options=(option(p_pass=0.5, p_fail=0.5, usd=0.01),),
            policy=AdaptivePolicy(lambda_usd=100.0, lambda_ms=0.0),
        )
    )

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_NO_POSITIVE_CHALLENGE


def test_positive_voi_below_gain_threshold_is_not_selected() -> None:
    policy = replace(ZERO_COST, tau_gain=0.5)
    decision = decide_adaptive(
        request(
            empirical(0.8),
            options=(option(p_pass=0.7, p_fail=0.7),),
            policy=policy,
        )
    )

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.STOP_NO_WORTHWHILE_ACTION
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.net_gain_over_best_now is not None
    assert 0.05 < challenge.net_gain_over_best_now < 0.5


def test_challenge_infeasible_by_usd_budget() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.8),
            options=(option(usd=1.0),),
            state=budget_state(usd=0.5),
        )
    )

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_BUDGET_BLOCKED
    assert decision.budget_exhausted is True
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.feasible is False
    assert challenge.infeasible_reason == "usd"


def test_challenge_infeasible_by_latency_budget() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.8),
            options=(option(ms=5_000),),
            state=budget_state(ms=1_000),
        )
    )

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_BUDGET_BLOCKED
    assert decision.budget_exhausted is True
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.infeasible_reason == "ms"


def test_challenge_cap_prevents_repeated_intervention() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.8),
            options=(option(),),
            used=1,
            policy=replace(ZERO_COST, max_challenges=1),
        )
    )

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_CHALLENGE_CAP_REACHED
    assert decision.budget_exhausted is False
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.feasible is False
    assert challenge.infeasible_reason == "challenge_cap_reached"


def test_zero_challenge_cap_blocks_all_challenges() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.8),
            options=(option(),),
            policy=replace(ZERO_COST, max_challenges=0),
        )
    )

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_CHALLENGE_CAP_REACHED


def test_abstain_when_accept_utility_is_too_low() -> None:
    decision = decide_adaptive(request(empirical(0.0)))

    assert decision.chosen_action is AdaptiveAction.ABSTAIN
    assert decision.terminal_reason is AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY


def test_informationless_challenge_is_not_selected() -> None:
    decision = decide_adaptive(request(empirical(0.9), options=(option(p_pass=0.0, p_fail=0.0),)))

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_NO_POSITIVE_CHALLENGE
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.net_gain_over_best_now == pytest.approx(0.0)


def test_abstain_is_best_now_and_challenge_must_beat_it() -> None:
    decision = decide_adaptive(request(empirical(0.2), options=(option(p_pass=0.8, p_fail=0.8),)))

    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    assert decision.terminal_reason is AdaptiveTerminalReason.CHALLENGE_POSITIVE_VOI
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.net_gain_over_best_now is not None
    assert challenge.net_gain_over_best_now > 0.05


def test_challenge_below_gain_threshold_loses_to_abstain() -> None:
    policy = replace(ZERO_COST, tau_gain=1.0)
    decision = decide_adaptive(
        request(empirical(0.2), options=(option(p_pass=0.8, p_fail=0.8),), policy=policy)
    )

    assert decision.chosen_action is AdaptiveAction.ABSTAIN
    assert decision.terminal_reason is AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY


def test_one_feasible_positive_option_beats_one_infeasible_option() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.4),
            options=(
                option(name="expensive", usd=10.0),
                option(name="cheap", usd=0.0),
            ),
            state=budget_state(usd=1.0),
        )
    )

    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    assert decision.challenger == "cheap"
    assert decision.budget_exhausted is False


def test_all_options_infeasible_and_abstain_wins() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.0),
            options=(option(usd=10.0),),
            state=budget_state(usd=1.0),
        )
    )

    assert decision.chosen_action is AdaptiveAction.ABSTAIN
    assert decision.terminal_reason is AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY
    assert decision.budget_exhausted is True


def test_no_options_is_baseline_accept() -> None:
    decision = decide_adaptive(request(empirical(0.8)))

    assert decision.chosen_action is AdaptiveAction.ACCEPT
    assert decision.terminal_reason is AdaptiveTerminalReason.ACCEPT_BASELINE
    assert decision.challenger is None
    assert decision.challenger_version is None


# ---------------------------------------------------------------------------
# Determinism, arithmetic and accounting
# ---------------------------------------------------------------------------


def test_voi_matches_hand_calculated_example() -> None:
    decision = decide_adaptive(request(empirical(0.4), options=(option(p_pass=0.8, p_fail=0.8),)))

    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    # U_accept = 0.4*1 - 0.6*3 = -1.4; U_abstain = -0.05; U_best_now = -0.05.
    # E[U_post] = 0.32*1 + 0.48*(-0.05) + 0.20*(-0.05) = 0.286.
    # VOI_net = 0.286 - (-0.05) = 0.336.
    assert challenge.expected_utility == pytest.approx(0.286)
    assert challenge.net_gain_over_best_now == pytest.approx(0.336)
    assert challenge.detail["expected_post_challenge_utility"] == pytest.approx(0.286)
    assert challenge.detail["cost_penalty"] == pytest.approx(0.0)
    assert challenge.detail["challenge_harm"] == pytest.approx(0.0)
    assert challenge.detail["posterior_status"] == "model_internal_uncalibrated"


def test_monetary_penalty_counted_exactly_once() -> None:
    policy = replace(ZERO_COST, lambda_usd=10.0)
    decision = decide_adaptive(
        request(empirical(0.4), options=(option(usd=0.05),), policy=policy)
    )

    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    expected_post = challenge.detail["expected_post_challenge_utility"]
    assert challenge.expected_utility == pytest.approx(expected_post - 0.5)
    assert challenge.detail["cost_penalty"] == pytest.approx(0.5)


def test_latency_penalty_counted_exactly_once() -> None:
    policy = replace(ZERO_COST, lambda_ms=0.01)
    decision = decide_adaptive(
        request(empirical(0.4), options=(option(ms=100),), policy=policy)
    )

    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    expected_post = challenge.detail["expected_post_challenge_utility"]
    assert challenge.expected_utility == pytest.approx(expected_post - 1.0)
    assert challenge.detail["cost_penalty"] == pytest.approx(1.0)


def test_exact_budget_equality_is_feasible() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.4),
            options=(option(usd=0.01, ms=100),),
            state=budget_state(usd=0.01, ms=100),
        )
    )

    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    assert decision.budget_exhausted is False


def test_deterministic_tie_break_prefers_challenger_name() -> None:
    policy = ZERO_COST
    options = (
        option(name="beta", version="1"),
        option(name="alpha", version="1"),
    )
    first = decide_adaptive(request(empirical(0.4), options=options, policy=policy))
    second = decide_adaptive(request(empirical(0.4), options=options, policy=policy))

    assert first == second
    assert first.chosen_action is AdaptiveAction.CHALLENGE
    assert first.challenger == "alpha"


def test_candidates_are_ordered_canonically() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.4),
            options=(option(name="zeta"), option(name="alpha")),
        )
    )
    challenge_names = [
        c.challenger for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE
    ]
    assert challenge_names == ["alpha", "zeta"]


def test_budget_state_is_not_mutated() -> None:
    state = budget_state(usd=1.0, ms=5_000)
    decision = decide_adaptive(request(empirical(0.4), options=(option(),), state=state))

    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    assert state.remaining_usd == 1.0
    assert state.remaining_ms == 5_000
    assert state.reservations == ()


# ---------------------------------------------------------------------------
# Provenance, degraded semantics and evidence
# ---------------------------------------------------------------------------


def test_heuristic_accept_rate_sets_degraded_and_preserves_provenance() -> None:
    decision = decide_adaptive(request(heuristic(0.8)))

    assert decision.degraded is True
    provenance = decision.provenance["accept_rate"]
    assert provenance["rate_type"] == "uncalibrated_heuristic"
    assert provenance["calibration_status"] == "none"
    assert provenance["sample_size"] is None
    assert "accept_rate:uncalibrated_heuristic" in decision.provenance["degraded_reasons"]


def test_heuristic_challenge_priors_set_degraded() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.4),
            options=(
                option(
                    p_pass=heuristic(0.7),
                    p_fail=heuristic(0.6),
                ),
            ),
        )
    )

    assert decision.degraded is True
    reasons = decision.provenance["degraded_reasons"]
    assert "math_benchmark@1:p_pass_given_correct:uncalibrated_heuristic" in reasons
    assert "math_benchmark@1:p_fail_given_wrong:uncalibrated_heuristic" in reasons


def test_small_empirical_sample_is_preserved_without_reliability_claim() -> None:
    decision = decide_adaptive(request(empirical(0.8, n=2)))

    assert decision.degraded is False
    provenance = decision.provenance["accept_rate"]
    assert provenance["rate_type"] == "empirical_group_rate"
    assert provenance["sample_size"] == 2


def test_calibrated_rate_is_not_degraded() -> None:
    decision = decide_adaptive(request(calibrated(0.8)))

    assert decision.degraded is False
    provenance = decision.provenance["accept_rate"]
    assert provenance["rate_type"] == "calibrated_probability"
    assert provenance["calibration_status"] == "calibrated"


def test_provenance_does_not_encode_a_reliability_flag() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.4, n=2),
            options=(option(p_pass=empirical(0.8, n=3), p_fail=empirical(0.7, n=3)),),
        )
    )

    keys = _mapping_keys(decision.provenance)
    assert not any("reliable" in key for key in keys)
    assert not any("calibrated_true" in key for key in keys)
    assert decision.provenance["accept_rate"]["sample_size"] == 2


def test_unavailable_and_inconclusive_evidence_are_preserved_but_not_success() -> None:
    evidence = (
        EvidenceItem(
            challenger="math_benchmark",
            status=EvidenceStatus.UNAVAILABLE,
            score=1.0,
            authoritative=True,
        ),
        EvidenceItem(
            challenger="code_benchmark",
            status=EvidenceStatus.INCONCLUSIVE,
            score=0.99,
            authoritative=True,
        ),
    )
    decision = decide_adaptive(request(empirical(0.0), evidence=evidence))

    assert decision.chosen_action is AdaptiveAction.ABSTAIN
    assert decision.terminal_reason is AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY
    assert decision.evidence == evidence
    assert decision.provenance["evidence_guard"] == "deferred"


def test_authoritative_pass_guard_is_deferred_in_phase_3_1() -> None:
    evidence = (
        EvidenceItem(
            challenger="math_benchmark",
            status=EvidenceStatus.PASS,
            score=0.99,
            authoritative=True,
        ),
    )
    decision = decide_adaptive(request(empirical(0.0), evidence=evidence))

    # An authoritative PASS would force ACCEPT in Phase 1's guard. Phase 3.1
    # deliberately does not implement that guard, so the low accept-rate still
    # leads to abstention.
    assert decision.chosen_action is AdaptiveAction.ABSTAIN
    assert decision.terminal_reason is AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY


def test_no_evidence_and_empirical_rate_is_not_degraded() -> None:
    decision = decide_adaptive(request(empirical(0.8)))
    assert decision.evidence == ()
    assert decision.degraded is False


# ---------------------------------------------------------------------------
# Validation and boundary cases
# ---------------------------------------------------------------------------


def test_policy_rejects_invalid_weights_and_thresholds() -> None:
    with pytest.raises(ValidationError):
        AdaptivePolicy(value_correct=0.0, penalty_wrong=0.0)
    with pytest.raises(ValidationError):
        AdaptivePolicy(lambda_usd=-1.0)
    with pytest.raises(ValidationError):
        AdaptivePolicy(lambda_ms=-1.0)
    with pytest.raises(ValidationError):
        AdaptivePolicy(tau_gain=-1.0)
    with pytest.raises(ValidationError):
        AdaptivePolicy(tau_challenge=-1.0)
    with pytest.raises(ValidationError):
        AdaptivePolicy(abstain_penalty=-1.0)
    with pytest.raises(ValidationError):
        AdaptivePolicy(max_challenges=-1)
    with pytest.raises(ValidationError):
        AdaptivePolicy(max_challenges=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AdaptivePolicy(policy_version=" ")


def test_challenge_option_rejects_invalid_identity_and_types() -> None:
    with pytest.raises(ValidationError):
        option(name=" ")
    with pytest.raises(ValidationError):
        option(version="")
    with pytest.raises(ValidationError):
        ChallengeOption(
            challenger="x",
            challenger_version="1",
            cost=Budget(max_usd=1.0, max_ms=1),  # type: ignore[arg-type]
            p_pass_given_correct=empirical(0.8),
            p_fail_given_wrong=empirical(0.8),
        )
    with pytest.raises(ValidationError):
        ChallengeOption(
            challenger="x",
            challenger_version="1",
            cost=CostEstimate(usd=0.0, latency_ms=0),
            p_pass_given_correct=0.8,  # type: ignore[arg-type]
            p_fail_given_wrong=empirical(0.8),
        )


def test_heuristic_rate_must_not_carry_a_sample_size() -> None:
    bad = RateEstimate(
        success_rate=0.8,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=10,
    )
    with pytest.raises(ValidationError):
        AdaptiveRequest(accept_rate=bad, state=budget_state())
    with pytest.raises(ValidationError):
        option(p_pass=bad)


def test_request_rejects_invalid_inputs() -> None:
    with pytest.raises(ValidationError):
        AdaptiveRequest(accept_rate=0.8, state=budget_state())  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AdaptiveRequest(accept_rate=empirical(0.8), state="not-a-state")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AdaptiveRequest(
            accept_rate=empirical(0.8),
            state=budget_state(),
            challenges_used=-1,
        )
    with pytest.raises(ValidationError):
        AdaptiveRequest(
            accept_rate=empirical(0.8),
            state=budget_state(),
            challenges_used=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        AdaptiveRequest(
            accept_rate=empirical(0.8),
            state=budget_state(),
            evidence=(object(),),  # type: ignore[arg-type]
        )


def test_duplicate_challenge_options_are_rejected() -> None:
    duplicate = option(name="same", version="1")
    with pytest.raises(ValidationError):
        request(empirical(0.4), options=(duplicate, duplicate))


def test_same_name_with_different_version_is_not_a_duplicate() -> None:
    decision = decide_adaptive(
        request(
            empirical(0.4),
            options=(option(name="same", version="1"), option(name="same", version="2")),
        )
    )
    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    challenge_names = [
        (c.challenger, c.challenger_version)
        for c in decision.candidates
        if c.action is AdaptiveAction.CHALLENGE
    ]
    assert challenge_names == [("same", "1"), ("same", "2")]


def test_candidate_requires_consistent_feasibility() -> None:
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=0.0,
            feasible=False,
        )
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=0.0,
            feasible=True,
            infeasible_reason="usd",
        )


def test_challenge_candidate_requires_identity_and_matching_detail() -> None:
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.CHALLENGE,
            expected_utility=0.0,
            feasible=True,
            net_gain_over_best_now=0.1,
        )
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.CHALLENGE,
            expected_utility=0.0,
            feasible=True,
            net_gain_over_best_now=0.1,
            challenger="x",
            challenger_version="1",
            detail={},
        )
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.CHALLENGE,
            expected_utility=0.0,
            feasible=True,
            net_gain_over_best_now=0.1,
            challenger="x",
            challenger_version="1",
            detail={"challenger": "y", "challenger_version": "1"},
        )


def test_non_challenge_candidate_cannot_carry_challenger_fields() -> None:
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=0.0,
            feasible=True,
            challenger="x",
        )
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ABSTAIN,
            expected_utility=-0.05,
            feasible=True,
            net_gain_over_best_now=0.1,
        )


def test_decision_requires_a_matching_terminal_reason() -> None:
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.ACCEPT,
            terminal_reason=AdaptiveTerminalReason.ABSTAIN_LOW_EXPECTED_UTILITY,
        )
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.ABSTAIN,
            terminal_reason=AdaptiveTerminalReason.ACCEPT_BASELINE,
            candidates=(abstain_candidate(),),
        )
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.CHALLENGE,
            terminal_reason=AdaptiveTerminalReason.ACCEPT_BASELINE,
            candidates=(challenge_candidate(),),
            challenger="checker",
            challenger_version="1",
            detail={"challenger": "checker", "challenger_version": "1"},
        )


def test_decision_requires_chosen_action_in_candidates() -> None:
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.ACCEPT,
            candidates=(abstain_candidate(),),
        )


def test_decision_challenge_identity_must_match_a_candidate() -> None:
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.CHALLENGE,
            terminal_reason=AdaptiveTerminalReason.CHALLENGE_POSITIVE_VOI,
            candidates=(challenge_candidate(name="checker", version="1"),),
            challenger="other",
            challenger_version="1",
            detail={"challenger": "other", "challenger_version": "1"},
        )


def test_decision_challenge_requires_detail_identity() -> None:
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.CHALLENGE,
            terminal_reason=AdaptiveTerminalReason.CHALLENGE_POSITIVE_VOI,
            candidates=(challenge_candidate(),),
            challenger="checker",
            challenger_version="1",
            detail={},
        )


def test_decision_rejects_challenger_fields_on_non_challenge_actions() -> None:
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.ACCEPT,
            terminal_reason=AdaptiveTerminalReason.ACCEPT_BASELINE,
            challenger="checker",
        )


def test_decision_requires_feasible_chosen_candidate() -> None:
    with pytest.raises(ValidationError):
        make_decision(
            chosen_action=AdaptiveAction.ACCEPT,
            candidates=(accept_candidate(feasible=False),),
        )


def test_boundary_rates_zero_and_one() -> None:
    zero = decide_adaptive(request(empirical(0.0)))
    one = decide_adaptive(request(empirical(1.0)))
    assert zero.chosen_action is AdaptiveAction.ABSTAIN
    assert one.chosen_action is AdaptiveAction.ACCEPT


def test_boundary_abstain_penalty_zero() -> None:
    policy = replace(ZERO_COST, abstain_penalty=0.0)
    decision = decide_adaptive(request(empirical(0.0), policy=policy))
    assert decision.chosen_action is AdaptiveAction.ABSTAIN


def test_boundary_value_correct_zero_with_positive_wrong_penalty() -> None:
    policy = replace(ZERO_COST, value_correct=0.0, penalty_wrong=1.0)
    decision = decide_adaptive(request(empirical(0.4), policy=policy))
    assert decision.chosen_action is AdaptiveAction.ABSTAIN


def test_boundary_certain_challenge_priors() -> None:
    decision = decide_adaptive(
        request(empirical(0.5), options=(option(p_pass=1.0, p_fail=1.0),))
    )
    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    outcome = challenge.detail["outcome_probabilities"]
    assert outcome["pass"] == pytest.approx(0.5)
    assert outcome["fail"] == pytest.approx(0.5)
    assert outcome["inconclusive_or_unavailable"] == pytest.approx(0.0)


def test_inconclusive_posterior_falls_back_to_accept_rate_when_denominator_zero() -> None:
    # q_pass = q_fail = 1 makes the inconclusive branch impossible; this test
    # exercises the guard by checking the derived posterior directly through a
    # zero-probability branch.
    decision = decide_adaptive(
        request(empirical(0.5), options=(option(p_pass=1.0, p_fail=1.0),))
    )
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.detail["posterior_correct"][
        "inconclusive_or_unavailable"
    ] == pytest.approx(0.5)


def test_math_finite_decision_values() -> None:
    decision = decide_adaptive(request(empirical(0.4), options=(option(),)))
    for candidate in decision.candidates:
        assert math.isfinite(candidate.expected_utility)
        if candidate.net_gain_over_best_now is not None:
            assert math.isfinite(candidate.net_gain_over_best_now)


# ---------------------------------------------------------------------------
# JSON-safe metadata freezing
# ---------------------------------------------------------------------------


def test_nested_metadata_is_recursively_immutable() -> None:
    candidate = AdaptiveCandidate(
        action=AdaptiveAction.ACCEPT,
        expected_utility=0.0,
        feasible=True,
        detail={"nested": {"values": [1, {"flag": True}]}},
    )
    nested = candidate.detail["nested"]
    assert isinstance(nested, Mapping)
    assert isinstance(nested["values"], tuple)
    with pytest.raises(TypeError):
        nested["new"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        nested["values"][1]["flag"] = False  # type: ignore[index]

    decision = decide_adaptive(request(empirical(0.4), options=(option(),)))
    assert isinstance(decision.provenance["degraded_reasons"], tuple)
    with pytest.raises(TypeError):
        decision.provenance["accept_rate"]["rate_type"] = "changed"  # type: ignore[index]
    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    with pytest.raises(TypeError):
        challenge.detail["outcome_probabilities"]["pass"] = 0.0  # type: ignore[index]


def test_metadata_accepts_json_safe_nested_values() -> None:
    candidate = AdaptiveCandidate(
        action=AdaptiveAction.ACCEPT,
        expected_utility=0.0,
        feasible=True,
        detail={"values": [None, True, 1, 2.5, "x", {"nested": (3,)}]},
    )
    values = candidate.detail["values"]
    assert isinstance(values, tuple)
    assert values[0] is None
    assert values[1] is True
    assert values[2] == 1
    assert values[3] == 2.5
    assert values[4] == "x"
    assert values[5]["nested"] == (3,)


def test_metadata_rejects_unsupported_nested_values() -> None:
    class Custom:
        pass

    for bad in ({1, 2}, bytearray(b"x"), b"x", Custom(), complex(1, 2)):
        with pytest.raises(ValidationError):
            AdaptiveCandidate(
                action=AdaptiveAction.ACCEPT,
                expected_utility=0.0,
                feasible=True,
                detail={"nested": [bad]},
            )


def test_metadata_rejects_non_string_mapping_keys() -> None:
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=0.0,
            feasible=True,
            detail={1: "value"},
        )
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=0.0,
            feasible=True,
            detail={"nested": {1: "value"}},
        )
    with pytest.raises(ValidationError):
        make_decision(provenance={1: "value"})


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_metadata_rejects_non_finite_floats(bad: float) -> None:
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=0.0,
            feasible=True,
            detail={"nested": [bad]},
        )
    with pytest.raises(ValidationError):
        make_decision(provenance={"value": bad})


@pytest.mark.parametrize("bad", [True, "1", math.nan, math.inf, -math.inf])
def test_finite_rejects_bool_non_numeric_and_non_finite(bad: object) -> None:
    with pytest.raises(ValidationError):
        AdaptivePolicy(value_correct=bad)  # type: ignore[arg-type]


def test_oversized_integer_raises_validation_error_not_overflow() -> None:
    huge = 10**400
    with pytest.raises(ValidationError):
        AdaptivePolicy(value_correct=huge)
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=huge,
            feasible=True,
        )
    with pytest.raises(ValidationError):
        AdaptiveCandidate(
            action=AdaptiveAction.ACCEPT,
            expected_utility=0.0,
            feasible=True,
            detail={"huge": huge},
        )


def test_existing_valid_decision_is_unchanged() -> None:
    decision = decide_adaptive(request(empirical(0.4), options=(option(),)))

    assert decision.chosen_action is AdaptiveAction.CHALLENGE
    assert decision.terminal_reason is AdaptiveTerminalReason.CHALLENGE_POSITIVE_VOI
    assert decision.challenger == "math_benchmark"
    assert decision.challenger_version == "1"

    challenge = next(c for c in decision.candidates if c.action is AdaptiveAction.CHALLENGE)
    assert challenge.expected_utility == pytest.approx(0.286)
    assert challenge.net_gain_over_best_now == pytest.approx(0.336)
    assert decision.provenance["accept_rate"]["sample_size"] == 50

    payload = to_jsonable(decision)
    assert payload["chosen_action"] == "challenge"
    assert payload["challenger"] == "math_benchmark"
