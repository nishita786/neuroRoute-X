"""Unit tests for domain invariants, especially rate provenance."""

from __future__ import annotations

import pytest

from neuroroute.domain.enums import (
    Action,
    AnswerStage,
    CalibrationStatus,
    DecisionReason,
    EvidenceStatus,
    LabelSource,
    LabelStrength,
    ModelTier,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import (
    SCHEMA_VERSION,
    Answer,
    Budget,
    CandidateEvaluation,
    CostRecord,
    Decision,
    Episode,
    EvidenceItem,
    ModelRef,
    Outcome,
    RateEstimate,
    RequestContext,
)
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError


def empirical_rate(value: float = 0.8, *, n: int | None = 50) -> RateEstimate:
    return RateEstimate(
        success_rate=value,
        rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
        calibration_status=CalibrationStatus.NONE,
        sample_size=n,
    )


def candidate(
    action: Action = Action.ACCEPT,
    *,
    feasible: bool = True,
    utility: float = 0.0,
    reason: str | None = None,
) -> CandidateEvaluation:
    if action is Action.ABSTAIN:
        return CandidateEvaluation(
            action=action,
            success_rate=None,
            rate_type=None,
            calibration_status=CalibrationStatus.NONE,
            estimated_cost_usd=0.0,
            estimated_latency_ms=0,
            expected_utility=utility,
            feasible=feasible,
            infeasible_reason=reason,
        )
    return CandidateEvaluation(
        action=action,
        success_rate=0.8,
        rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
        calibration_status=CalibrationStatus.NONE,
        estimated_cost_usd=0.0,
        estimated_latency_ms=0,
        expected_utility=utility,
        feasible=feasible,
        infeasible_reason=reason,
        sample_size=50,
    )


# ---------------------------------------------------------------------------
# Rate provenance
# ---------------------------------------------------------------------------


def test_empirical_rate_requires_support() -> None:
    with pytest.raises(ValidationError):
        empirical_rate(n=None)


def test_empirical_rate_rejects_zero_support() -> None:
    with pytest.raises(ValidationError):
        empirical_rate(n=0)


def test_empirical_rate_cannot_claim_calibration() -> None:
    with pytest.raises(ValidationError):
        RateEstimate(
            success_rate=0.8,
            rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
            calibration_status=CalibrationStatus.CALIBRATED,
            sample_size=10,
        )


def test_calibrated_probability_requires_calibrated_status() -> None:
    with pytest.raises(ValidationError):
        RateEstimate(
            success_rate=0.8,
            rate_type=ScoreType.CALIBRATED_PROBABILITY,
            calibration_status=CalibrationStatus.NONE,
        )


def test_calibrated_probability_is_allowed_with_status() -> None:
    rate = RateEstimate(
        success_rate=0.8,
        rate_type=ScoreType.CALIBRATED_PROBABILITY,
        calibration_status=CalibrationStatus.CALIBRATED,
    )
    assert rate.is_calibrated


def test_uncalibrated_heuristic_is_not_calibrated() -> None:
    rate = RateEstimate(
        success_rate=0.7,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
    )
    assert not rate.is_calibrated


@pytest.mark.parametrize("bad_type", [ScoreType.VERIFIER_SCORE, ScoreType.BANDIT_STATISTIC])
def test_non_rate_score_types_are_rejected(bad_type: ScoreType) -> None:
    with pytest.raises(ValidationError):
        RateEstimate(
            success_rate=0.5,
            rate_type=bad_type,
            calibration_status=CalibrationStatus.NONE,
        )


def test_success_rate_must_be_in_unit_interval() -> None:
    with pytest.raises(ValidationError):
        empirical_rate(1.2)


@pytest.mark.parametrize("value", [True, False, 1.5, 2.0, "3", 0, -1])
def test_empirical_sample_size_must_be_a_positive_int(value: object) -> None:
    """Booleans and fractional counts are not sample sizes."""

    with pytest.raises(ValidationError):
        RateEstimate(
            success_rate=0.8,
            rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
            calibration_status=CalibrationStatus.NONE,
            sample_size=value,  # type: ignore[arg-type]
        )


def test_empirical_sample_size_one_is_accepted() -> None:
    rate = empirical_rate(n=1)
    assert rate.sample_size == 1


def test_candidate_empirical_sample_size_must_be_a_positive_int() -> None:
    """The same contract holds wherever an empirical rate is evaluated."""

    with pytest.raises(ValidationError):
        CandidateEvaluation(
            action=Action.ACCEPT,
            success_rate=0.8,
            rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
            calibration_status=CalibrationStatus.NONE,
            estimated_cost_usd=0.0,
            estimated_latency_ms=0,
            expected_utility=0.0,
            feasible=True,
            sample_size=True,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


def test_evidence_score_is_bounded() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(challenger="math_symbolic", status=EvidenceStatus.PASS, score=1.5)


def test_evidence_cannot_carry_a_probability_type() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(
            challenger="math_symbolic",
            status=EvidenceStatus.PASS,
            score=0.9,
            score_type=ScoreType.CALIBRATED_PROBABILITY,
        )


def test_authoritative_evidence_flags() -> None:
    passed = EvidenceItem(
        challenger="math_symbolic",
        status=EvidenceStatus.PASS,
        score=0.99,
        authoritative=True,
    )
    failed = EvidenceItem(
        challenger="math_symbolic",
        status=EvidenceStatus.FAIL,
        score=0.1,
        authoritative=True,
    )
    errored = EvidenceItem(
        challenger="math_symbolic",
        status=EvidenceStatus.ERROR,
        authoritative=True,
    )
    assert passed.is_authoritative_pass
    assert failed.is_authoritative_failure
    assert errored.is_authoritative_failure


def test_evidence_detail_is_read_only() -> None:
    item = EvidenceItem(
        challenger="math_symbolic",
        status=EvidenceStatus.FAIL,
        detail={"counterexample": "3 != 4"},
    )
    assert item.detail["counterexample"] == "3 != 4"
    with pytest.raises(TypeError):
        item.detail["new"] = "value"  # type: ignore[index]


@pytest.mark.parametrize("value", [1, 0, "true", "false", None])
def test_authoritative_must_be_a_strict_bool(value: object) -> None:
    """Trust must not be expressible with a truthy string or integer."""

    with pytest.raises(ValidationError):
        EvidenceItem(
            challenger="math_symbolic",
            status=EvidenceStatus.PASS,
            authoritative=value,  # type: ignore[arg-type]
        )


def test_authoritative_pass_may_omit_its_score() -> None:
    """A trusted PASS without a numeric score is still a checker verdict."""

    item = EvidenceItem(
        challenger="math_symbolic",
        status=EvidenceStatus.PASS,
        score=None,
        authoritative=True,
    )
    assert item.is_authoritative_pass
    assert item.score is None


def test_evidence_detail_is_only_shallowly_immutable() -> None:
    """The top level is frozen; nested containers are documented as mutable."""

    nested = {"counterexample": {"left": 3, "right": 4}}
    item = EvidenceItem(
        challenger="math_symbolic",
        status=EvidenceStatus.FAIL,
        detail=nested,
    )

    with pytest.raises(TypeError):
        item.detail["new"] = "value"  # type: ignore[index]

    # Phase 1 limitation: ``detail`` is not deep-frozen, so a caller that still
    # holds the nested object can mutate what the evidence item exposes.
    nested["counterexample"]["left"] = 999
    assert item.detail["counterexample"]["left"] == 999


@pytest.mark.parametrize("value", [True, False])
def test_evidence_latency_must_not_be_boolean(value: bool) -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(
            challenger="math_symbolic",
            status=EvidenceStatus.PASS,
            latency_ms=value,  # type: ignore[arg-type]
        )


def test_evidence_latency_zero_is_accepted() -> None:
    item = EvidenceItem(
        challenger="math_symbolic",
        status=EvidenceStatus.PASS,
        latency_ms=0,
    )
    assert item.latency_ms == 0


# ---------------------------------------------------------------------------
# Basic value objects
# ---------------------------------------------------------------------------


def test_budget_rejects_negative_values() -> None:
    with pytest.raises(ValidationError):
        Budget(max_usd=-0.01, max_ms=100)
    with pytest.raises(ValidationError):
        Budget(max_usd=0.0, max_ms=-1)


def test_budget_rejects_boolean_latency() -> None:
    with pytest.raises(ValidationError):
        Budget(max_usd=1.0, max_ms=True)  # type: ignore[arg-type]


def test_model_ref_requires_name() -> None:
    with pytest.raises(ValidationError):
        ModelRef(name="  ", tier=ModelTier.BASE)


def test_answer_rejects_negative_usage() -> None:
    model = ModelRef(name="fake-small", tier=ModelTier.BASE)
    with pytest.raises(ValidationError):
        Answer(text="x", model=model, stage=AnswerStage.INITIAL, tokens_in=-1)
    with pytest.raises(ValidationError):
        Answer(text="x", model=model, stage=AnswerStage.INITIAL, cost_usd=-0.01)


# ---------------------------------------------------------------------------
# Outcome semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("initial", "final", "rescued", "damaged", "unchanged"),
    [
        (False, True, True, False, False),
        (True, False, False, True, False),
        (True, True, False, False, True),
        (False, False, False, False, True),
    ],
)
def test_outcome_transitions(
    initial: bool, final: bool, rescued: bool, damaged: bool, unchanged: bool
) -> None:
    outcome = Outcome(
        initial_correct=initial,
        final_correct=final,
        label_source=LabelSource.GOLD_ANSWER,
        label_strength=LabelStrength.GOLD,
    )
    assert outcome.rescued is rescued
    assert outcome.damaged is damaged
    assert outcome.unchanged is unchanged


def test_unverified_outcome_cannot_guess() -> None:
    with pytest.raises(ValidationError):
        Outcome(
            initial_correct=True,
            final_correct=True,
            label_source=LabelSource.NONE,
            label_strength=LabelStrength.UNVERIFIED,
        )


def test_verified_outcome_requires_values() -> None:
    with pytest.raises(ValidationError):
        Outcome(
            initial_correct=None,
            final_correct=None,
            label_source=LabelSource.GOLD_ANSWER,
            label_strength=LabelStrength.GOLD,
        )


def test_verified_outcome_requires_real_source() -> None:
    with pytest.raises(ValidationError):
        Outcome(
            initial_correct=True,
            final_correct=True,
            label_source=LabelSource.NONE,
            label_strength=LabelStrength.GOLD,
        )


def test_unverified_outcome_requires_none_source() -> None:
    with pytest.raises(ValidationError):
        Outcome(
            initial_correct=None,
            final_correct=None,
            label_source=LabelSource.GOLD_ANSWER,
            label_strength=LabelStrength.UNVERIFIED,
        )


# ---------------------------------------------------------------------------
# Decision and episode
# ---------------------------------------------------------------------------


def test_decision_requires_chosen_candidate() -> None:
    with pytest.raises(ValidationError):
        Decision(
            chosen_action=Action.ESCALATE,
            candidates=(candidate(Action.ACCEPT),),
            reason=DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED,
        )


def test_decision_rejects_infeasible_choice() -> None:
    with pytest.raises(ValidationError):
        Decision(
            chosen_action=Action.ESCALATE,
            candidates=(
                candidate(Action.ACCEPT),
                candidate(Action.ESCALATE, feasible=False, reason="usd"),
            ),
            reason=DecisionReason.ESCALATE_EXPECTED_GAIN,
        )


def test_verified_reason_requires_guard_name() -> None:
    with pytest.raises(ValidationError):
        Decision(
            chosen_action=Action.ACCEPT,
            candidates=(candidate(Action.ACCEPT),),
            reason=DecisionReason.ACCEPT_VERIFIED_CORRECT,
        )


def test_decision_candidates_must_be_a_tuple() -> None:
    with pytest.raises(ValidationError):
        Decision(
            chosen_action=Action.ACCEPT,
            candidates=[candidate(Action.ACCEPT)],  # type: ignore[arg-type]
            reason=DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED,
        )


def test_decision_candidates_must_contain_candidate_evaluations() -> None:
    with pytest.raises(ValidationError):
        Decision(
            chosen_action=Action.ACCEPT,
            candidates=(object(),),  # type: ignore[arg-type]
            reason=DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED,
        )


def test_decision_rejects_duplicate_actions() -> None:
    with pytest.raises(ValidationError):
        Decision(
            chosen_action=Action.ACCEPT,
            candidates=(candidate(Action.ACCEPT), candidate(Action.ACCEPT)),
            reason=DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED,
        )


def test_decision_accepts_distinct_actions() -> None:
    decision = Decision(
        chosen_action=Action.ACCEPT,
        candidates=(candidate(Action.ACCEPT), candidate(Action.ABSTAIN, utility=-0.05)),
        reason=DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED,
    )
    assert [c.action for c in decision.candidates] == [Action.ACCEPT, Action.ABSTAIN]


def test_candidate_rejects_abstain_with_rate() -> None:
    with pytest.raises(ValidationError):
        CandidateEvaluation(
            action=Action.ABSTAIN,
            success_rate=0.5,
            rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
            calibration_status=CalibrationStatus.NONE,
            estimated_cost_usd=0.0,
            estimated_latency_ms=0,
            expected_utility=0.0,
            feasible=True,
        )


def test_cost_record_separates_estimate_and_actual() -> None:
    record = CostRecord(stage="escalate", estimated_usd=0.01, actual_usd=0.008)
    assert record.estimated_usd == pytest.approx(0.01)
    assert record.actual_usd == pytest.approx(0.008)
    with pytest.raises(ValidationError):
        CostRecord(stage="escalate", estimated_usd=0.01, actual_usd=-0.001)


def test_episode_schema_version_is_pinned() -> None:
    request = RequestContext(
        query="2+2?",
        task_type=TaskType.MATH,
        budget=Budget(max_usd=0.01, max_ms=1000),
    )
    episode = Episode(episode_id="ep-1", request=request)
    assert episode.schema_version == SCHEMA_VERSION
    with pytest.raises(ValidationError):
        Episode(episode_id="ep-1", request=request, schema_version="0.9")
    with pytest.raises(ValidationError):
        Episode(episode_id="", request=request)


def test_serialization_projects_enums_and_nested_objects() -> None:
    request = RequestContext(
        query="2+2?",
        task_type=TaskType.MATH,
        budget=Budget(max_usd=0.0, max_ms=0),
    )
    payload = to_jsonable(Episode(episode_id="ep-1", request=request))
    assert payload["request"]["task_type"] == "math"
    assert payload["schema_version"] == "1.0"
    assert payload["request"]["budget"] == {"max_usd": 0.0, "max_ms": 0}
