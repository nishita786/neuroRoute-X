"""Unit tests for the JSON projection used by the episode log."""

from __future__ import annotations

import json

import pytest

from neuroroute.domain.enums import (
    Action,
    CalibrationStatus,
    DecisionReason,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import (
    Budget,
    CandidateEvaluation,
    Decision,
    Episode,
    RequestContext,
)
from neuroroute.domain.serialization import dumps, to_jsonable
from neuroroute.errors import ValidationError


def test_episode_serializes_with_schema_version() -> None:
    request = RequestContext(
        query="What is 17 * 23?",
        task_type=TaskType.MATH,
        budget=Budget(max_usd=0.01, max_ms=2_000),
    )
    payload = json.loads(dumps(Episode(episode_id="ep-1", request=request)))
    assert payload["schema_version"] == "1.0"
    assert payload["request"]["task_type"] == "math"
    assert payload["request"]["budget"] == {"max_usd": 0.01, "max_ms": 2000}


def test_decision_serializes_rate_provenance() -> None:
    candidate = CandidateEvaluation(
        action=Action.ACCEPT,
        success_rate=0.8,
        rate_type=ScoreType.EMPIRICAL_GROUP_RATE,
        calibration_status=CalibrationStatus.NONE,
        estimated_cost_usd=0.0,
        estimated_latency_ms=0,
        expected_utility=0.2,
        feasible=True,
        sample_size=40,
    )
    decision = Decision(
        chosen_action=Action.ACCEPT,
        candidates=(candidate,),
        reason=DecisionReason.ACCEPT_NO_INTERVENTION_NEEDED,
    )
    payload = json.loads(dumps(decision))
    assert payload["candidates"][0]["rate_type"] == "empirical_group_rate"
    assert payload["candidates"][0]["calibration_status"] == "none"
    assert payload["candidates"][0]["sample_size"] == 40
    assert payload["propensity"] == 1.0


def test_json_is_canonical() -> None:
    assert dumps({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'


def test_unknown_values_fail_loudly() -> None:
    with pytest.raises(ValidationError):
        to_jsonable(object())


def test_non_finite_numbers_are_rejected() -> None:
    with pytest.raises(ValueError):
        dumps(float("inf"))
