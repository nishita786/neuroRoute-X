"""Unit tests for pure utility and feasibility math."""

from __future__ import annotations

import math

import pytest

from neuroroute.domain.scoring import (
    abstain_utility,
    expected_utility,
    feasibility_violations,
    is_feasible,
)
from neuroroute.errors import ValidationError


def test_expected_utility_matches_formula() -> None:
    utility = expected_utility(
        success_rate=0.8,
        value_correct=1.0,
        penalty_wrong=3.0,
        cost_usd=0.001,
        latency_ms=500,
        lambda_usd=100.0,
        lambda_ms=0.0001,
    )
    # 0.8*1 - 0.2*3 - 100*0.001 - 0.0001*500
    assert utility == pytest.approx(0.05)


def test_expected_utility_extremes() -> None:
    common = dict(
        value_correct=1.0,
        penalty_wrong=3.0,
        cost_usd=0.0,
        latency_ms=0,
        lambda_usd=0.0,
        lambda_ms=0.0,
    )
    assert expected_utility(success_rate=1.0, **common) == pytest.approx(1.0)
    assert expected_utility(success_rate=0.0, **common) == pytest.approx(-3.0)


def test_abstain_utility_is_non_positive() -> None:
    assert abstain_utility(penalty=0.05) == pytest.approx(-0.05)
    assert abstain_utility(penalty=0.0) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"success_rate": 1.1},
        {"success_rate": -0.01},
        {"success_rate": math.nan},
        {"value_correct": -1.0},
        {"penalty_wrong": -1.0},
        {"cost_usd": -0.001},
        {"latency_ms": -1},
        {"lambda_usd": -1.0},
        {"lambda_ms": -1.0},
        {"value_correct": 0.0, "penalty_wrong": 0.0},
    ],
)
def test_expected_utility_rejects_invalid_inputs(kwargs: dict[str, float]) -> None:
    base = dict(
        success_rate=0.5,
        value_correct=1.0,
        penalty_wrong=3.0,
        cost_usd=0.0,
        latency_ms=0,
        lambda_usd=0.0,
        lambda_ms=0.0,
    )
    base.update(kwargs)
    with pytest.raises(ValidationError):
        expected_utility(**base)


def test_feasibility_allows_exact_budget() -> None:
    assert (
        feasibility_violations(cost_usd=0.5, latency_ms=1000, remaining_usd=0.5, remaining_ms=1000)
        == ()
    )
    assert is_feasible(cost_usd=0.5, latency_ms=1000, remaining_usd=0.5, remaining_ms=1000)


def test_feasibility_reports_each_dimension() -> None:
    assert feasibility_violations(
        cost_usd=0.5000001, latency_ms=1, remaining_usd=0.5, remaining_ms=1000
    ) == ("usd",)
    assert feasibility_violations(
        cost_usd=0.0, latency_ms=1001, remaining_usd=1.0, remaining_ms=1000
    ) == ("ms",)
    assert feasibility_violations(
        cost_usd=2.0, latency_ms=2000, remaining_usd=1.0, remaining_ms=1000
    ) == ("usd", "ms")
    assert not is_feasible(cost_usd=2.0, latency_ms=2000, remaining_usd=1.0, remaining_ms=1000)


def test_feasibility_rejects_negative_values() -> None:
    with pytest.raises(ValidationError):
        feasibility_violations(cost_usd=-1.0, latency_ms=0, remaining_usd=1.0, remaining_ms=1)
    with pytest.raises(ValidationError):
        feasibility_violations(cost_usd=0.0, latency_ms=0, remaining_usd=-1.0, remaining_ms=1)
