"""Unit tests for the static challenger registry (Phase 3.2).

All tests are offline. The registry is source-owned data: no discovery, no
network, no filesystem lookup, and no controller or provider coupling.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from neuroroute.challengers.code import CodeChallenger
from neuroroute.challengers.code_runner import UnavailableRunner
from neuroroute.challengers.math import MathChallenger
from neuroroute.challengers.registry import (
    COST_BASIS_LOCAL_NO_MARGINAL_API_COST,
    CODE_PLANNING_LATENCY_MS,
    LATENCY_BASIS_CONFIGURED_PROVISIONAL,
    MATH_PLANNING_LATENCY_MS,
    PLANNING_ESTIMATE_VERSION,
    ChallengeAvailability,
    ChallengeOffer,
    ChallengerRegistry,
    RegisteredChallenger,
    default_registry,
)
from neuroroute.domain.enums import CalibrationStatus, ScoreType, TaskType
from neuroroute.domain.models import CostEstimate
from neuroroute.errors import ValidationError

REGISTRY_SOURCE = (
    Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "challengers" / "registry.py"
)


def math_offer() -> ChallengeOffer:
    return default_registry().offers_for(TaskType.MATH)[0]


# ---------------------------------------------------------------------------
# Default registry contents
# ---------------------------------------------------------------------------


def test_default_registry_is_deterministic() -> None:
    first = default_registry()
    second = default_registry()
    assert [e.identity for e in first.entries] == [e.identity for e in second.entries]


def test_math_challenger_is_registered_and_available() -> None:
    registry = default_registry()
    entry = registry.resolve(MathChallenger.name, MathChallenger.version)

    assert isinstance(entry.challenger, MathChallenger)
    assert entry.offer.availability is ChallengeAvailability.AVAILABLE
    assert entry.offer.availability_reason is None
    assert entry.offer.task_type is TaskType.MATH


def test_code_challenger_is_registered_but_unavailable() -> None:
    registry = default_registry()
    entry = registry.resolve(CodeChallenger.name, CodeChallenger.version)

    assert isinstance(entry.challenger, CodeChallenger)
    assert isinstance(entry.challenger._runner, UnavailableRunner)
    assert entry.offer.availability is ChallengeAvailability.UNAVAILABLE
    assert entry.offer.availability_reason == "code_execution_not_enabled"


def test_code_cannot_be_selected_by_the_controller() -> None:
    registry = default_registry()

    assert registry.available_offers(TaskType.CODE) == ()
    assert len(registry.offers_for(TaskType.CODE)) == 1


def test_code_remains_visible_in_the_audit_status() -> None:
    registry = default_registry()
    statuses = registry.status_for(TaskType.CODE)

    assert len(statuses) == 1
    assert statuses[0].challenger == "code_benchmark"
    assert statuses[0].availability is ChallengeAvailability.UNAVAILABLE
    assert statuses[0].availability_reason == "code_execution_not_enabled"


def test_offers_are_scoped_to_one_task_type() -> None:
    registry = default_registry()

    math_identities = {offer.identity for offer in registry.offers_for(TaskType.MATH)}
    code_identities = {offer.identity for offer in registry.offers_for(TaskType.CODE)}

    assert math_identities.isdisjoint(code_identities)
    assert [offer.task_type for offer in registry.offers_for(TaskType.MATH)] == [TaskType.MATH]


def test_registry_entries_are_immutable_and_reused() -> None:
    registry = default_registry()
    first = registry.resolve(MathChallenger.name, MathChallenger.version)
    second = registry.resolve(MathChallenger.name, MathChallenger.version)

    assert first is second
    assert registry.entries == tuple(sorted(registry.entries, key=lambda e: e.identity))


# ---------------------------------------------------------------------------
# Planning estimates: configured, not measured
# ---------------------------------------------------------------------------


def test_math_planning_estimate_is_explicit_and_provisional() -> None:
    offer = math_offer()

    assert offer.planning_cost == CostEstimate(usd=0.0, latency_ms=MATH_PLANNING_LATENCY_MS)
    assert offer.planning_estimate_version == PLANNING_ESTIMATE_VERSION
    assert offer.cost_basis == COST_BASIS_LOCAL_NO_MARGINAL_API_COST
    assert offer.latency_basis == LATENCY_BASIS_CONFIGURED_PROVISIONAL


def test_code_planning_estimate_is_kept_for_audit() -> None:
    offer = default_registry().offers_for(TaskType.CODE)[0]

    assert offer.planning_cost == CostEstimate(usd=0.0, latency_ms=CODE_PLANNING_LATENCY_MS)
    assert offer.planning_estimate_version == PLANNING_ESTIMATE_VERSION
    assert offer.latency_basis == LATENCY_BASIS_CONFIGURED_PROVISIONAL


def test_planning_latency_is_not_zero_by_accident() -> None:
    assert MATH_PLANNING_LATENCY_MS > 0
    assert CODE_PLANNING_LATENCY_MS > 0


def test_priors_are_uncalibrated_heuristics() -> None:
    for offer in (
        default_registry().offers_for(TaskType.MATH)[0],
        default_registry().offers_for(TaskType.CODE)[0],
    ):
        for rate in (offer.p_pass_given_correct, offer.p_fail_given_wrong):
            assert rate.rate_type is ScoreType.UNCALIBRATED_HEURISTIC
            assert rate.calibration_status is CalibrationStatus.NONE
            assert rate.sample_size is None
            assert "not a measured" in rate.note


# ---------------------------------------------------------------------------
# Fail-loudly behaviour
# ---------------------------------------------------------------------------


def test_unknown_identity_fails_loudly() -> None:
    registry = default_registry()

    with pytest.raises(ValidationError, match="unknown challenger"):
        registry.resolve("no_such_challenger", "v1")
    with pytest.raises(ValidationError, match="unknown challenger"):
        registry.resolve(MathChallenger.name, "v999")


def test_duplicate_identity_is_rejected() -> None:
    entry = default_registry().resolve(MathChallenger.name, MathChallenger.version)

    with pytest.raises(ValidationError, match="duplicate"):
        ChallengerRegistry((entry, entry))


def test_empty_registry_is_rejected() -> None:
    with pytest.raises(ValidationError, match="at least one entry"):
        ChallengerRegistry(())


def test_registered_challenger_name_must_match_the_offer() -> None:
    entry = default_registry().resolve(MathChallenger.name, MathChallenger.version)
    other_offer = replace(entry.offer, challenger="something_else")

    with pytest.raises(ValidationError, match="name does not match"):
        RegisteredChallenger(offer=other_offer, challenger=entry.challenger)


def test_registered_challenger_version_must_match_the_offer() -> None:
    entry = default_registry().resolve(MathChallenger.name, MathChallenger.version)
    other_offer = replace(entry.offer, challenger_version="v2")

    with pytest.raises(ValidationError, match="version does not match"):
        RegisteredChallenger(offer=other_offer, challenger=entry.challenger)


def test_registered_challenger_must_apply_to_the_offer_task_type() -> None:
    entry = default_registry().resolve(MathChallenger.name, MathChallenger.version)
    code_offer = replace(entry.offer, task_type=TaskType.CODE)

    with pytest.raises(ValidationError, match="does not apply"):
        RegisteredChallenger(offer=code_offer, challenger=entry.challenger)


def test_unknown_cost_basis_is_rejected_before_execution() -> None:
    offer = math_offer()

    with pytest.raises(ValidationError, match="unknown-cost challengers are not admitted"):
        replace(offer, cost_basis="provider_pricing_table")


def test_unknown_latency_basis_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown latency basis"):
        replace(math_offer(), latency_basis="guessed_from_a_benchmark")


def test_available_offer_must_not_carry_a_reason() -> None:
    with pytest.raises(ValidationError, match="must not carry an availability_reason"):
        replace(math_offer(), availability_reason="because")


def test_unavailable_offer_requires_a_reason() -> None:
    with pytest.raises(ValidationError, match="availability_reason"):
        replace(
            math_offer(),
            availability=ChallengeAvailability.UNAVAILABLE,
            availability_reason=None,
        )


def test_heuristic_prior_must_not_carry_a_sample_size() -> None:
    offer = math_offer()

    with pytest.raises(ValidationError, match="sample_size"):
        replace(
            offer,
            p_pass_given_correct=replace(offer.p_pass_given_correct, sample_size=10),
        )


# ---------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------


def test_registry_has_no_controller_execution_or_provider_coupling() -> None:
    source = REGISTRY_SOURCE.read_text(encoding="utf-8")

    for forbidden in (
        "neuroroute.controller",
        "neuroroute.execution",
        "neuroroute.providers",
        "httpx",
        "openai",
        "anthropic",
        "subprocess",
        "importlib",
    ):
        assert forbidden not in source
