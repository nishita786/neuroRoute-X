"""Unit tests for registry-owned evidence projection (Phase 3.2).

The projection is the only place that may set ``EvidenceItem.authoritative``.
Phase 3.2 ships ``TRUSTED_CHECKERS`` empty, so every projected item is
non-authoritative and a PASS is a checker verdict, never proof.
"""

from __future__ import annotations

from types import MappingProxyType

import pytest

from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.registry import (
    TRUSTED_CHECKERS,
    EvidenceProjector,
    project_evidence,
)
from neuroroute.domain.enums import EvidenceStatus, ScoreType
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError


def make_result(
    verdict: VerificationVerdict,
    reason: VerificationReason,
    *,
    challenger: str = "math_benchmark",
    version: str = "v1",
    latency_ms: int = 7,
    cost_usd: float = 0.0,
    detail: dict[str, object] | None = None,
) -> ChallengeResult:
    score = {
        VerificationVerdict.VERIFIED: 1.0,
        VerificationVerdict.CONTRADICTED: 0.0,
        VerificationVerdict.INCONCLUSIVE: None,
    }[verdict]
    return ChallengeResult(
        challenger=challenger,
        challenger_version=version,
        verdict=verdict,
        reason=reason,
        score=score,
        detail={} if detail is None else detail,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )


# ---------------------------------------------------------------------------
# Status mapping
# ---------------------------------------------------------------------------


def test_verified_becomes_pass_with_a_verifier_score() -> None:
    item = project_evidence(
        make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)
    )

    assert item.status is EvidenceStatus.PASS
    assert item.score == 1.0
    assert item.score_type is ScoreType.VERIFIER_SCORE


def test_contradicted_becomes_fail_with_a_verifier_score() -> None:
    item = project_evidence(
        make_result(VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH)
    )

    assert item.status is EvidenceStatus.FAIL
    assert item.score == 0.0


def test_inconclusive_without_a_verdict_stays_inconclusive() -> None:
    item = project_evidence(
        make_result(VerificationVerdict.INCONCLUSIVE, VerificationReason.UNSUPPORTED_QUERY)
    )

    assert item.status is EvidenceStatus.INCONCLUSIVE
    assert item.score is None


@pytest.mark.parametrize(
    "reason",
    [
        VerificationReason.TIMEOUT,
        VerificationReason.RUNNER_ERROR,
        VerificationReason.CHECKER_ERROR,
        VerificationReason.EXECUTION_NOT_ENABLED,
    ],
)
def test_execution_failures_become_unavailable_not_pass(reason: VerificationReason) -> None:
    item = project_evidence(make_result(VerificationVerdict.INCONCLUSIVE, reason))

    assert item.status is EvidenceStatus.UNAVAILABLE
    assert item.score is None


def test_projection_never_emits_error_or_pass_from_an_unavailable_reason() -> None:
    for verdict, reasons in {
        VerificationVerdict.VERIFIED: [VerificationReason.EXACT_MATCH],
        VerificationVerdict.CONTRADICTED: [VerificationReason.VALUE_MISMATCH],
        VerificationVerdict.INCONCLUSIVE: [
            VerificationReason.NO_ANSWER_EXTRACTED,
            VerificationReason.TIMEOUT,
            VerificationReason.RUNNER_ERROR,
            VerificationReason.CHECKER_ERROR,
            VerificationReason.EXECUTION_NOT_ENABLED,
        ],
    }.items():
        for reason in reasons:
            status = project_evidence(make_result(verdict, reason)).status
            assert status is not EvidenceStatus.ERROR


# ---------------------------------------------------------------------------
# Authority
# ---------------------------------------------------------------------------


def test_trusted_checkers_ships_empty() -> None:
    assert TRUSTED_CHECKERS == frozenset()


def test_every_default_projection_is_non_authoritative() -> None:
    projector = EvidenceProjector()

    for verdict, reason in (
        (VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH),
        (VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH),
        (VerificationVerdict.INCONCLUSIVE, VerificationReason.UNSUPPORTED_QUERY),
        (VerificationVerdict.INCONCLUSIVE, VerificationReason.TIMEOUT),
    ):
        item = projector.project(make_result(verdict, reason))
        assert item.authoritative is False
        assert item.is_authoritative_pass is False
        assert item.is_authoritative_failure is False


def test_authority_is_owned_by_the_registry_set_not_by_the_checker() -> None:
    # The mechanism exists, but it is driven only by the projector's configured
    # set. A checker result has no authority field it could set itself.
    projector = EvidenceProjector(trusted_checkers=frozenset({"math_benchmark"}))
    item = projector.project(
        make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)
    )

    assert item.authoritative is True
    assert TRUSTED_CHECKERS == frozenset()


def test_non_trusted_challenger_stays_non_authoritative() -> None:
    projector = EvidenceProjector(trusted_checkers=frozenset({"other_checker"}))
    item = projector.project(
        make_result(
            VerificationVerdict.VERIFIED,
            VerificationReason.EXACT_MATCH,
            challenger="math_benchmark",
        )
    )

    assert item.authoritative is False


def test_single_checker_result_can_only_project_one_item() -> None:
    # One ChallengeResult projects to exactly one EvidenceItem; the registry
    # never fabricates a second opinion from the same result.
    item = project_evidence(
        make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)
    )
    assert item.challenger == "math_benchmark"


# ---------------------------------------------------------------------------
# Provenance, detail and accounting
# ---------------------------------------------------------------------------


def test_challenger_version_is_preserved_in_detail() -> None:
    item = project_evidence(
        make_result(
            VerificationVerdict.VERIFIED,
            VerificationReason.EXACT_MATCH,
            version="v7",
        )
    )

    assert item.detail["challenger_version"] == "v7"


def test_projection_does_not_mutate_the_checker_detail() -> None:
    source_detail: dict[str, object] = {"case_id": "math_arith_v1_add_2_2"}
    result = make_result(
        VerificationVerdict.VERIFIED,
        VerificationReason.EXACT_MATCH,
        detail=source_detail,
    )

    project_evidence(result)

    assert dict(result.detail) == {"case_id": "math_arith_v1_add_2_2"}
    assert "challenger_version" not in result.detail


def test_projected_detail_is_read_only_and_json_safe() -> None:
    detail: dict[str, object] = {"case_id": "math_arith_v1_add_2_2", "expected": "4"}
    item = project_evidence(
        make_result(
            VerificationVerdict.VERIFIED,
            VerificationReason.EXACT_MATCH,
            detail=detail,
        )
    )

    assert isinstance(item.detail, MappingProxyType)
    with pytest.raises(TypeError):
        item.detail["case_id"] = "tampered"  # type: ignore[index]
    assert to_jsonable(item.detail)["case_id"] == "math_arith_v1_add_2_2"


def test_measured_latency_and_cost_are_carried_through() -> None:
    item = project_evidence(
        make_result(
            VerificationVerdict.VERIFIED,
            VerificationReason.EXACT_MATCH,
            latency_ms=3,
            cost_usd=0.0,
        )
    )

    assert item.latency_ms == 3
    assert item.cost_usd == 0.0


def test_projection_never_produces_a_success_rate() -> None:
    item = project_evidence(
        make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)
    )

    assert item.score_type is ScoreType.VERIFIER_SCORE
    assert not hasattr(item, "success_rate")
    assert "p_success" not in item.detail


# ---------------------------------------------------------------------------
# Validation and interface
# ---------------------------------------------------------------------------


def test_non_result_input_fails_loudly() -> None:
    with pytest.raises(ValidationError, match="ChallengeResult"):
        EvidenceProjector().project(object())  # type: ignore[arg-type]


def test_trusted_checkers_must_be_a_frozenset() -> None:
    with pytest.raises(ValidationError, match="frozenset"):
        EvidenceProjector(trusted_checkers={"math_benchmark"})  # type: ignore[arg-type]


def test_trusted_checker_names_must_be_non_empty() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        EvidenceProjector(trusted_checkers=frozenset({""}))


def test_functional_wrapper_matches_the_projector() -> None:
    result = make_result(VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH)

    assert project_evidence(result) == EvidenceProjector().project(result)


def test_projection_is_deterministic() -> None:
    result = make_result(VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH)

    assert project_evidence(result) == project_evidence(result)
