"""Unit tests for the Phase 2.3 verification foundation.

These tests are deliberately offline: no provider, network, subprocess, or
model call is involved. They cover validation, immutability, evidence mapping,
and structural compatibility with the ``Challenger`` protocol.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import FrozenInstanceError
from inspect import iscoroutinefunction, signature
from pathlib import Path
from types import MappingProxyType

import pytest

import neuroroute.challengers.base as base_module
from neuroroute.challengers import (
    DETAIL_ALLOWLIST,
    ChallengeResult,
    Challenger,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.base import _MAX_DETAIL_DEPTH, _MAX_DETAIL_NODES
from neuroroute.domain.enums import EvidenceStatus, FinishReason, TaskType
from neuroroute.domain.models import Answer
from neuroroute.errors import ValidationError

# Independent expectation table, written out rather than derived from the
# implementation, so a drifted reason/verdict mapping fails these tests.
EXPECTED_REASON_VERDICT: dict[VerificationReason, VerificationVerdict] = {
    VerificationReason.EXACT_MATCH: VerificationVerdict.VERIFIED,
    VerificationReason.TESTS_PASSED: VerificationVerdict.VERIFIED,
    VerificationReason.VALUE_MISMATCH: VerificationVerdict.CONTRADICTED,
    VerificationReason.TESTS_FAILED: VerificationVerdict.CONTRADICTED,
    VerificationReason.CANDIDATE_INVALID: VerificationVerdict.CONTRADICTED,
    VerificationReason.NO_ANSWER_EXTRACTED: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.AMBIGUOUS_ANSWER: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNSUPPORTED_QUERY: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNSUPPORTED_ANSWER: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNDEFINED_EXPECTED: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.INVALID_EXPRESSION: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.TRUNCATED_ANSWER: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNKNOWN_CASE: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.EXECUTION_NOT_ENABLED: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.TIMEOUT: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.RUNNER_ERROR: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.CHECKER_ERROR: VerificationVerdict.INCONCLUSIVE,
}

UNAVAILABLE_REASONS = {
    VerificationReason.EXECUTION_NOT_ENABLED,
    VerificationReason.TIMEOUT,
    VerificationReason.RUNNER_ERROR,
    VerificationReason.CHECKER_ERROR,
}

INVALID_REASON_VERDICT_PAIRS = [
    (verdict, reason)
    for reason, expected in EXPECTED_REASON_VERDICT.items()
    for verdict in VerificationVerdict
    if verdict is not expected
]


def score_for(verdict: VerificationVerdict) -> float | None:
    return {
        VerificationVerdict.VERIFIED: 1.0,
        VerificationVerdict.CONTRADICTED: 0.0,
        VerificationVerdict.INCONCLUSIVE: None,
    }[verdict]


def make_result(**overrides: object) -> ChallengeResult:
    values: dict[str, object] = {
        "challenger": "math_arithmetic",
        "challenger_version": "v1",
        "verdict": VerificationVerdict.VERIFIED,
        "reason": VerificationReason.EXACT_MATCH,
        "score": 1.0,
        "detail": {},
        "latency_ms": 0,
        "cost_usd": 0.0,
    }
    values.update(overrides)
    return ChallengeResult(**values)  # type: ignore[arg-type]


def math_context(**overrides: object) -> VerificationContext:
    values: dict[str, object] = {"query": "2 + 2", "task_type": TaskType.MATH}
    values.update(overrides)
    return VerificationContext(**values)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Valid outcomes and evidence mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("reason", "verdict"), EXPECTED_REASON_VERDICT.items())
def test_every_approved_reason_is_valid_for_its_verdict(
    reason: VerificationReason, verdict: VerificationVerdict
) -> None:
    result = make_result(verdict=verdict, reason=reason, score=score_for(verdict))

    assert result.verdict is verdict
    assert result.reason is reason
    assert result.score == score_for(verdict)


@pytest.mark.parametrize(("reason", "verdict"), EXPECTED_REASON_VERDICT.items())
def test_evidence_status_mapping_follows_the_projection_table(
    reason: VerificationReason, verdict: VerificationVerdict
) -> None:
    result = make_result(verdict=verdict, reason=reason, score=score_for(verdict))

    if verdict is VerificationVerdict.VERIFIED:
        expected = EvidenceStatus.PASS
    elif verdict is VerificationVerdict.CONTRADICTED:
        expected = EvidenceStatus.FAIL
    elif reason in UNAVAILABLE_REASONS:
        expected = EvidenceStatus.UNAVAILABLE
    else:
        expected = EvidenceStatus.INCONCLUSIVE

    assert result.evidence_status is expected
    assert result.is_execution_unavailable is (expected is EvidenceStatus.UNAVAILABLE)


def test_inconclusive_is_not_a_failure_and_unavailable_is_not_a_pass() -> None:
    inconclusive = make_result(
        verdict=VerificationVerdict.INCONCLUSIVE,
        reason=VerificationReason.UNSUPPORTED_QUERY,
        score=None,
    )
    unavailable = make_result(
        verdict=VerificationVerdict.INCONCLUSIVE,
        reason=VerificationReason.EXECUTION_NOT_ENABLED,
        score=None,
    )

    assert inconclusive.evidence_status is EvidenceStatus.INCONCLUSIVE
    assert unavailable.evidence_status is EvidenceStatus.UNAVAILABLE
    assert unavailable.evidence_status is not EvidenceStatus.PASS
    assert unavailable.evidence_status is not EvidenceStatus.FAIL


def test_integer_score_one_is_accepted_and_normalised_to_float() -> None:
    result = make_result(score=1)

    assert result.score == 1.0
    assert isinstance(result.score, float)


# ---------------------------------------------------------------------------
# Invalid verdict/score combinations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "reason", "score"),
    [
        (VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH, None),
        (VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH, 0.0),
        (VerificationVerdict.VERIFIED, VerificationReason.EXACT_MATCH, 0.999),
        (VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH, None),
        (VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH, 1.0),
        (VerificationVerdict.CONTRADICTED, VerificationReason.VALUE_MISMATCH, 0.5),
        (VerificationVerdict.INCONCLUSIVE, VerificationReason.UNSUPPORTED_QUERY, 0.0),
        (VerificationVerdict.INCONCLUSIVE, VerificationReason.UNSUPPORTED_QUERY, 1.0),
    ],
)
def test_verdict_rejects_a_wrong_score(
    verdict: VerificationVerdict, reason: VerificationReason, score: object
) -> None:
    with pytest.raises(ValidationError, match="score"):
        make_result(verdict=verdict, reason=reason, score=score)


@pytest.mark.parametrize(
    "score",
    [True, False, "1.0", float("nan"), float("inf"), float("-inf")],
)
def test_verified_rejects_non_numeric_or_non_finite_scores(score: object) -> None:
    with pytest.raises(ValidationError, match="score"):
        make_result(score=score)


def test_verified_rejects_an_integer_score_too_large_for_float() -> None:
    with pytest.raises(ValidationError, match="score is too large"):
        make_result(score=10**400)


# ---------------------------------------------------------------------------
# Invalid reason/verdict combinations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("verdict", "reason"), INVALID_REASON_VERDICT_PAIRS)
def test_reason_must_belong_to_its_verdict(
    verdict: VerificationVerdict, reason: VerificationReason
) -> None:
    with pytest.raises(ValidationError, match="is not valid for verdict"):
        make_result(verdict=verdict, reason=reason, score=score_for(verdict))


def test_plain_string_is_not_accepted_as_a_reason() -> None:
    with pytest.raises(ValidationError, match="reason must be a VerificationReason"):
        make_result(reason="exact_match")


def test_plain_string_is_not_accepted_as_a_verdict() -> None:
    with pytest.raises(ValidationError, match="verdict must be a VerificationVerdict"):
        make_result(verdict="verified", reason=VerificationReason.EXACT_MATCH, score=1.0)


# ---------------------------------------------------------------------------
# Identity, latency and cost validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("challenger", ["", "   ", None, 3])
def test_challenger_name_must_be_a_non_empty_string(challenger: object) -> None:
    with pytest.raises(ValidationError, match="challenger must be"):
        make_result(challenger=challenger)


@pytest.mark.parametrize("version", ["", "  ", None, 3])
def test_challenger_version_must_be_a_non_empty_string(version: object) -> None:
    with pytest.raises(ValidationError, match="challenger_version must be"):
        make_result(challenger_version=version)


@pytest.mark.parametrize("latency", [-1, 1.0, True, "10", None])
def test_latency_must_be_a_non_negative_int(latency: object) -> None:
    with pytest.raises(ValidationError, match="latency_ms"):
        make_result(latency_ms=latency)


@pytest.mark.parametrize(
    "cost", [-0.1, float("nan"), float("inf"), float("-inf"), True, "0", None]
)
def test_cost_must_be_a_finite_non_negative_number(cost: object) -> None:
    with pytest.raises(ValidationError, match="cost_usd"):
        make_result(cost_usd=cost)


def test_cost_rejects_an_integer_too_large_for_float() -> None:
    with pytest.raises(ValidationError, match="cost_usd is too large"):
        make_result(cost_usd=10**400)


def test_zero_cost_is_stored_as_float_and_is_not_a_compute_claim() -> None:
    result = make_result(cost_usd=0)

    assert result.cost_usd == 0.0
    assert isinstance(result.cost_usd, float)


# ---------------------------------------------------------------------------
# Context validation
# ---------------------------------------------------------------------------


def test_math_context_without_case_id_is_valid() -> None:
    context = math_context(finish_reason=FinishReason.STOP)

    assert context.case_id is None
    assert context.finish_reason is FinishReason.STOP


def test_code_context_requires_a_case_id() -> None:
    with pytest.raises(ValidationError, match="CODE context requires"):
        VerificationContext(query="sum a list", task_type=TaskType.CODE)


@pytest.mark.parametrize("case_id", ["", "   ", 3])
def test_code_context_rejects_an_empty_or_non_string_case_id(case_id: object) -> None:
    with pytest.raises(ValidationError, match="CODE context requires"):
        VerificationContext(query="sum a list", task_type=TaskType.CODE, case_id=case_id)


def test_code_context_with_a_case_id_is_valid() -> None:
    context = VerificationContext(
        query="sum a list", task_type=TaskType.CODE, case_id="sum_int_list_v1"
    )

    assert context.case_id == "sum_int_list_v1"


def test_math_context_must_not_carry_a_case_id() -> None:
    with pytest.raises(ValidationError, match="MATH context must not"):
        math_context(case_id="sum_int_list_v1")


@pytest.mark.parametrize("query", ["", "   ", None, 3])
def test_query_must_be_a_non_empty_string(query: object) -> None:
    with pytest.raises(ValidationError, match="query must be"):
        math_context(query=query)


def test_task_type_must_be_a_task_type() -> None:
    with pytest.raises(ValidationError, match="task_type must be a TaskType"):
        math_context(task_type="math")


def test_finish_reason_must_be_a_finish_reason_or_none() -> None:
    with pytest.raises(ValidationError, match="finish_reason"):
        math_context(finish_reason="stop")


def test_context_is_frozen_and_slotted() -> None:
    context = math_context()

    with pytest.raises(FrozenInstanceError):
        context.query = "3 + 3"  # type: ignore[misc]
    assert not hasattr(context, "__dict__")


# ---------------------------------------------------------------------------
# Detail allowlist and JSON safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(DETAIL_ALLOWLIST))
def test_every_allowlisted_detail_key_is_accepted(key: str) -> None:
    result = make_result(detail={key: "value"})

    assert result.detail[key] == "value"


def test_unknown_detail_key_is_rejected() -> None:
    with pytest.raises(ValidationError, match="not allowlisted"):
        make_result(detail={"reasoning": "trust me"})


def test_authority_cannot_be_smuggled_through_detail() -> None:
    with pytest.raises(ValidationError, match="not allowlisted"):
        make_result(detail={"authoritative": True})


@pytest.mark.parametrize("key", [1, None, b"expected", (1, 2)])
def test_detail_keys_must_be_strings(key: object) -> None:
    with pytest.raises(ValidationError, match="detail keys must be strings"):
        make_result(detail={key: "value"})


def test_detail_must_be_a_mapping() -> None:
    with pytest.raises(ValidationError, match="detail must be a mapping"):
        make_result(detail=[("expected", 1)])


@pytest.mark.parametrize(
    "value",
    [set(), {"a": 1}, b"bytes", object(), complex(1, 2), frozenset({1})],
)
def test_detail_rejects_mutable_or_non_json_safe_values(value: object) -> None:
    with pytest.raises(ValidationError, match="unsupported value"):
        make_result(detail={"expected": value})


@pytest.mark.parametrize("value", [None, True, False, 0, -3, 1.5, "text", "", ()])
def test_detail_accepts_json_scalars_and_empty_containers(value: object) -> None:
    result = make_result(detail={"expected": value})

    assert result.detail["expected"] == value


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_rejected_at_any_depth(bad: float) -> None:
    nested = [
        {"expected": bad},
        {"observed": [bad]},
        {"candidates_considered": [1, [2, [bad]]]},
    ]

    for candidate in nested:
        with pytest.raises(ValidationError, match="non-finite float"):
            make_result(detail=candidate)


def test_detail_nesting_is_bounded() -> None:
    shallow: object = 1
    for _ in range(_MAX_DETAIL_DEPTH):
        shallow = [shallow]
    result = make_result(detail={"candidates_considered": shallow})
    assert isinstance(result.detail["candidates_considered"], tuple)

    deep: object = 1
    for _ in range(_MAX_DETAIL_DEPTH + 2):
        deep = [deep]
    with pytest.raises(ValidationError, match="nested too deeply"):
        make_result(detail={"candidates_considered": deep})


def test_detail_size_is_bounded() -> None:
    with pytest.raises(ValidationError, match="exceeds"):
        make_result(detail={"candidates_considered": [0] * _MAX_DETAIL_NODES})


# ---------------------------------------------------------------------------
# Immutability and defensive copying
# ---------------------------------------------------------------------------


def test_detail_is_deeply_copied_from_the_caller() -> None:
    payload: dict[str, object] = {
        "expected": "4",
        "candidates_considered": [[1, 2], [3]],
    }
    result = make_result(detail=payload)

    payload["expected"] = "changed"
    payload["candidates_considered"][0].append(99)  # type: ignore[union-attr]
    payload["observed"] = "added"

    assert result.detail["expected"] == "4"
    assert result.detail["candidates_considered"] == ((1, 2), (3,))
    assert "observed" not in result.detail


def test_detail_lists_become_tuples_and_nested_values_are_immutable() -> None:
    result = make_result(detail={"candidates_considered": [[1, 2], [3]]})

    values = result.detail["candidates_considered"]
    assert isinstance(values, tuple)
    assert all(isinstance(item, tuple) for item in values)
    with pytest.raises(TypeError):
        values[0] = (9,)  # type: ignore[index]
    with pytest.raises(TypeError):
        values[0][0] = 9  # type: ignore[index]


def test_detail_mapping_is_read_only() -> None:
    result = make_result(detail={"expected": "4"})

    assert isinstance(result.detail, MappingProxyType)
    with pytest.raises(TypeError):
        result.detail["expected"] = "5"  # type: ignore[index]


def test_default_detail_is_an_empty_read_only_mapping() -> None:
    result = make_result()

    assert result.detail == {}
    with pytest.raises(TypeError):
        result.detail["expected"] = "4"  # type: ignore[index]


def test_result_is_frozen_and_slotted() -> None:
    result = make_result()

    with pytest.raises(FrozenInstanceError):
        result.score = 0.0  # type: ignore[misc]
    assert not hasattr(result, "__dict__")


def test_result_has_no_authority_field_or_argument() -> None:
    result = make_result()

    assert not hasattr(result, "authoritative")
    assert "authoritative" not in signature(ChallengeResult).parameters


# ---------------------------------------------------------------------------
# Protocol compatibility
# ---------------------------------------------------------------------------


class FakeChallenger:
    name = "fake_math"
    version = "v1"

    def applies_to(self, task_type: TaskType) -> bool:
        return task_type is TaskType.MATH

    async def verify(self, answer: Answer, context: VerificationContext) -> ChallengeResult:
        return make_result()


class MissingVerify:
    name = "broken"
    version = "v1"

    def applies_to(self, task_type: TaskType) -> bool:
        return True


class MissingAppliesTo:
    name = "broken"
    version = "v1"

    async def verify(self, answer: Answer, context: VerificationContext) -> ChallengeResult:
        return make_result()


def test_challenger_protocol_is_runtime_checkable() -> None:
    assert getattr(Challenger, "_is_runtime_protocol", False) is True


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="isinstance() on data-member protocols needs Python 3.12; project supports 3.11",
)
def test_fake_challenger_satisfies_the_protocol() -> None:
    assert isinstance(FakeChallenger(), Challenger)


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="isinstance() on data-member protocols needs Python 3.12; project supports 3.11",
)
def test_protocol_rejects_objects_missing_required_members() -> None:
    assert not isinstance(MissingVerify(), Challenger)
    assert not isinstance(MissingAppliesTo(), Challenger)


def test_protocol_verify_is_async_and_returns_a_result() -> None:
    challenger = FakeChallenger()

    assert iscoroutinefunction(challenger.verify)
    result = asyncio.run(challenger.verify(object(), math_context()))  # type: ignore[arg-type]
    assert isinstance(result, ChallengeResult)
    assert challenger.applies_to(TaskType.MATH) is True
    assert challenger.applies_to(TaskType.CODE) is False


# ---------------------------------------------------------------------------
# Import-purity guard for this foundation module
# ---------------------------------------------------------------------------


def test_foundation_module_imports_no_controller_execution_or_provider_code() -> None:
    source = Path(base_module.__file__ or "").read_text(encoding="utf-8")

    for forbidden in (
        "neuroroute.controller",
        "neuroroute.execution",
        "neuroroute.providers",
        "subprocess",
        "google.genai",
        "httpx",
    ):
        assert forbidden not in source
