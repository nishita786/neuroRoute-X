"""Unit tests for the MathChallenger (Phase 2.3, Step 4).

All tests are offline. The challenger uses the static benchmark registry,
deterministic extraction, and exact arithmetic evaluation; it performs no I/O,
no model calls, and no code execution.
"""

from __future__ import annotations

import asyncio
from inspect import iscoroutinefunction

import pytest

import neuroroute.challengers.math as math_module
from neuroroute.challengers.base import (
    DETAIL_ALLOWLIST,
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.math import MathChallenger
from neuroroute.domain.enums import AnswerStage, EvidenceStatus, FinishReason, ModelTier, TaskType
from neuroroute.domain.models import Answer, ModelRef
from neuroroute.errors import ValidationError


def make_answer(text: str) -> Answer:
    return Answer(
        text=text,
        model=ModelRef(name="mock-base-1", tier=ModelTier.BASE),
        stage=AnswerStage.INITIAL,
    )


def math_context(query: str, finish_reason: FinishReason | None = None) -> VerificationContext:
    return VerificationContext(query=query, task_type=TaskType.MATH, finish_reason=finish_reason)


def code_context() -> VerificationContext:
    return VerificationContext(
        query="Write add(a, b)",
        task_type=TaskType.CODE,
        case_id="sum_int_list_v1",
    )


def run_verify(
    challenger: MathChallenger, answer: Answer, context: VerificationContext
) -> ChallengeResult:
    return asyncio.run(challenger.verify(answer, context))


# ---------------------------------------------------------------------------
# Protocol / contract
# ---------------------------------------------------------------------------


def test_math_challenger_applies_only_to_math() -> None:
    challenger = MathChallenger()

    assert challenger.applies_to(TaskType.MATH) is True
    assert challenger.applies_to(TaskType.CODE) is False


def test_math_challenger_verify_is_async_and_returns_challenge_result() -> None:
    challenger = MathChallenger()

    assert iscoroutinefunction(challenger.verify)
    result = run_verify(challenger, make_answer("Answer: 4"), math_context("What is 2 + 2?"))
    assert isinstance(result, ChallengeResult)


def test_verify_with_code_context_raises_validation_error() -> None:
    challenger = MathChallenger()

    with pytest.raises(ValidationError, match="MATH context"):
        run_verify(challenger, make_answer("def add(a,b): return a+b"), code_context())


# ---------------------------------------------------------------------------
# Correct / incorrect benchmark answers
# ---------------------------------------------------------------------------


def test_correct_benchmark_answer_is_verified() -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer("Answer: 4"), math_context("What is 2 + 2?"))

    assert result.verdict is VerificationVerdict.VERIFIED
    assert result.reason is VerificationReason.EXACT_MATCH
    assert result.score == 1.0
    assert result.evidence_status is EvidenceStatus.PASS
    assert result.detail["case_id"] == "math_arith_v1_add_2_2"
    assert result.detail["expected"] == "4"
    assert result.detail["observed"] == "4"
    assert result.detail["candidates_considered"] == 1


def test_incorrect_benchmark_answer_is_contradicted() -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer("Answer: 5"), math_context("What is 2 + 2?"))

    assert result.verdict is VerificationVerdict.CONTRADICTED
    assert result.reason is VerificationReason.VALUE_MISMATCH
    assert result.score == 0.0
    assert result.evidence_status is EvidenceStatus.FAIL
    assert result.detail["expected"] == "4"
    assert result.detail["observed"] == "5"


def test_exact_fraction_comparison_is_used() -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer("Answer: 1/3"), math_context("What is 1 / 3?"))

    assert result.verdict is VerificationVerdict.VERIFIED
    assert result.reason is VerificationReason.EXACT_MATCH
    assert result.detail["expected"] == "1/3"
    assert result.detail["observed"] == "1/3"


def test_equivalent_decimal_answer_matches_exact_expected_fraction() -> None:
    challenger = MathChallenger()

    result = run_verify(
        challenger,
        make_answer("Answer: 0.1 + 0.2"),
        math_context("What is 0.1 + 0.2?"),
    )

    assert result.verdict is VerificationVerdict.VERIFIED
    assert result.reason is VerificationReason.EXACT_MATCH
    assert result.detail["expected"] == "3/10"
    assert result.detail["observed"] == "3/10"


# ---------------------------------------------------------------------------
# Unknown query
# ---------------------------------------------------------------------------


def test_unknown_query_is_inconclusive_unsupported_query() -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer("Answer: 4"), math_context("What is 9 + 9?"))

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.UNSUPPORTED_QUERY
    assert result.score is None
    assert result.evidence_status is EvidenceStatus.INCONCLUSIVE
    assert "case_id" not in result.detail
    assert "expected" not in result.detail
    assert "observed" not in result.detail


def test_valid_arithmetic_with_unknown_query_must_never_become_verified() -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer("Answer: 18"), math_context("What is 9 + 9?"))

    assert result.verdict is not VerificationVerdict.VERIFIED
    assert result.verdict is not VerificationVerdict.CONTRADICTED
    assert result.reason is VerificationReason.UNSUPPORTED_QUERY


# ---------------------------------------------------------------------------
# Extraction mappings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I think it's four.",
        "",
        "   ",
        "There are 4 items and 2 boxes.",
    ],
)
def test_no_candidate_maps_to_no_answer_extracted(text: str) -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer(text), math_context("What is 2 + 2?"))

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.NO_ANSWER_EXTRACTED
    assert result.score is None
    assert result.detail["case_id"] == "math_arith_v1_add_2_2"
    assert result.detail["expected"] == "4"
    assert result.detail["candidates_considered"] == 0
    assert "observed" not in result.detail


def test_ambiguous_candidate_maps_to_ambiguous_answer() -> None:
    challenger = MathChallenger()

    result = run_verify(
        challenger,
        make_answer("Answer: 4\nAlso \\boxed{5}"),
        math_context("What is 2 + 2?"),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.AMBIGUOUS_ANSWER
    assert result.detail["candidates_considered"] == 2
    assert "observed" not in result.detail


@pytest.mark.parametrize(
    "text",
    [
        "Answer:",
        "Answer: four apples",
        r"\boxed{\frac{1}{2}}",
        r"\boxed{4",
    ],
)
def test_malformed_extraction_maps_to_unsupported_answer(text: str) -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer(text), math_context("What is 2 + 2?"))

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.UNSUPPORTED_ANSWER
    assert "observed" not in result.detail


# ---------------------------------------------------------------------------
# Arithmetic invalid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Answer: 1 / 0",
        "Answer: 1 +",
        "Answer: 2 ** 65",
        "Answer: 10 ** 999999999",
    ],
)
def test_invalid_arithmetic_maps_to_invalid_expression(text: str) -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer(text), math_context("What is 2 + 2?"))

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.INVALID_EXPRESSION
    assert result.score is None
    assert result.detail["case_id"] == "math_arith_v1_add_2_2"
    assert result.detail["expected"] == "4"
    assert "observed" not in result.detail


# ---------------------------------------------------------------------------
# Finish reason precedence
# ---------------------------------------------------------------------------


def test_finish_reason_length_takes_precedence() -> None:
    challenger = MathChallenger()

    result = run_verify(
        challenger,
        make_answer("Answer: 4"),
        math_context("What is 2 + 2?", finish_reason=FinishReason.LENGTH),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.TRUNCATED_ANSWER
    assert result.score is None
    assert result.detail["output_truncated"] is True
    assert "case_id" not in result.detail
    assert "expected" not in result.detail
    assert "observed" not in result.detail


def test_finish_reason_length_precedes_unknown_query() -> None:
    challenger = MathChallenger()

    result = run_verify(
        challenger,
        make_answer("Answer: 4"),
        math_context("What is 9 + 9?", finish_reason=FinishReason.LENGTH),
    )

    assert result.reason is VerificationReason.TRUNCATED_ANSWER


def test_finish_reason_error_returns_unsupported_answer() -> None:
    challenger = MathChallenger()

    result = run_verify(
        challenger,
        make_answer("Answer: 4"),
        math_context("What is 2 + 2?", finish_reason=FinishReason.ERROR),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.UNSUPPORTED_ANSWER
    assert result.score is None
    assert "case_id" not in result.detail


def test_finish_reason_error_precedes_unknown_query() -> None:
    challenger = MathChallenger()

    result = run_verify(
        challenger,
        make_answer("Answer: 4"),
        math_context("What is 9 + 9?", finish_reason=FinishReason.ERROR),
    )

    assert result.reason is VerificationReason.UNSUPPORTED_ANSWER


# ---------------------------------------------------------------------------
# Detail hygiene / privacy / allowlist
# ---------------------------------------------------------------------------


def test_detail_keys_are_allowlisted_and_no_raw_prose_leaks() -> None:
    challenger = MathChallenger()
    raw = "After careful thought, the answer is 4 because 2 and 2 make 4."

    result = run_verify(
        challenger,
        make_answer(f"{raw}\nAnswer: 4"),
        math_context("What is 2 + 2?"),
    )

    assert set(result.detail.keys()).issubset(DETAIL_ALLOWLIST)
    serialized = repr(result.detail)
    assert "careful thought" not in serialized
    assert "because 2 and 2 make 4" not in serialized
    assert "What is 2 + 2?" not in serialized
    assert "Answer:" not in serialized


def test_detail_contains_no_extracted_expression_text() -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer("Answer: (2 + 2)"), math_context("What is 2 + 2?"))

    assert "(2 + 2)" not in repr(result.detail)
    assert set(result.detail.keys()).issubset(DETAIL_ALLOWLIST)


def test_result_has_no_authoritative_field() -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer("Answer: 4"), math_context("What is 2 + 2?"))

    assert not hasattr(result, "authoritative")
    assert "authoritative" not in result.detail


# ---------------------------------------------------------------------------
# Purity / coupling guards
# ---------------------------------------------------------------------------


def test_module_has_no_authority_or_provider_controller_coupling() -> None:
    source = math_module.__file__
    assert source is not None
    text = open(source, encoding="utf-8").read()

    for forbidden in (
        "TRUSTED_CHECKERS",
        "EvidenceProjector",
        "project_evidence",
        "authoritative",
        "neuroroute.providers",
        "neuroroute.controller",
        "neuroroute.execution",
        "requests",
        "httpx",
        "socket",
        "subprocess",
        "os.system",
        "eval(",
        "exec(",
    ):
        assert forbidden not in text


# ---------------------------------------------------------------------------
# Latency reporting
# ---------------------------------------------------------------------------


def _assert_latency(result: ChallengeResult) -> None:
    assert isinstance(result.latency_ms, int)
    assert not isinstance(result.latency_ms, bool)
    assert result.latency_ms >= 0


@pytest.mark.parametrize(
    ("answer_text", "context", "expected_reason"),
    [
        (
            "Answer: 4",
            math_context("What is 2 + 2?", finish_reason=FinishReason.LENGTH),
            VerificationReason.TRUNCATED_ANSWER,
        ),
        (
            "Answer: 4",
            math_context("What is 2 + 2?", finish_reason=FinishReason.ERROR),
            VerificationReason.UNSUPPORTED_ANSWER,
        ),
        (
            "Answer: 4",
            math_context("What is 9 + 9?"),
            VerificationReason.UNSUPPORTED_QUERY,
        ),
        (
            "I don't know.",
            math_context("What is 2 + 2?"),
            VerificationReason.NO_ANSWER_EXTRACTED,
        ),
        (
            "Answer: 4\nAlso \\boxed{5}",
            math_context("What is 2 + 2?"),
            VerificationReason.AMBIGUOUS_ANSWER,
        ),
        (
            "Answer: four",
            math_context("What is 2 + 2?"),
            VerificationReason.UNSUPPORTED_ANSWER,
        ),
        (
            "Answer: 1 / 0",
            math_context("What is 2 + 2?"),
            VerificationReason.INVALID_EXPRESSION,
        ),
        (
            "Answer: 4",
            math_context("What is 2 + 2?"),
            VerificationReason.EXACT_MATCH,
        ),
        (
            "Answer: 5",
            math_context("What is 2 + 2?"),
            VerificationReason.VALUE_MISMATCH,
        ),
    ],
)
def test_all_major_paths_report_nonnegative_latency(
    answer_text: str, context: VerificationContext, expected_reason: VerificationReason
) -> None:
    challenger = MathChallenger()

    result = run_verify(challenger, make_answer(answer_text), context)

    assert result.reason is expected_reason
    _assert_latency(result)
    assert "latency_ms" not in result.detail
