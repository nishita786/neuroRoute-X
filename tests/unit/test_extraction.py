"""Unit tests for strict answer extraction (Phase 2.3, Step 2).

Everything here is offline and side-effect free: extraction only inspects text.
No arithmetic is evaluated, so candidate values are asserted as normalised
strings rather than computed numbers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import neuroroute.challengers.extraction as extraction_module
from neuroroute.challengers.extraction import (
    ExtractionReason,
    ExtractionResult,
    ExtractionStatus,
    extract_candidate,
)
from neuroroute.domain.enums import AnswerStage, ModelTier
from neuroroute.domain.models import Answer, ModelRef
from neuroroute.errors import ValidationError


def make_answer(text: str) -> Answer:
    return Answer(
        text=text,
        model=ModelRef(name="mock-base-1", tier=ModelTier.BASE),
        stage=AnswerStage.INITIAL,
    )


def assert_extracted(
    text: str | Answer, value: str, reason: ExtractionReason
) -> ExtractionResult:
    result = extract_candidate(text)

    assert result.status is ExtractionStatus.EXTRACTED
    assert result.reason is reason
    assert result.candidate == value
    return result


def assert_no_candidate(text: object, reason: ExtractionReason) -> ExtractionResult:
    result = extract_candidate(text)  # type: ignore[arg-type]

    assert result.status is ExtractionStatus.NO_CANDIDATE
    assert result.reason is reason
    assert result.candidate is None
    return result


# ---------------------------------------------------------------------------
# Answer: labels
# ---------------------------------------------------------------------------


def test_answer_label_extracts_the_expression() -> None:
    assert_extracted("The sum is 8.\nAnswer: 8", "8", ExtractionReason.ANSWER_LABEL)


@pytest.mark.parametrize(
    "text",
    [
        "ANSWER: 4",
        "answer: 4",
        "AnSwEr : 4",
        "  Answer  :  4  ",
    ],
)
def test_answer_label_is_case_insensitive_and_tolerates_spacing(text: str) -> None:
    assert_extracted(text, "4", ExtractionReason.ANSWER_LABEL)


def test_answer_label_payload_whitespace_is_normalised() -> None:
    assert_extracted("Answer:   4   +   4  ", "4 + 4", ExtractionReason.ANSWER_LABEL)


def test_repeated_identical_answer_lines_use_the_last_one() -> None:
    result = assert_extracted(
        "Answer: 4\nAnswer: 4", "4", ExtractionReason.ANSWER_LABEL
    )

    assert result.candidates_considered == 1


def test_whitespace_is_not_content_when_comparing_label_and_boxed_candidates() -> None:
    result = assert_extracted(
        "Answer: 4 + 4\nAlso written as \\boxed{4+4}",
        "4 + 4",
        ExtractionReason.ANSWER_LABEL,
    )

    assert result.candidates_considered == 2


def test_only_the_last_answer_line_is_used() -> None:
    result = assert_extracted("Answer: 4\nAnswer: 5", "5", ExtractionReason.ANSWER_LABEL)

    assert result.candidates_considered == 1


def test_earlier_answer_line_does_not_survive_an_empty_final_label() -> None:
    result = extract_candidate("Answer: 4\nAnswer:")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.EMPTY_EXPRESSION
    assert result.candidate is None
    assert result.candidates_considered == 0


def test_earlier_answer_line_does_not_survive_an_unsupported_final_label() -> None:
    result = extract_candidate("Answer: 4\nAnswer: four")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.UNSUPPORTED_EXPRESSION
    assert result.candidate is None
    assert result.candidates_considered == 0


def test_earlier_malformed_label_does_not_block_the_final_label() -> None:
    result = assert_extracted("Answer: four\nAnswer: 4", "4", ExtractionReason.ANSWER_LABEL)

    assert result.candidates_considered == 1


def test_empty_answer_label_is_malformed() -> None:
    result = extract_candidate("Answer:")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.EMPTY_EXPRESSION
    assert result.candidate is None


def test_answer_label_with_prose_payload_is_malformed() -> None:
    result = extract_candidate("Answer: four")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.UNSUPPORTED_EXPRESSION


def test_answer_label_with_units_is_malformed() -> None:
    result = extract_candidate("Answer: 4 apples")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.UNSUPPORTED_EXPRESSION


def test_malformed_label_without_a_colon_is_not_an_answer() -> None:
    assert_no_candidate("Answer 4", ExtractionReason.NO_ANSWER_PRESENT)


def test_answer_label_with_an_equals_sign_is_malformed() -> None:
    result = extract_candidate("Answer: 4 = 2 + 2")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.UNSUPPORTED_EXPRESSION


# ---------------------------------------------------------------------------
# Boxed answers
# ---------------------------------------------------------------------------


def test_boxed_answer_is_extracted() -> None:
    assert_extracted(r"The result is \boxed{12}.", "12", ExtractionReason.BOXED)


def test_boxed_answer_whitespace_is_normalised() -> None:
    assert_extracted(r"\boxed{ 6 * 7 }", "6 * 7", ExtractionReason.BOXED)


def test_boxed_answer_may_span_lines() -> None:
    assert_extracted("\\boxed{1 +\n2}", "1 + 2", ExtractionReason.BOXED)


def test_multiple_identical_boxed_answers_collapse() -> None:
    result = assert_extracted(r"\boxed{3} and \boxed{ 3 }", "3", ExtractionReason.BOXED)

    assert result.candidates_considered == 2


def test_multiple_different_boxed_answers_are_ambiguous() -> None:
    result = extract_candidate(r"\boxed{1} and \boxed{2}")

    assert result.status is ExtractionStatus.AMBIGUOUS
    assert result.reason is ExtractionReason.MULTIPLE_CANDIDATES
    assert result.candidates_considered == 2


def test_empty_boxed_span_is_malformed() -> None:
    result = extract_candidate(r"\boxed{}")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.EMPTY_EXPRESSION


def test_nested_boxed_braces_are_malformed() -> None:
    result = extract_candidate(r"\boxed{\frac{1}{2}}")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.NESTED_BOXED_BRACES


def test_unbalanced_boxed_braces_are_malformed() -> None:
    result = extract_candidate(r"The result is \boxed{4")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.UNBALANCED_BOXED_BRACES
    assert result.candidate is None


def test_unbalanced_braces_stop_further_box_scanning() -> None:
    result = extract_candidate(r"\boxed{4 then \boxed{5")

    assert result.status is ExtractionStatus.MALFORMED
    assert result.reason is ExtractionReason.UNBALANCED_BOXED_BRACES


def test_malformed_marker_does_not_block_a_valid_boxed_candidate() -> None:
    result = assert_extracted(r"\boxed{{1}} \boxed{2}", "2", ExtractionReason.BOXED)

    assert result.candidates_considered == 1


# ---------------------------------------------------------------------------
# Bare expressions and prose rejection
# ---------------------------------------------------------------------------


def test_bare_arithmetic_expression_is_extracted() -> None:
    assert_extracted("  (2 + 3) * 4 ", "(2 + 3) * 4", ExtractionReason.BARE_EXPRESSION)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4", "4"),
        ("  -3.5 + 2  ", "-3.5 + 2"),
        ("7 // 2 % 3", "7 // 2 % 3"),
        ("2**10", "2**10"),
        (".5 + .25", ".5 + .25"),
    ],
)
def test_bare_expression_variants(text: str, expected: str) -> None:
    assert_extracted(text, expected, ExtractionReason.BARE_EXPRESSION)


@pytest.mark.parametrize(
    "text",
    [
        "There are 4 items and 2 boxes.",
        "The answer is 2 + 2.",
        "4 out of 5",
        "I counted 12.",
    ],
)
def test_ordinary_prose_containing_numbers_is_not_extracted(text: str) -> None:
    assert_no_candidate(text, ExtractionReason.NO_ANSWER_PRESENT)


@pytest.mark.parametrize(
    "text",
    [
        "2^3",
        "4 $ 5",
        "one plus one",
        "Answer: 4, obviously",
    ],
)
def test_unsupported_characters_do_not_produce_a_candidate(text: str) -> None:
    result = extract_candidate(text)

    assert result.candidate is None
    assert result.status is not ExtractionStatus.EXTRACTED


def test_multi_line_digits_are_not_one_expression() -> None:
    assert_no_candidate("4\n5", ExtractionReason.NO_ANSWER_PRESENT)


def test_empty_answer_is_reported_as_empty_text() -> None:
    assert_no_candidate("", ExtractionReason.EMPTY_TEXT)


@pytest.mark.parametrize("text", ["   ", "\n\t\n", "\r\n"])
def test_whitespace_only_answer_is_empty_text(text: str) -> None:
    assert_no_candidate(text, ExtractionReason.EMPTY_TEXT)


@pytest.mark.parametrize("value", [None, 42, 4.0, b"4", ["4"], object()])
def test_non_string_input_is_reported_not_raised(value: object) -> None:
    assert_no_candidate(value, ExtractionReason.NON_TEXT_ANSWER)


# ---------------------------------------------------------------------------
# Mixed formats, line endings, and Answer objects
# ---------------------------------------------------------------------------


def test_final_label_matching_a_boxed_answer_is_extracted() -> None:
    result = assert_extracted(
        "Answer: 1\nAnswer: 4\nAlso written as \\boxed{4}.",
        "4",
        ExtractionReason.ANSWER_LABEL,
    )

    assert result.candidates_considered == 2


def test_final_label_conflicting_with_a_boxed_answer_is_ambiguous() -> None:
    result = extract_candidate("Answer: 4\nAnswer: 9\nAlso written as \\boxed{5}.")

    assert result.status is ExtractionStatus.AMBIGUOUS
    assert result.reason is ExtractionReason.MULTIPLE_CANDIDATES
    assert result.candidate is None
    assert result.candidates_considered == 2


@pytest.mark.parametrize(
    "text",
    [
        "Work:\r\nAnswer: 4\r\n",
        "Work:\rAnswer: 4\r",
        "Work:\nAnswer: 4\n",
    ],
)
def test_newline_variants_are_handled_consistently(text: str) -> None:
    assert_extracted(text, "4", ExtractionReason.ANSWER_LABEL)


def test_answer_object_text_is_used() -> None:
    assert_extracted(make_answer("So the total is\nAnswer: 9"), "9", ExtractionReason.ANSWER_LABEL)


def test_answer_object_with_a_bare_expression_is_extracted() -> None:
    assert_extracted(make_answer("2 + 2"), "2 + 2", ExtractionReason.BARE_EXPRESSION)


# ---------------------------------------------------------------------------
# Result contract and privacy
# ---------------------------------------------------------------------------


def test_extraction_result_has_no_verdict_or_evidence_status() -> None:
    result = extract_candidate("Answer: 4")

    assert not hasattr(result, "verdict")
    assert not hasattr(result, "evidence_status")


def test_extraction_result_is_frozen_and_slotted() -> None:
    result = extract_candidate("Answer: 4")

    with pytest.raises(AttributeError):
        result.candidate = "5"  # type: ignore[misc]
    assert not hasattr(result, "__dict__")


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (ExtractionStatus.EXTRACTED, ExtractionReason.MULTIPLE_CANDIDATES),
        (ExtractionStatus.AMBIGUOUS, ExtractionReason.ANSWER_LABEL),
        (ExtractionStatus.MALFORMED, ExtractionReason.EMPTY_TEXT),
        (ExtractionStatus.NO_CANDIDATE, ExtractionReason.BOXED),
    ],
)
def test_invalid_status_reason_pairs_are_rejected(
    status: ExtractionStatus, reason: ExtractionReason
) -> None:
    with pytest.raises(ValidationError, match="is not valid for status"):
        ExtractionResult(
            status=status,
            reason=reason,
            candidate="4" if status is ExtractionStatus.EXTRACTED else None,
        )


def test_plain_strings_are_not_accepted_as_status_or_reason() -> None:
    with pytest.raises(ValidationError, match="status must be an ExtractionStatus"):
        ExtractionResult(status="extracted", reason=ExtractionReason.ANSWER_LABEL)

    with pytest.raises(ValidationError, match="reason must be an ExtractionReason"):
        ExtractionResult(status=ExtractionStatus.EXTRACTED, reason="answer_label")


def test_extracted_requires_a_candidate() -> None:
    with pytest.raises(ValidationError, match="EXTRACTED requires"):
        ExtractionResult(status=ExtractionStatus.EXTRACTED, reason=ExtractionReason.ANSWER_LABEL)

    with pytest.raises(ValidationError, match="EXTRACTED requires"):
        ExtractionResult(
            status=ExtractionStatus.EXTRACTED,
            reason=ExtractionReason.ANSWER_LABEL,
            candidate="   ",
        )


@pytest.mark.parametrize(
    "status",
    [ExtractionStatus.AMBIGUOUS, ExtractionStatus.MALFORMED, ExtractionStatus.NO_CANDIDATE],
)
def test_non_extracted_results_must_not_carry_a_candidate(status: ExtractionStatus) -> None:
    reason = {
        ExtractionStatus.AMBIGUOUS: ExtractionReason.MULTIPLE_CANDIDATES,
        ExtractionStatus.MALFORMED: ExtractionReason.EMPTY_EXPRESSION,
        ExtractionStatus.NO_CANDIDATE: ExtractionReason.EMPTY_TEXT,
    }[status]

    with pytest.raises(ValidationError, match="only EXTRACTED"):
        ExtractionResult(status=status, reason=reason, candidate="4")


@pytest.mark.parametrize("considered", [-1, 1.0, True, "2", None])
def test_candidates_considered_must_be_a_non_negative_int(considered: object) -> None:
    with pytest.raises(ValidationError, match="candidates_considered"):
        ExtractionResult(
            status=ExtractionStatus.EXTRACTED,
            reason=ExtractionReason.ANSWER_LABEL,
            candidate="4",
            candidates_considered=considered,
        )


def test_raw_prose_is_not_present_on_the_result() -> None:
    text = "There are 4 items and 2 boxes, but no worked answer."
    result = extract_candidate(text)

    assert result.candidate is None
    assert "items" not in repr(result)
    assert "boxes" not in repr(result)


def test_privacy_holds_for_malformed_prose_payloads() -> None:
    result = extract_candidate("Answer: four apples")

    assert result.candidate is None
    assert "apples" not in repr(result)


# ---------------------------------------------------------------------------
# Module purity: no evaluation and no verdict coupling
# ---------------------------------------------------------------------------


def test_extraction_module_contains_no_evaluation_or_verdict_coupling() -> None:
    source = Path(extraction_module.__file__ or "").read_text(encoding="utf-8")

    for forbidden in (
        "VerificationVerdict",
        "VerificationReason",
        "ChallengeResult",
        "import ast",
        "ast.parse",
        "eval(",
        "exec(",
        "subprocess",
        "neuroroute.providers",
        "neuroroute.controller",
        "neuroroute.execution",
    ):
        assert forbidden not in source
