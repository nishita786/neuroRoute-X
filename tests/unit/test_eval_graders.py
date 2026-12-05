from __future__ import annotations

import pytest

from neuroroute.domain.enums import TaskType
from neuroroute.errors import ValidationError
from neuroroute.evaluation.cases import EvalCase
from neuroroute.evaluation.graders import (
    ExactMathGrader,
    extract_answer_text,
    grader_for_case,
    normalize_math_answer,
)


def math_case(gold: str = "4", query: str = "What is 2 + 2?") -> EvalCase:
    return EvalCase(case_id="c1", task_type=TaskType.MATH, query=query, gold_answer=gold)


def test_extract_answer_text_prefers_explicit_label() -> None:
    assert extract_answer_text("Reasoning...\nAnswer: 42") == "42"
    assert extract_answer_text("final answer: -3") == "-3"
    assert extract_answer_text("Answer: 1\nAnswer: 2") == "2"


def test_extract_answer_text_falls_back_to_last_nonempty_line() -> None:
    assert extract_answer_text("line1\n\n42\n") == "42"
    assert extract_answer_text("") == ""


def test_normalize_math_answer_handles_int_fraction_decimal() -> None:
    assert normalize_math_answer("4") == "4"
    assert normalize_math_answer("Answer: 04.0") == "4"
    assert normalize_math_answer("1/3") == "1/3"
    assert normalize_math_answer("2/6") == "1/3"
    assert normalize_math_answer("-3") == "-3"
    assert normalize_math_answer("0.3") == "3/10"
    assert normalize_math_answer("3/1") == "3"


def test_exact_math_grader_is_independent_of_challenger() -> None:
    grader = ExactMathGrader()
    result = grader.grade(math_case(gold="4"), "After checking, answer: 4")
    assert result.correct is True
    assert result.expected == "4"
    assert result.observed == "4"
    assert result.grader == "exact_math_v1"

    wrong = grader.grade(math_case(gold="4"), "Answer: 5")
    assert wrong.correct is False
    assert wrong.observed == "5"


def test_exact_math_grader_marks_unparseable_as_incorrect() -> None:
    grader = ExactMathGrader()
    result = grader.grade(math_case(gold="4"), "I do not know")
    assert result.correct is False
    assert result.observed == "i do not know"


def test_grader_for_case_returns_math_grader() -> None:
    grader = grader_for_case(math_case())
    assert isinstance(grader, ExactMathGrader)


def test_grader_for_case_rejects_unsupported_task() -> None:
    # Build a case-like object with unsupported task by bypassing enum? TaskType only has MATH/CODE.
    case = EvalCase(case_id="c", task_type=TaskType.CODE, query="q", gold_answer="x")
    with pytest.raises(ValidationError, match="no independent grader"):
        grader_for_case(case)


def test_normalize_math_answer_rejects_non_string() -> None:
    with pytest.raises(ValidationError, match="text must be a string"):
        normalize_math_answer(None)  # type: ignore[arg-type]
