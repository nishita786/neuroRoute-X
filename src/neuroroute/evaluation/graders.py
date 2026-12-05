"""Independent deterministic graders for evaluation.

Graders compare a produced answer against the case gold answer. They must not use
MathChallenger or any other verifier verdict as accuracy ground truth. A verifier
may produce evidence; only the independent grader produces correctness labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

from neuroroute.domain.enums import TaskType
from neuroroute.errors import ValidationError
from neuroroute.evaluation.cases import EvalCase


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?\d+)?")
_ANSWER_RE = re.compile(r"(?i)\b(?:final\s+answer|answer)\s*[:=]\s*(.+)")


def extract_answer_text(text: str) -> str:
    """Extract a final answer span from model text.

    If an explicit answer label is present, use the last labeled value. Otherwise
    use the last non-empty line. This is a grader convenience, not a verifier.
    """

    _require(isinstance(text, str), "text must be a string")
    stripped = text.strip()
    if not stripped:
        return ""
    matches = list(_ANSWER_RE.finditer(stripped))
    if matches:
        return matches[-1].group(1).strip()
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if line:
            return line
    return ""


def normalize_math_answer(value: str) -> str:
    """Normalize a math answer to a comparable canonical string.

    Supports exact integers, fractions like `1/3`, and decimal forms that can be
    represented as Fractions. Returns normalized text when no numeric form can be
    parsed.
    """

    text = extract_answer_text(value)
    if not text:
        return ""
    text = text.replace(",", "").strip()
    text = text.rstrip(".")
    match = _NUM_RE.fullmatch(text)
    if not match:
        # Fall back to last numeric token in the extracted answer.
        tokens = _NUM_RE.findall(text)
        if len(tokens) == 1:
            text = tokens[0]
        else:
            return _normalize_text(text)
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            frac = Fraction(int(num), int(den))
        elif "." in text:
            frac = Fraction(text)
        else:
            frac = Fraction(int(text), 1)
    except Exception:
        return _normalize_text(text)
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


@dataclass(frozen=True, slots=True)
class GradeResult:
    case_id: str
    task_type: TaskType
    correct: bool
    expected: str
    observed: str
    grader: str

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "task_type": self.task_type.value,
            "correct": self.correct,
            "expected": self.expected,
            "observed": self.observed,
            "grader": self.grader,
        }


class Grader(Protocol):
    name: str

    def grade(self, case: EvalCase, answer_text: str) -> GradeResult: ...


class ExactMathGrader:
    """Independent math grader using normalized answer comparison."""

    name = "exact_math_v1"

    def grade(self, case: EvalCase, answer_text: str) -> GradeResult:
        _require(isinstance(case, EvalCase), "case must be an EvalCase")
        _require(case.task_type is TaskType.MATH, "ExactMathGrader supports math only")
        expected = normalize_math_answer(case.gold_answer)
        observed = normalize_math_answer(answer_text)
        correct = bool(expected) and expected == observed
        return GradeResult(
            case_id=case.case_id,
            task_type=case.task_type,
            correct=correct,
            expected=expected,
            observed=observed,
            grader=self.name,
        )


def grader_for_case(case: EvalCase) -> Grader:
    _require(isinstance(case, EvalCase), "case must be an EvalCase")
    if case.task_type is TaskType.MATH:
        return ExactMathGrader()
    raise ValidationError(f"no independent grader configured for task_type={case.task_type.value!r}")


__all__ = [
    "ExactMathGrader",
    "GradeResult",
    "Grader",
    "extract_answer_text",
    "grader_for_case",
    "normalize_math_answer",
]
