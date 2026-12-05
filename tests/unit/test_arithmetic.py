"""Unit tests for the exact arithmetic evaluator (Phase 2.3, Step 3).

Everything here is offline and side-effect free. The evaluator parses and walks
an AST; it never executes candidate code. Values are asserted as
``Fraction`` objects so a float round-trip cannot hide inside a passing test.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

import neuroroute.challengers.arithmetic as arithmetic_module
from neuroroute.challengers.arithmetic import (
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_EXPONENT,
    MAX_EXPRESSION_LENGTH,
    MAX_RATIONAL_BITS,
    EvaluationReason,
    EvaluationResult,
    EvaluationStatus,
    evaluate_expression,
)
from neuroroute.errors import ValidationError


def assert_valid(expression: str, expected: Fraction | int | str) -> EvaluationResult:
    result = evaluate_expression(expression)

    assert result.status is EvaluationStatus.VALID
    assert result.reason is EvaluationReason.EVALUATED
    assert result.value == Fraction(expected)
    assert type(result.value) is Fraction
    return result


def assert_invalid(expression: object, reason: EvaluationReason) -> EvaluationResult:
    result = evaluate_expression(expression)  # type: ignore[arg-type]

    assert result.status is EvaluationStatus.INVALID
    assert result.reason is reason
    assert result.value is None
    return result


def balanced_sum(terms: int) -> str:
    """Build a shallow, balanced sum of ``terms`` ones.

    A left-leaning chain would trip the depth limit first, so node-count tests
    need a wide tree to isolate the node bound.
    """

    parts = ["1"] * terms
    while len(parts) > 1:
        merged = [f"({parts[index]} + {parts[index + 1]})" for index in range(0, len(parts) - 1, 2)]
        if len(parts) % 2:
            merged.append(parts[-1])
        parts = merged
    return parts[0]


# ---------------------------------------------------------------------------
# Literals and exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("0", 0),
        ("42", 42),
        ("-17", -17),
        ("1_000", 1000),
    ],
)
def test_integer_literals_evaluate_exactly(expression: str, expected: int) -> None:
    assert_valid(expression, expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("0.1", "1/10"),
        ("0.3", "3/10"),
        ("1.5", "3/2"),
        (".5", "1/2"),
        ("1.", 1),
        ("1e3", 1000),
        ("1e-3", "1/1000"),
        ("1_000.5", "2001/2"),
    ],
)
def test_decimal_literals_are_exact(expression: str, expected: Fraction | int | str) -> None:
    assert_valid(expression, expected)


def test_decimal_addition_has_no_binary_float_error() -> None:
    # In float arithmetic this is 0.30000000000000004. Here it is exactly 3/10.
    assert_valid("0.1 + 0.2", "3/10")


def test_decimal_underflow_is_not_silently_zero() -> None:
    # 1e-400 underflows a binary float to 0.0; exact rational arithmetic keeps it.
    result = assert_valid("1e-400", Fraction(1, 10**400))

    assert result.value is not None
    assert result.value != 0
    assert result.value.denominator.bit_length() <= MAX_RATIONAL_BITS


def test_large_but_bounded_decimal_is_exact() -> None:
    result = assert_valid("1e400", 10**400)

    assert result.value is not None
    assert result.value.numerator.bit_length() <= MAX_RATIONAL_BITS


def test_zero_with_a_huge_decimal_exponent_is_still_zero() -> None:
    assert_valid("0e999999999", 0)


# ---------------------------------------------------------------------------
# Fractions, precedence, and parentheses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 / 3", "1/3"),
        ("(1 / 3) * 3", 1),
        ("10 / 4", "5/2"),
        ("2 / 4", "1/2"),
        ("-1 / 3", "-1/3"),
    ],
)
def test_exact_fractions(expression: str, expected: Fraction | int | str) -> None:
    assert_valid(expression, expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("2 * 3 + 4", 10),
        ("2 + 3 - 4", 1),
        ("2 ** 3 ** 2", 512),
        ("(2 ** 3) ** 2", 64),
        ("-2 ** 2", -4),
        ("(-2) ** 2", 4),
        ("-(2 + 3)", -5),
        ("2 * (3 + (4 - 1))", 12),
    ],
)
def test_operator_precedence_and_grouping(
    expression: str, expected: Fraction | int | str
) -> None:
    assert_valid(expression, expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("+5", 5),
        ("-5", -5),
        ("--5", 5),
        ("- -5", 5),
        ("+-+5", -5),
        ("-(1 / 4)", "-1/4"),
    ],
)
def test_unary_operators(expression: str, expected: Fraction | int | str) -> None:
    assert_valid(expression, expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("7 + 2", 9),
        ("7 - 2", 5),
        ("7 * 2", 14),
        ("7 / 2", "7/2"),
        ("7 // 2", 3),
        ("7 % 2", 1),
        ("7 ** 2", 49),
        ("-7 // 2", -4),
        ("-7 % 2", 1),
        ("7 // -2", -4),
        ("7 % -2", -1),
        ("0 ** 5", 0),
        ("0 ** 0", 1),
    ],
)
def test_every_supported_binary_operator(
    expression: str, expected: Fraction | int | str
) -> None:
    assert_valid(expression, expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 ** 10", 1024),
        ("2 ** 64", 2**64),
        ("2 ** 3.0", 8),
        ("2 ** (6 / 2)", 8),
        ("2 ** -3", "1/8"),
        ("2 ** -64", Fraction(1, 2**64)),
        ("(1 / 2) ** 3", "1/8"),
        ("(2 / 3) ** 2", "4/9"),
    ],
)
def test_integer_exponents_including_negative(
    expression: str, expected: Fraction | int | str
) -> None:
    assert_valid(expression, expected)


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("4 ** 0.5", EvaluationReason.NON_INTEGER_EXPONENT),
        ("4 ** (1 / 2)", EvaluationReason.NON_INTEGER_EXPONENT),
        ("8 ** (2 / 3)", EvaluationReason.NON_INTEGER_EXPONENT),
        ("2 ** -0.5", EvaluationReason.NON_INTEGER_EXPONENT),
    ],
)
def test_fractional_exponents_are_rejected(expression: str, reason: EvaluationReason) -> None:
    assert_invalid(expression, reason)


# ---------------------------------------------------------------------------
# Division by zero and invalid operations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "1 / 0",
        "1 // 0",
        "1 % 0",
        "0 / 0",
        "1 / (2 - 2)",
        "0 ** -1",
        "(1 - 1) ** -2",
    ],
)
def test_division_by_zero_is_a_structured_invalid_result(expression: str) -> None:
    assert_invalid(expression, EvaluationReason.DIVISION_BY_ZERO)


# ---------------------------------------------------------------------------
# Syntax and unsupported constructs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("", EvaluationReason.EMPTY_EXPRESSION),
        ("   ", EvaluationReason.EMPTY_EXPRESSION),
        ("\n\t\n", EvaluationReason.EMPTY_EXPRESSION),
        ("1 +", EvaluationReason.SYNTAX_ERROR),
        ("(1", EvaluationReason.SYNTAX_ERROR),
        ("1 2", EvaluationReason.SYNTAX_ERROR),
        ("1 + * 2", EvaluationReason.SYNTAX_ERROR),
        ("1 = 2", EvaluationReason.SYNTAX_ERROR),
        ("x = 1", EvaluationReason.SYNTAX_ERROR),
        ("import os", EvaluationReason.SYNTAX_ERROR),
        ("1; 2", EvaluationReason.SYNTAX_ERROR),
        ("1 +\n2", EvaluationReason.SYNTAX_ERROR),
        ("\x001", EvaluationReason.SYNTAX_ERROR),
    ],
)
def test_empty_or_unparseable_input_is_invalid(
    expression: str, reason: EvaluationReason
) -> None:
    assert_invalid(expression, reason)


@pytest.mark.parametrize(
    "expression",
    [
        "(\n1 + 2\n)",
        " 1 + 2 ",
    ],
)
def test_valid_input_may_span_lines_inside_parentheses(expression: str) -> None:
    assert_valid(expression, 3)


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("x", EvaluationReason.UNSUPPORTED_NODE),
        ("x + 1", EvaluationReason.UNSUPPORTED_NODE),
        ("f(1)", EvaluationReason.UNSUPPORTED_NODE),
        ("(1).real", EvaluationReason.UNSUPPORTED_NODE),
        ("[1][0]", EvaluationReason.UNSUPPORTED_NODE),
        ("[1, 2]", EvaluationReason.UNSUPPORTED_NODE),
        ("{1, 2}", EvaluationReason.UNSUPPORTED_NODE),
        ("{1: 2}", EvaluationReason.UNSUPPORTED_NODE),
        ("(1, 2)", EvaluationReason.UNSUPPORTED_NODE),
        ("1 if 2 else 3", EvaluationReason.UNSUPPORTED_NODE),
        ("lambda: 1", EvaluationReason.UNSUPPORTED_NODE),
        ("(x := 1)", EvaluationReason.UNSUPPORTED_NODE),
        ("1 < 2", EvaluationReason.UNSUPPORTED_NODE),
        ("1 == 2", EvaluationReason.UNSUPPORTED_NODE),
        ("1 and 2", EvaluationReason.UNSUPPORTED_NODE),
        ("not 1", EvaluationReason.UNSUPPORTED_NODE),
        ("~1", EvaluationReason.UNSUPPORTED_NODE),
        ("1 << 2", EvaluationReason.UNSUPPORTED_NODE),
        ("1 | 2", EvaluationReason.UNSUPPORTED_NODE),
        ("1 @ 2", EvaluationReason.UNSUPPORTED_NODE),
        ("f'{1}'", EvaluationReason.UNSUPPORTED_NODE),
        ("'1'", EvaluationReason.UNSUPPORTED_LITERAL),
        ("True", EvaluationReason.UNSUPPORTED_LITERAL),
        ("False", EvaluationReason.UNSUPPORTED_LITERAL),
        ("None", EvaluationReason.UNSUPPORTED_LITERAL),
        ("...", EvaluationReason.UNSUPPORTED_LITERAL),
        ("1j", EvaluationReason.UNSUPPORTED_LITERAL),
        ("b'1'", EvaluationReason.UNSUPPORTED_LITERAL),
    ],
)
def test_unsupported_python_constructs_are_rejected(
    expression: str, reason: EvaluationReason
) -> None:
    assert_invalid(expression, reason)


def test_booleans_are_never_read_as_integers() -> None:
    # ``True`` is a subclass of ``int`` in Python; the evaluator must not care.
    for expression in ("True", "False", "True + 1"):
        result = evaluate_expression(expression)

        assert result.status is EvaluationStatus.INVALID
        assert result.reason is EvaluationReason.UNSUPPORTED_LITERAL
        assert result.value is None


# ---------------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------------


def test_documented_limits_are_positive_and_ordered() -> None:
    assert 0 < MAX_EXPRESSION_LENGTH
    assert 0 < MAX_AST_NODES
    assert 0 < MAX_AST_DEPTH
    assert 0 < MAX_EXPONENT
    assert 0 < MAX_RATIONAL_BITS


def test_expression_length_is_capped_before_parsing() -> None:
    expression = "1" + " + 1" * (MAX_EXPRESSION_LENGTH // 4 + 1)

    assert len(expression) > MAX_EXPRESSION_LENGTH
    assert_invalid(expression, EvaluationReason.EXPRESSION_TOO_LONG)


def test_a_very_long_literal_is_refused_without_evaluation() -> None:
    assert_invalid("9" * 100_000, EvaluationReason.EXPRESSION_TOO_LONG)


def test_node_count_at_the_limit_is_accepted() -> None:
    # 21 leaves produce 3 * 21 - 1 = 62 nodes, below MAX_AST_NODES.
    expression = balanced_sum(21)

    assert len(expression) <= MAX_EXPRESSION_LENGTH
    assert_valid(expression, 21)


def test_node_count_above_the_limit_is_rejected() -> None:
    # 22 leaves produce 65 nodes, above MAX_AST_NODES.
    expression = balanced_sum(22)

    assert len(expression) <= MAX_EXPRESSION_LENGTH
    assert_invalid(expression, EvaluationReason.TOO_MANY_NODES)


def test_depth_at_the_limit_is_accepted() -> None:
    expression = "-" * (MAX_AST_DEPTH - 2) + "1"

    assert_valid(expression, 1)


def test_depth_above_the_limit_is_rejected() -> None:
    expression = "-" * (MAX_AST_DEPTH - 1) + "1"

    assert_invalid(expression, EvaluationReason.NESTED_TOO_DEEPLY)


def test_exponent_at_the_limit_is_accepted() -> None:
    assert_valid(f"2 ** {MAX_EXPONENT}", 2**MAX_EXPONENT)
    assert_valid(f"2 ** -{MAX_EXPONENT}", Fraction(1, 2**MAX_EXPONENT))


def test_exponent_above_the_limit_is_rejected_before_computation() -> None:
    assert_invalid(f"2 ** {MAX_EXPONENT + 1}", EvaluationReason.EXPONENT_TOO_LARGE)
    assert_invalid(f"2 ** -{MAX_EXPONENT + 1}", EvaluationReason.EXPONENT_TOO_LARGE)
    assert_invalid("10 ** 999999999", EvaluationReason.EXPONENT_TOO_LARGE)


def test_rational_size_above_the_limit_is_rejected() -> None:
    expression = f"(2 ** {MAX_EXPONENT}) ** {MAX_EXPONENT}"

    assert_invalid(expression, EvaluationReason.RESULT_TOO_LARGE)


def test_decimal_literal_above_the_rational_limit_is_rejected() -> None:
    # The exponent bound is checked before ``10 ** 4000`` is materialised.
    assert_invalid("1e4000", EvaluationReason.RESULT_TOO_LARGE)
    assert_invalid("1e999999999", EvaluationReason.RESULT_TOO_LARGE)


def test_rational_size_of_a_valid_result_is_bounded() -> None:
    result = assert_valid(f"2 ** {MAX_EXPONENT}", 2**MAX_EXPONENT)

    assert result.value is not None
    assert result.value.numerator.bit_length() <= MAX_RATIONAL_BITS
    assert result.value.denominator.bit_length() <= MAX_RATIONAL_BITS


# ---------------------------------------------------------------------------
# Result contract and input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, 42, 4.0, b"1", ["1"], object()])
def test_non_string_input_is_reported_not_raised(value: object) -> None:
    assert_invalid(value, EvaluationReason.NON_TEXT_EXPRESSION)


def test_invalid_result_does_not_carry_a_value() -> None:
    result = evaluate_expression("1 / 0")

    assert result.value is None
    assert not hasattr(result, "verdict")
    assert not hasattr(result, "evidence_status")


def test_result_is_frozen_and_slotted() -> None:
    result = evaluate_expression("1 + 1")

    with pytest.raises(AttributeError):
        result.value = Fraction(3)  # type: ignore[misc]
    assert not hasattr(result, "__dict__")


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (EvaluationStatus.VALID, EvaluationReason.EMPTY_EXPRESSION),
        (EvaluationStatus.VALID, EvaluationReason.DIVISION_BY_ZERO),
        (EvaluationStatus.INVALID, EvaluationReason.EVALUATED),
        (EvaluationStatus.INVALID, EvaluationReason.EVALUATED),
    ],
)
def test_invalid_status_reason_pairs_are_rejected(
    status: EvaluationStatus, reason: EvaluationReason
) -> None:
    with pytest.raises(ValidationError, match="is not valid for status"):
        EvaluationResult(
            status=status,
            reason=reason,
            value=Fraction(1) if status is EvaluationStatus.VALID else None,
        )


def test_plain_strings_are_not_accepted_as_status_or_reason() -> None:
    with pytest.raises(ValidationError, match="status must be an EvaluationStatus"):
        EvaluationResult(status="valid", reason=EvaluationReason.EVALUATED)

    with pytest.raises(ValidationError, match="reason must be an EvaluationReason"):
        EvaluationResult(status=EvaluationStatus.VALID, reason="evaluated")


@pytest.mark.parametrize("value", [None, 1, 1.0, "1/2", True])
def test_valid_results_require_an_exact_fraction(value: object) -> None:
    with pytest.raises(ValidationError, match="VALID requires an exact Fraction"):
        EvaluationResult(
            status=EvaluationStatus.VALID,
            reason=EvaluationReason.EVALUATED,
            value=value,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "reason",
    [item for item in EvaluationReason if item is not EvaluationReason.EVALUATED],
)
def test_invalid_results_must_not_carry_a_value(reason: EvaluationReason) -> None:
    with pytest.raises(ValidationError, match="only VALID"):
        EvaluationResult(
            status=EvaluationStatus.INVALID,
            reason=reason,
            value=Fraction(1),
        )


def test_raw_expression_is_not_stored_on_the_result() -> None:
    result = evaluate_expression("1 + 1")

    assert "1 + 1" not in repr(result)


# ---------------------------------------------------------------------------
# Module purity: no dynamic execution and no layer coupling
# ---------------------------------------------------------------------------


def test_module_contains_no_dynamic_execution_or_coupling() -> None:
    source = Path(arithmetic_module.__file__ or "").read_text(encoding="utf-8")

    for forbidden in (
        "VerificationVerdict",
        "ChallengeResult",
        "literal_eval(",
        "eval(",
        "exec(",
        "subprocess",
        "os.system",
        "neuroroute.providers",
        "neuroroute.controller",
        "neuroroute.execution",
    ):
        assert forbidden not in source
