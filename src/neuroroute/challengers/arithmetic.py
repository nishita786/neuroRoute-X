"""Exact, bounded evaluation of one arithmetic expression.

This module turns a candidate expression produced by
:mod:`neuroroute.challengers.extraction` into an exact rational value. It is the
second half of the arithmetic checker: extraction decides *where* an answer is
stated, and this module decides *what that expression evaluates to*. It does not
extract answers from prose, and it does not decide whether the value answers the
original question. A valid evaluation is arithmetic evidence only.

Safety model:

- the expression is parsed with :func:`ast.parse` in ``eval`` mode, then the
  syntax tree is walked explicitly;
- only integer and finite decimal literals, unary ``+``/``-``, and binary ``+``,
  ``-``, ``*``, ``/``, ``//``, ``%`` and ``**`` are accepted;
- names, calls, attributes, indexing, strings, booleans, collections,
  comparisons, assignments, lambdas, comprehensions and every other node are
  rejected;
- ``eval``, ``exec`` and ``ast.literal_eval`` are never called, and candidate
  code is never imported or executed;
- values are :class:`fractions.Fraction` throughout. Nothing is converted to
  ``float``, so there is no rounding step and no silent loss of precision.

Decimal literals are read from their source text and converted to a
:class:`fractions.Fraction` directly, never through a binary float. ``0.1 + 0.2``
is therefore exactly ``3/10``, and ``1e-3`` is exactly ``1/1000``. A literal is
still subject to the rational-size bound below, so a value such as ``1e4000``
is refused rather than materialised.

Resource limits are deliberately small, fixed constants so they can be tested:

- :data:`MAX_EXPRESSION_LENGTH` characters;
- :data:`MAX_AST_NODES` syntax-tree nodes;
- :data:`MAX_AST_DEPTH` levels;
- :data:`MAX_EXPONENT` for the absolute value of an integer exponent;
- :data:`MAX_RATIONAL_BITS` for the numerator and denominator bit length of any
  literal, operand or intermediate result.

The exponent bound is checked before a power is computed, and the rational-size
bound is checked before and after each operation, so an expression is rejected
instead of allocating an unbounded integer. Exceeding a limit is an ``INVALID``
result with a specific reason; it is never a crash and never a guess.

Exponentiation accepts integer exponents only. A negative exponent is evaluated
as the reciprocal of the positive power and is rejected when the base is zero.
``0 ** 0`` follows Python and evaluates to ``1``.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Mapping

from neuroroute.errors import ValidationError

MAX_EXPRESSION_LENGTH = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 32
MAX_EXPONENT = 64
MAX_RATIONAL_BITS = 4096

# A decimal exponent beyond this cannot possibly fit the rational-size bound,
# so it is refused before ``10 ** exponent`` is materialised.
_MAX_DECIMAL_EXPONENT = MAX_RATIONAL_BITS

_DECIMAL_RE = re.compile(
    r"^(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$"
)

_ALLOWED_NODES: frozenset[type[ast.AST]] = frozenset(
    {
        ast.Expression,
        ast.Constant,
        ast.UnaryOp,
        ast.UAdd,
        ast.USub,
        ast.BinOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
    }
)


class EvaluationStatus(StrEnum):
    """Whether one expression produced an exact value.

    ``VALID`` means only "the expression is well formed and was evaluated
    exactly". It says nothing about whether the value is the right answer to the
    original question; that comparison is a later checker step.
    """

    VALID = "valid"
    INVALID = "invalid"


class EvaluationReason(StrEnum):
    """Stable machine-readable reason for an :class:`EvaluationStatus`.

    The resource reasons are distinct so a caller can tell a malformed
    expression from one that was refused for size. Every reason belongs to
    exactly one status, enforced by :class:`EvaluationResult`.
    """

    EVALUATED = "evaluated"

    EMPTY_EXPRESSION = "empty_expression"
    NON_TEXT_EXPRESSION = "non_text_expression"
    EXPRESSION_TOO_LONG = "expression_too_long"
    EXPRESSION_TOO_COMPLEX = "expression_too_complex"
    SYNTAX_ERROR = "syntax_error"
    UNSUPPORTED_NODE = "unsupported_node"
    UNSUPPORTED_LITERAL = "unsupported_literal"
    DIVISION_BY_ZERO = "division_by_zero"
    NON_INTEGER_EXPONENT = "non_integer_exponent"
    EXPONENT_TOO_LARGE = "exponent_too_large"
    TOO_MANY_NODES = "too_many_nodes"
    NESTED_TOO_DEEPLY = "nested_too_deeply"
    RESULT_TOO_LARGE = "result_too_large"


_REASON_STATUS: Mapping[EvaluationReason, EvaluationStatus] = {
    EvaluationReason.EVALUATED: EvaluationStatus.VALID,
    EvaluationReason.EMPTY_EXPRESSION: EvaluationStatus.INVALID,
    EvaluationReason.NON_TEXT_EXPRESSION: EvaluationStatus.INVALID,
    EvaluationReason.EXPRESSION_TOO_LONG: EvaluationStatus.INVALID,
    EvaluationReason.EXPRESSION_TOO_COMPLEX: EvaluationStatus.INVALID,
    EvaluationReason.SYNTAX_ERROR: EvaluationStatus.INVALID,
    EvaluationReason.UNSUPPORTED_NODE: EvaluationStatus.INVALID,
    EvaluationReason.UNSUPPORTED_LITERAL: EvaluationStatus.INVALID,
    EvaluationReason.DIVISION_BY_ZERO: EvaluationStatus.INVALID,
    EvaluationReason.NON_INTEGER_EXPONENT: EvaluationStatus.INVALID,
    EvaluationReason.EXPONENT_TOO_LARGE: EvaluationStatus.INVALID,
    EvaluationReason.TOO_MANY_NODES: EvaluationStatus.INVALID,
    EvaluationReason.NESTED_TOO_DEEPLY: EvaluationStatus.INVALID,
    EvaluationReason.RESULT_TOO_LARGE: EvaluationStatus.INVALID,
}


class _Rejected(Exception):
    """Internal control flow: an expression was refused for a known reason."""

    def __init__(self, reason: EvaluationReason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _invalid(reason: EvaluationReason) -> EvaluationResult:
    return EvaluationResult(status=EvaluationStatus.INVALID, reason=reason)


def _size_ok(value: Fraction) -> bool:
    return (
        value.numerator.bit_length() <= MAX_RATIONAL_BITS
        and value.denominator.bit_length() <= MAX_RATIONAL_BITS
    )


def _guard_size(value: Fraction) -> Fraction:
    if not _size_ok(value):
        raise _Rejected(EvaluationReason.RESULT_TOO_LARGE)
    return value


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Structured outcome of :func:`evaluate_expression`.

    ``value`` is an exact :class:`fractions.Fraction` and is populated only for
    ``VALID``. An ``INVALID`` result carries no value, so a caller cannot
    accidentally use the output of a refused expression.
    """

    status: EvaluationStatus
    reason: EvaluationReason
    value: Fraction | None = None

    def __post_init__(self) -> None:
        _require(
            isinstance(self.status, EvaluationStatus),
            "status must be an EvaluationStatus",
        )
        _require(
            isinstance(self.reason, EvaluationReason),
            "reason must be an EvaluationReason",
        )
        _require(
            _REASON_STATUS[self.reason] is self.status,
            f"reason {self.reason.value!r} is not valid for status {self.status.value!r}",
        )
        if self.status is EvaluationStatus.VALID:
            _require(
                isinstance(self.value, Fraction),
                "VALID requires an exact Fraction value",
            )
        else:
            _require(self.value is None, "only VALID results carry a value")


def _check_node_count(tree: ast.Expression) -> None:
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise _Rejected(EvaluationReason.TOO_MANY_NODES)


def _check_depth(node: ast.AST, depth: int) -> None:
    if depth > MAX_AST_DEPTH:
        raise _Rejected(EvaluationReason.NESTED_TOO_DEEPLY)
    for child in ast.iter_child_nodes(node):
        _check_depth(child, depth + 1)


def _check_nodes(tree: ast.Expression) -> None:
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_NODES:
            raise _Rejected(EvaluationReason.UNSUPPORTED_NODE)


def _decimal_literal(segment: str) -> Fraction:
    """Convert a decimal literal's source text to an exact Fraction.

    This never consults a float. The exponent is bounded before ``10 ** n`` is
    built, so a hostile literal such as ``1e999999999`` is refused cheaply.
    """

    text = segment.replace("_", "")
    match = _DECIMAL_RE.fullmatch(text)
    if match is None:
        raise _Rejected(EvaluationReason.UNSUPPORTED_LITERAL)

    int_part, frac_part, bare_frac, exponent_part = match.groups()
    fraction_digits = frac_part if frac_part is not None else (bare_frac or "")
    coefficient = int((int_part or "") + fraction_digits)
    exponent = int(exponent_part or "0") - len(fraction_digits)

    if coefficient == 0:
        return Fraction(0)
    while coefficient % 10 == 0:
        coefficient //= 10
        exponent += 1
    if abs(exponent) > _MAX_DECIMAL_EXPONENT:
        raise _Rejected(EvaluationReason.RESULT_TOO_LARGE)

    if exponent >= 0:
        value = Fraction(coefficient * 10**exponent)
    else:
        value = Fraction(coefficient, 10 ** (-exponent))
    return _guard_size(value)


def _constant(node: ast.Constant, source: str) -> Fraction:
    value = node.value
    if isinstance(value, bool):
        # Checked before int: bool is a subclass of int, but a boolean is not an
        # arithmetic literal and must never be silently read as 0 or 1.
        raise _Rejected(EvaluationReason.UNSUPPORTED_LITERAL)
    if isinstance(value, int):
        if abs(value).bit_length() > MAX_RATIONAL_BITS:
            raise _Rejected(EvaluationReason.RESULT_TOO_LARGE)
        return Fraction(value)
    if isinstance(value, float):
        segment = ast.get_source_segment(source, node)
        if segment is None:
            raise _Rejected(EvaluationReason.UNSUPPORTED_LITERAL)
        return _decimal_literal(segment)
    raise _Rejected(EvaluationReason.UNSUPPORTED_LITERAL)


def _binary_operation(operator: ast.operator, left: Fraction, right: Fraction) -> Fraction:
    if isinstance(operator, ast.Add):
        return _guard_size(left + right)
    if isinstance(operator, ast.Sub):
        return _guard_size(left - right)
    if isinstance(operator, ast.Mult):
        return _guard_size(left * right)
    if isinstance(operator, ast.Div):
        if right == 0:
            raise _Rejected(EvaluationReason.DIVISION_BY_ZERO)
        return _guard_size(left / right)
    if isinstance(operator, ast.FloorDiv):
        if right == 0:
            raise _Rejected(EvaluationReason.DIVISION_BY_ZERO)
        return _guard_size(Fraction(left // right))
    if isinstance(operator, ast.Mod):
        if right == 0:
            raise _Rejected(EvaluationReason.DIVISION_BY_ZERO)
        return _guard_size(Fraction(left % right))
    if isinstance(operator, ast.Pow):
        return _power(left, right)
    raise _Rejected(EvaluationReason.UNSUPPORTED_NODE)


def _power(base: Fraction, exponent: Fraction) -> Fraction:
    _guard_size(base)
    if exponent.denominator != 1:
        # A rational exponent needs a root, which is generally irrational and
        # would require an approximate value. Exact arithmetic stops here.
        raise _Rejected(EvaluationReason.NON_INTEGER_EXPONENT)
    power = exponent.numerator
    if abs(power) > MAX_EXPONENT:
        raise _Rejected(EvaluationReason.EXPONENT_TOO_LARGE)
    if power == 0:
        return Fraction(1)
    if base == 0 and power < 0:
        raise _Rejected(EvaluationReason.DIVISION_BY_ZERO)
    magnitude = abs(power)
    result = base**magnitude
    if power < 0:
        result = Fraction(1) / result
    return _guard_size(result)


def _evaluate(node: ast.AST, source: str) -> Fraction:
    if isinstance(node, ast.Constant):
        return _constant(node, source)
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, source)
        if isinstance(node.op, ast.UAdd):
            return _guard_size(operand)
        if isinstance(node.op, ast.USub):
            return _guard_size(-operand)
        raise _Rejected(EvaluationReason.UNSUPPORTED_NODE)
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, source)
        right = _evaluate(node.right, source)
        return _binary_operation(node.op, left, right)
    raise _Rejected(EvaluationReason.UNSUPPORTED_NODE)


def evaluate_expression(expression: str) -> EvaluationResult:
    """Evaluate one arithmetic ``expression`` exactly.

    Accepts a plain string. Any other input yields ``INVALID`` with
    ``NON_TEXT_EXPRESSION``; malformed expressions yield ``INVALID`` with a
    specific reason. This function does not raise for bad expressions because a
    bad expression is data, not a programmer error.

    A ``VALID`` result carries the exact value and never implies that the value
    is a correct answer to the original question.
    """

    if not isinstance(expression, str):
        return _invalid(EvaluationReason.NON_TEXT_EXPRESSION)

    stripped = expression.strip()
    if not stripped:
        return _invalid(EvaluationReason.EMPTY_EXPRESSION)
    if len(stripped) > MAX_EXPRESSION_LENGTH:
        return _invalid(EvaluationReason.EXPRESSION_TOO_LONG)

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError:
        return _invalid(EvaluationReason.SYNTAX_ERROR)
    except ValueError:
        # For example a source string containing a null byte.
        return _invalid(EvaluationReason.SYNTAX_ERROR)
    except RecursionError:
        return _invalid(EvaluationReason.NESTED_TOO_DEEPLY)
    except MemoryError:
        return _invalid(EvaluationReason.EXPRESSION_TOO_COMPLEX)

    try:
        _check_node_count(tree)
        _check_depth(tree, 1)
        _check_nodes(tree)
        value = _evaluate(tree.body, stripped)
    except _Rejected as rejected:
        return _invalid(rejected.reason)

    return EvaluationResult(
        status=EvaluationStatus.VALID,
        reason=EvaluationReason.EVALUATED,
        value=value,
    )


__all__ = [
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "MAX_EXPONENT",
    "MAX_EXPRESSION_LENGTH",
    "MAX_RATIONAL_BITS",
    "EvaluationReason",
    "EvaluationResult",
    "EvaluationStatus",
    "evaluate_expression",
]
