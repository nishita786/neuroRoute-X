"""Static, immutable math benchmark registry for Phase 2.3.

The registry maps normalized math queries to exact expected rational answers.
It is intentionally small and versioned: every case is authored in source, loaded
at import time, and never read from disk, the environment, the network, or a
model.

The registry is a verification input, not a grader. A benchmark hit only tells a
challenger what value is expected; the challenger must still extract and evaluate
the candidate answer before it may report a verdict.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping

from neuroroute.errors import ValidationError

MATH_BENCHMARK_VERSION = "v1"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _require_text(value: object, name: str) -> str:
    _require(isinstance(value, str), f"{name} must be a string")
    text = value.strip()
    _require(text != "", f"{name} must be a non-empty string")
    return text


def normalize_math_query(query: str) -> str:
    """Normalize a math query for exact registry lookup.

    Normalization is deliberately conservative: it removes formatting noise but
    never changes mathematical meaning.

    Rules:
    - Unicode NFKC normalization.
    - Collapse every Unicode whitespace sequence to one ASCII space.
    - Strip leading and trailing whitespace.
    - Do not lowercase.
    - Do not remove punctuation.
    - Do not rewrite arithmetic.
    - Do not map synonyms.
    """

    _require(isinstance(query, str), "query must be a string")
    normalized = unicodedata.normalize("NFKC", query)
    normalized = " ".join(normalized.split())
    _require(normalized != "", "query must be a non-empty string")
    return normalized


def _coerce_expected(value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int)):
        raise ValidationError("expected must be an exact Fraction or int, not a float/bool")
    if isinstance(value, float):
        # bool is already excluded; this guards against unexpected numeric types.
        raise ValidationError("expected must be an exact Fraction or int, not a float/bool")
    fraction = value if isinstance(value, Fraction) else Fraction(value, 1)
    _require(fraction.denominator != 0, "expected denominator must not be zero")
    return fraction


@dataclass(frozen=True, slots=True)
class MathBenchmarkCase:
    """One deterministic math benchmark case.

    ``expected`` is exact rational ground truth for this versioned case. It is
    stored as a :class:`fractions.Fraction` so comparisons are exact.
    """

    case_id: str
    version: str
    query: str
    expected: Fraction

    def __post_init__(self) -> None:
        case_id = _require_text(self.case_id, "case_id")
        version = _require_text(self.version, "version")
        query = _require_text(self.query, "query")
        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "expected", _coerce_expected(self.expected))

    @property
    def normalized_query(self) -> str:
        return normalize_math_query(self.query)


def _build_registry(
    cases: tuple[MathBenchmarkCase, ...],
) -> tuple[
    tuple[MathBenchmarkCase, ...],
    Mapping[str, MathBenchmarkCase],
    Mapping[str, MathBenchmarkCase],
]:
    by_id: dict[str, MathBenchmarkCase] = {}
    by_query: dict[str, MathBenchmarkCase] = {}
    for case in cases:
        _require(isinstance(case, MathBenchmarkCase), "registry entries must be MathBenchmarkCase")
        _require(case.case_id not in by_id, f"duplicate case_id: {case.case_id!r}")
        normalized = case.normalized_query
        _require(
            normalized not in by_query,
            f"duplicate normalized query: {normalized!r}",
        )
        by_id[case.case_id] = case
        by_query[normalized] = case
    return (
        tuple(cases),
        MappingProxyType(by_id),
        MappingProxyType(by_query),
    )


_MATH_CASES: tuple[MathBenchmarkCase, ...] = (
    MathBenchmarkCase(
        case_id="math_arith_v1_add_2_2",
        version=MATH_BENCHMARK_VERSION,
        query="What is 2 + 2?",
        expected=Fraction(4, 1),
    ),
    MathBenchmarkCase(
        case_id="math_arith_v1_mul_6_7",
        version=MATH_BENCHMARK_VERSION,
        query="What is 6 * 7?",
        expected=Fraction(42, 1),
    ),
    MathBenchmarkCase(
        case_id="math_arith_v1_div_1_3",
        version=MATH_BENCHMARK_VERSION,
        query="What is 1 / 3?",
        expected=Fraction(1, 3),
    ),
    MathBenchmarkCase(
        case_id="math_arith_v1_sub_5_8",
        version=MATH_BENCHMARK_VERSION,
        query="What is 5 - 8?",
        expected=Fraction(-3, 1),
    ),
    MathBenchmarkCase(
        case_id="math_arith_v1_pow_2_10",
        version=MATH_BENCHMARK_VERSION,
        query="What is 2 ** 10?",
        expected=Fraction(1024, 1),
    ),
    MathBenchmarkCase(
        case_id="math_arith_v1_decimal_add",
        version=MATH_BENCHMARK_VERSION,
        query="What is 0.1 + 0.2?",
        expected=Fraction(3, 10),
    ),
)

(
    MATH_BENCHMARK_CASES,
    _MATH_CASES_BY_ID,
    _MATH_CASES_BY_NORMALIZED_QUERY,
) = _build_registry(_MATH_CASES)


def get_math_benchmark_by_query(query: str) -> MathBenchmarkCase | None:
    """Return the benchmark case for an exact normalized query, or ``None``.

    Invalid query types/empty queries are treated as no match and return
    ``None``; callers map an unknown query to ``UNSUPPORTED_QUERY``.
    """

    if not isinstance(query, str):
        return None
    try:
        normalized = normalize_math_query(query)
    except ValidationError:
        return None
    return _MATH_CASES_BY_NORMALIZED_QUERY.get(normalized)


def get_math_benchmark_by_id(case_id: str) -> MathBenchmarkCase | None:
    """Return the benchmark case for an internal case ID, or ``None``."""

    if not isinstance(case_id, str) or case_id.strip() == "":
        return None
    return _MATH_CASES_BY_ID.get(case_id.strip())


__all__ = [
    "MATH_BENCHMARK_CASES",
    "MATH_BENCHMARK_VERSION",
    "MathBenchmarkCase",
    "get_math_benchmark_by_id",
    "get_math_benchmark_by_query",
    "normalize_math_query",
]
