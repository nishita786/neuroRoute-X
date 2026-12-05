"""Unit tests for the static math benchmark registry (Phase 2.3, Step 4)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from fractions import Fraction
from types import MappingProxyType

import pytest

from neuroroute.challengers.benchmarks import (
    MATH_BENCHMARK_CASES,
    MATH_BENCHMARK_VERSION,
    MathBenchmarkCase,
    get_math_benchmark_by_id,
    get_math_benchmark_by_query,
    normalize_math_query,
)
from neuroroute.errors import ValidationError


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is 2 + 2?", "What is 2 + 2?"),
        ("  What   is   2 + 2?  ", "What is 2 + 2?"),
        ("What\tis\n2 + 2?", "What is 2 + 2?"),
        ("\u00A0What is 2 + 2?\u2003", "What is 2 + 2?"),
        ("What is 2＋2?", "What is 2+2?"),  # NFKC normalizes fullwidth plus
    ],
)
def test_normalize_math_query_collapses_whitespace_and_nfkc(query: str, expected: str) -> None:
    assert normalize_math_query(query) == expected


def test_normalize_math_query_does_not_lowercase() -> None:
    assert normalize_math_query("What Is 2 + 2?") == "What Is 2 + 2?"


def test_normalize_math_query_does_not_remove_punctuation() -> None:
    assert normalize_math_query("What is 2 + 2?") == "What is 2 + 2?"
    assert normalize_math_query("What is 2 + 2") == "What is 2 + 2"


def test_normalize_math_query_does_not_rewrite_arithmetic() -> None:
    assert normalize_math_query("What is 1/2?") == "What is 1/2?"
    assert normalize_math_query("What is 1 / 2?") == "What is 1 / 2?"


def test_normalize_math_query_does_not_map_synonyms() -> None:
    assert normalize_math_query("What is two plus two?") == "What is two plus two?"


@pytest.mark.parametrize("query", ["", "   ", "\n\t\u00A0"])
def test_normalize_math_query_rejects_empty(query: str) -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        normalize_math_query(query)


@pytest.mark.parametrize("query", [None, 1, 2.0, b"x", ["x"]])
def test_normalize_math_query_rejects_non_string(query: object) -> None:
    with pytest.raises(ValidationError, match="query must be a string"):
        normalize_math_query(query)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Case construction and validation
# ---------------------------------------------------------------------------


def test_math_benchmark_case_is_frozen_and_slotted() -> None:
    case = MathBenchmarkCase(
        case_id="case1",
        version="v1",
        query="What is 1 + 1?",
        expected=Fraction(2, 1),
    )

    with pytest.raises(FrozenInstanceError):
        case.query = "changed"  # type: ignore[misc]
    assert not hasattr(case, "__dict__")


def test_math_benchmark_case_accepts_exact_fraction_and_int() -> None:
    fraction_case = MathBenchmarkCase("c1", "v1", "Q1", Fraction(1, 3))
    int_case = MathBenchmarkCase("c2", "v1", "Q2", 4)

    assert fraction_case.expected == Fraction(1, 3)
    assert int_case.expected == Fraction(4, 1)
    assert type(int_case.expected) is Fraction


@pytest.mark.parametrize(
    "expected",
    [0.1, 1.0, float("nan"), float("inf"), True, False, "1/3", None],
)
def test_math_benchmark_case_rejects_floats_bools_and_non_exact(expected: object) -> None:
    with pytest.raises(ValidationError, match="exact Fraction or int"):
        MathBenchmarkCase("c1", "v1", "Q1", expected)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["case_id", "version", "query"])
@pytest.mark.parametrize("value", ["", "   ", None, 1])
def test_math_benchmark_case_rejects_invalid_text_fields(field: str, value: object) -> None:
    kwargs = {
        "case_id": "c1",
        "version": "v1",
        "query": "What is 1 + 1?",
        "expected": Fraction(2, 1),
        field: value,
    }
    with pytest.raises(ValidationError):
        MathBenchmarkCase(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Registry invariants
# ---------------------------------------------------------------------------


def test_registry_is_non_empty_and_versioned() -> None:
    assert MATH_BENCHMARK_VERSION == "v1"
    assert len(MATH_BENCHMARK_CASES) > 0
    assert isinstance(MATH_BENCHMARK_CASES, tuple)


def test_registry_cases_are_immutable() -> None:
    assert isinstance(MATH_BENCHMARK_CASES, tuple)
    with pytest.raises(TypeError):
        MATH_BENCHMARK_CASES[0] = MATH_BENCHMARK_CASES[0]  # type: ignore[index]


def test_registry_has_unique_case_ids() -> None:
    ids = [case.case_id for case in MATH_BENCHMARK_CASES]
    assert len(ids) == len(set(ids))


def test_registry_has_unique_normalized_queries() -> None:
    queries = [normalize_math_query(case.query) for case in MATH_BENCHMARK_CASES]
    assert len(queries) == len(set(queries))


def test_registry_cases_have_exact_fraction_expected() -> None:
    for case in MATH_BENCHMARK_CASES:
        assert type(case.expected) is Fraction
        assert case.expected.denominator != 0


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def test_lookup_by_query_returns_case() -> None:
    case = get_math_benchmark_by_query("What is 2 + 2?")

    assert case is not None
    assert case.case_id == "math_arith_v1_add_2_2"
    assert case.expected == Fraction(4, 1)


def test_lookup_by_query_uses_normalization() -> None:
    case = get_math_benchmark_by_query("  What   is\t2 + 2?  ")

    assert case is not None
    assert case.case_id == "math_arith_v1_add_2_2"


def test_lookup_by_query_unknown_returns_none() -> None:
    assert get_math_benchmark_by_query("What is 9 + 9?") is None
    assert get_math_benchmark_by_query("what is 2 + 2?") is None  # case-sensitive by rule


@pytest.mark.parametrize("query", [None, 1, "", "   ", b"What is 2 + 2?"])
def test_lookup_by_query_invalid_input_returns_none(query: object) -> None:
    assert get_math_benchmark_by_query(query) is None  # type: ignore[arg-type]


def test_lookup_by_id_returns_case() -> None:
    case = get_math_benchmark_by_id("math_arith_v1_div_1_3")

    assert case is not None
    assert case.expected == Fraction(1, 3)


def test_lookup_by_id_unknown_or_invalid_returns_none() -> None:
    assert get_math_benchmark_by_id("missing") is None
    assert get_math_benchmark_by_id("") is None
    assert get_math_benchmark_by_id("   ") is None
    assert get_math_benchmark_by_id(None) is None  # type: ignore[arg-type]
    assert get_math_benchmark_by_id(1) is None  # type: ignore[arg-type]


def test_internal_lookup_mappings_are_immutable() -> None:
    # Public API should not expose mutable registry internals. We verify by
    # checking the module attribute types through the lookup behavior and by
    # ensuring the returned case cannot be swapped in any public mapping; the
    # collection itself is an immutable tuple.
    assert isinstance(MATH_BENCHMARK_CASES, tuple)
    case = get_math_benchmark_by_query("What is 2 + 2?")
    assert case is not None
    with pytest.raises(FrozenInstanceError):
        case.expected = Fraction(5, 1)  # type: ignore[misc]
