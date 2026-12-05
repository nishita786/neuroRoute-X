"""Unit tests for the static code benchmark registry (Phase 2.3, Step 5)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from neuroroute.challengers.code_benchmarks import (
    CODE_BENCHMARK_CASES,
    CODE_BENCHMARK_VERSION,
    CodeBenchmarkCase,
    CodeTestCase,
    get_code_benchmark_by_id,
)
from neuroroute.errors import ValidationError


def test_registry_is_versioned_immutable_and_non_empty() -> None:
    assert CODE_BENCHMARK_VERSION == "v1"
    assert isinstance(CODE_BENCHMARK_CASES, tuple)
    assert len(CODE_BENCHMARK_CASES) > 0
    with pytest.raises(TypeError):
        CODE_BENCHMARK_CASES[0] = CODE_BENCHMARK_CASES[0]  # type: ignore[index]


def test_case_is_frozen_and_slotted() -> None:
    case = CODE_BENCHMARK_CASES[0]

    with pytest.raises(FrozenInstanceError):
        case.case_id = "changed"  # type: ignore[misc]
    assert not hasattr(case, "__dict__")


def test_registry_has_unique_case_ids() -> None:
    ids = [case.case_id for case in CODE_BENCHMARK_CASES]
    assert len(ids) == len(set(ids))


def test_case_has_unique_test_ids() -> None:
    for case in CODE_BENCHMARK_CASES:
        ids = [test.test_id for test in case.test_cases]
        assert len(ids) == len(set(ids))


def test_lookup_by_id() -> None:
    case = get_code_benchmark_by_id("code_add_v1")

    assert case is not None
    assert case.function_name == "add"
    assert case.test_case_ids == ("add_pos", "add_neg", "add_zero")


@pytest.mark.parametrize("case_id", [None, "", "   ", "missing", 1])
def test_lookup_by_id_invalid_or_unknown_returns_none(case_id: object) -> None:
    assert get_code_benchmark_by_id(case_id) is None  # type: ignore[arg-type]


def test_test_case_rejects_non_json_compatible_values() -> None:
    with pytest.raises(ValidationError, match="unsupported value"):
        CodeTestCase("bad", (object(),), {}, 1)


def test_test_case_kwargs_must_have_string_keys() -> None:
    with pytest.raises(ValidationError, match="mapping keys must be strings"):
        CodeTestCase("bad", (), {1: "x"}, 1)  # type: ignore[dict-item]


def test_test_case_values_are_frozen() -> None:
    case = CodeTestCase("t1", ([1, 2],), {"k": [3]}, [4])

    assert isinstance(case.args[0], tuple)
    assert isinstance(case.kwargs, MappingProxyType)
    assert isinstance(case.kwargs["k"], tuple)
    assert isinstance(case.expected, tuple)
    with pytest.raises(TypeError):
        case.kwargs["k"] = [9]  # type: ignore[index]


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "case_id": "",
            "version": "v1",
            "description": "d",
            "function_name": "f",
            "test_cases": (CodeTestCase("t", (), {}, 1),),
            "comparison_rule": "exact",
        },
        {
            "case_id": "c",
            "version": "",
            "description": "d",
            "function_name": "f",
            "test_cases": (CodeTestCase("t", (), {}, 1),),
            "comparison_rule": "exact",
        },
        {
            "case_id": "c",
            "version": "v1",
            "description": "",
            "function_name": "f",
            "test_cases": (CodeTestCase("t", (), {}, 1),),
            "comparison_rule": "exact",
        },
        {
            "case_id": "c",
            "version": "v1",
            "description": "d",
            "function_name": "",
            "test_cases": (CodeTestCase("t", (), {}, 1),),
            "comparison_rule": "exact",
        },
        {
            "case_id": "c",
            "version": "v1",
            "description": "d",
            "function_name": "f",
            "test_cases": (),
            "comparison_rule": "exact",
        },
        {
            "case_id": "c",
            "version": "v1",
            "description": "d",
            "function_name": "f",
            "test_cases": (CodeTestCase("t", (), {}, 1),),
            "comparison_rule": "fuzzy",
        },
    ],
)
def test_benchmark_case_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CodeBenchmarkCase(**kwargs)  # type: ignore[arg-type]


def test_benchmark_rejects_duplicate_test_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate test_id"):
        CodeBenchmarkCase(
            case_id="c",
            version="v1",
            description="d",
            function_name="f",
            test_cases=(CodeTestCase("t", (), {}, 1), CodeTestCase("t", (), {}, 2)),
            comparison_rule="exact",
        )
