"""Static, immutable code benchmark registry for Phase 2.3.

This registry is controlled source data. It is never read from disk at runtime,
never derived from candidate code, and never selected by model output. The
trusted ``case_id`` comes from :class:`~neuroroute.challengers.base.VerificationContext`.

Test cases are structured data (arguments and expected outputs), not executable
Python scripts. This module contains no code execution facilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from neuroroute.errors import ValidationError

CODE_BENCHMARK_VERSION = "v1"

_JSON_SCALAR_TYPES = (str, int, float, bool, type(None))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _require_text(value: object, name: str) -> str:
    _require(isinstance(value, str), f"{name} must be a string")
    text = value.strip()
    _require(text != "", f"{name} must be a non-empty string")
    return text


def _freeze_json_value(value: object, *, name: str, depth: int = 0) -> object:
    """Validate and freeze a JSON-compatible value.

    Mappings become read-only mappings with string keys; sequences become tuples.
    Floats must be finite. Arbitrary objects, sets, bytes, and non-string mapping
    keys are rejected.
    """

    _require(depth <= 16, f"{name} is nested too deeply")
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        _require(
            value == value and value not in (float("inf"), float("-inf")),
            f"{name} must be finite",
        )
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item, name=name, depth=depth + 1) for item in value)
    if isinstance(value, Mapping):
        frozen: dict[str, object] = {}
        for key, item in value.items():
            _require(isinstance(key, str), f"{name} mapping keys must be strings")
            frozen[key] = _freeze_json_value(item, name=name, depth=depth + 1)
        return MappingProxyType(frozen)
    raise ValidationError(f"{name} contains unsupported value of type {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class CodeTestCase:
    """One structured, data-only test case for a code benchmark."""

    test_id: str
    args: tuple[object, ...]
    kwargs: Mapping[str, object]
    expected: object

    def __post_init__(self) -> None:
        test_id = _require_text(self.test_id, "test_id")
        _require(isinstance(self.args, (list, tuple)), "args must be a list or tuple")
        args = tuple(_freeze_json_value(item, name="args") for item in self.args)
        kwargs_raw = _freeze_json_value(self.kwargs, name="kwargs")
        _require(isinstance(kwargs_raw, MappingProxyType), "kwargs must be a mapping")
        expected = _freeze_json_value(self.expected, name="expected")
        object.__setattr__(self, "test_id", test_id)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "kwargs", kwargs_raw)
        object.__setattr__(self, "expected", expected)


@dataclass(frozen=True, slots=True)
class CodeBenchmarkCase:
    """One deterministic code benchmark case.

    ``test_cases`` are structured inputs/expected outputs. They are data, never
    executable test scripts.
    """

    case_id: str
    version: str
    description: str
    function_name: str
    test_cases: tuple[CodeTestCase, ...]
    comparison_rule: str

    def __post_init__(self) -> None:
        case_id = _require_text(self.case_id, "case_id")
        version = _require_text(self.version, "version")
        description = _require_text(self.description, "description")
        function_name = _require_text(self.function_name, "function_name")
        comparison_rule = _require_text(self.comparison_rule, "comparison_rule")
        _require(
            comparison_rule == "exact",
            "comparison_rule must be 'exact' in this step",
        )
        _require(isinstance(self.test_cases, (list, tuple)), "test_cases must be a sequence")
        _require(len(self.test_cases) > 0, "test_cases must not be empty")
        frozen_cases: list[CodeTestCase] = []
        seen: set[str] = set()
        for case in self.test_cases:
            _require(isinstance(case, CodeTestCase), "test_cases must contain CodeTestCase values")
            _require(case.test_id not in seen, f"duplicate test_id: {case.test_id!r}")
            seen.add(case.test_id)
            frozen_cases.append(case)
        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "function_name", function_name)
        object.__setattr__(self, "comparison_rule", comparison_rule)
        object.__setattr__(self, "test_cases", tuple(frozen_cases))

    @property
    def test_case_ids(self) -> tuple[str, ...]:
        return tuple(case.test_id for case in self.test_cases)


def _build_registry(
    cases: tuple[CodeBenchmarkCase, ...],
) -> tuple[tuple[CodeBenchmarkCase, ...], Mapping[str, CodeBenchmarkCase]]:
    by_id: dict[str, CodeBenchmarkCase] = {}
    for case in cases:
        _require(isinstance(case, CodeBenchmarkCase), "registry entries must be CodeBenchmarkCase")
        _require(case.case_id not in by_id, f"duplicate case_id: {case.case_id!r}")
        by_id[case.case_id] = case
    return tuple(cases), MappingProxyType(by_id)


_CODE_CASES: tuple[CodeBenchmarkCase, ...] = (
    CodeBenchmarkCase(
        case_id="code_add_v1",
        version=CODE_BENCHMARK_VERSION,
        description="Return the sum of two integers.",
        function_name="add",
        test_cases=(
            CodeTestCase("add_pos", (2, 3), {}, 5),
            CodeTestCase("add_neg", (-1, 5), {}, 4),
            CodeTestCase("add_zero", (0, 0), {}, 0),
        ),
        comparison_rule="exact",
    ),
    CodeBenchmarkCase(
        case_id="code_is_even_v1",
        version=CODE_BENCHMARK_VERSION,
        description="Return True when an integer is even.",
        function_name="is_even",
        test_cases=(
            CodeTestCase("even", (4,), {}, True),
            CodeTestCase("odd", (7,), {}, False),
            CodeTestCase("zero", (0,), {}, True),
        ),
        comparison_rule="exact",
    ),
    CodeBenchmarkCase(
        case_id="code_reverse_string_v1",
        version=CODE_BENCHMARK_VERSION,
        description="Return the reverse of a string.",
        function_name="reverse_string",
        test_cases=(
            CodeTestCase("abc", ("abc",), {}, "cba"),
            CodeTestCase("empty", ("",), {}, ""),
            CodeTestCase("unicode", ("hé",), {}, "éh"),
        ),
        comparison_rule="exact",
    ),
)

CODE_BENCHMARK_CASES, _CODE_CASES_BY_ID = _build_registry(_CODE_CASES)


def get_code_benchmark_by_id(case_id: str) -> CodeBenchmarkCase | None:
    """Return the code benchmark case for a trusted case ID, or ``None``."""

    if not isinstance(case_id, str) or case_id.strip() == "":
        return None
    return _CODE_CASES_BY_ID.get(case_id.strip())


__all__ = [
    "CODE_BENCHMARK_CASES",
    "CODE_BENCHMARK_VERSION",
    "CodeBenchmarkCase",
    "CodeTestCase",
    "get_code_benchmark_by_id",
]
