"""Unit tests for code runner contracts (Phase 2.3, Step 5).

Fake runners in this file are explicitly simulated test fixtures. They do not
prove real execution safety and must never appear in production source.
"""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError
from inspect import iscoroutinefunction

import pytest

import neuroroute.challengers.code_runner as code_runner_module
from neuroroute.challengers.code_benchmarks import get_code_benchmark_by_id
from neuroroute.challengers.code_runner import (
    CodeRunResult,
    CodeRunStatus,
    CodeRunner,
    UnavailableRunner,
)
from neuroroute.errors import ValidationError


def test_unavailable_runner_returns_not_run() -> None:
    runner = UnavailableRunner()
    case = get_code_benchmark_by_id("code_add_v1")
    assert case is not None

    result = asyncio.run(runner.run(candidate="def add(a,b): return a+b", case=case))

    assert result.status is CodeRunStatus.NOT_RUN
    assert result.failing_case is None
    assert result.exit_status is None


def test_unavailable_runner_is_async() -> None:
    runner = UnavailableRunner()
    assert iscoroutinefunction(runner.run)


def test_code_run_result_is_frozen_and_validated() -> None:
    result = CodeRunResult(status=CodeRunStatus.FAILED, failing_case="t1", exit_status="failed")

    with pytest.raises(FrozenInstanceError):
        result.status = CodeRunStatus.PASSED  # type: ignore[misc]
    assert not hasattr(result, "__dict__")


@pytest.mark.parametrize(
    ("status", "failing_case"),
    [
        (CodeRunStatus.PASSED, "t1"),
        (CodeRunStatus.NOT_RUN, "t1"),
    ],
)
def test_invalid_failing_case_for_status(status: CodeRunStatus, failing_case: str) -> None:
    with pytest.raises(ValidationError):
        CodeRunResult(status=status, failing_case=failing_case)


@pytest.mark.parametrize("value", ["", "   ", 1])
def test_optional_text_fields_reject_empty_or_non_string(value: object) -> None:
    with pytest.raises(ValidationError):
        CodeRunResult(status=CodeRunStatus.FAILED, failing_case=value)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CodeRunResult(status=CodeRunStatus.ERROR, exit_status=value)  # type: ignore[arg-type]


class SimulatedFakeRunner:
    """Simulated test fixture only - not a real execution runner."""

    name = "fake_runner"
    version = "test-v1"

    def __init__(self, result: CodeRunResult) -> None:
        self._result = result
        self.calls: list[tuple[str, str]] = []

    async def run(self, *, candidate: str, case) -> CodeRunResult:  # type: ignore[no-untyped-def]
        self.calls.append((candidate, case.case_id))
        return self._result


def test_fake_runner_fixture_is_simulated_and_injectable() -> None:
    case = get_code_benchmark_by_id("code_add_v1")
    assert case is not None
    fake = SimulatedFakeRunner(CodeRunResult(status=CodeRunStatus.PASSED))

    result = asyncio.run(fake.run(candidate="def add(a,b): return a+b", case=case))

    assert result.status is CodeRunStatus.PASSED
    assert fake.calls == [("def add(a,b): return a+b", "code_add_v1")]


def test_unavailable_runner_has_no_execution_imports_or_calls() -> None:
    source = code_runner_module.__file__
    assert source is not None
    text = open(source, encoding="utf-8").read()

    for forbidden in (
        "subprocess",
        "os.system",
        "eval(",
        "exec(",
        "compile(",
        "__import__(",
        "importlib",
        "socket",
        "httpx",
        "requests",
        "FakeRunner",
        "SimulatedFakeRunner",
    ):
        assert forbidden not in text
