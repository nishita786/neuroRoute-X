"""Code runner contracts for Phase 2.3.

The shipped runner is :class:`UnavailableRunner`. It never executes candidate
code. Fake runners may exist only in unit tests as explicitly simulated fixtures
and must not be used as proof of real execution safety.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from neuroroute.challengers.code_benchmarks import CodeBenchmarkCase
from neuroroute.errors import ValidationError


class CodeRunStatus(StrEnum):
    NOT_RUN = "not_run"
    PASSED = "passed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    ERROR = "error"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    _require(isinstance(value, str), f"{name} must be a string or None")
    text = value.strip()
    _require(text != "", f"{name} must not be empty when present")
    return text


@dataclass(frozen=True, slots=True)
class CodeRunResult:
    """Structured, data-only result from a code runner.

    Raw stdout/stderr, tracebacks, candidate code, and arbitrary runner messages
    are intentionally not representable here.
    """

    status: CodeRunStatus
    failing_case: str | None = None
    exit_status: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.status, CodeRunStatus), "status must be a CodeRunStatus")
        failing_case = _optional_text(self.failing_case, "failing_case")
        exit_status = _optional_text(self.exit_status, "exit_status")
        object.__setattr__(self, "failing_case", failing_case)
        object.__setattr__(self, "exit_status", exit_status)

        if self.status is CodeRunStatus.PASSED:
            _require(self.failing_case is None, "PASSED result must not include failing_case")
        if self.status is CodeRunStatus.NOT_RUN:
            _require(self.failing_case is None, "NOT_RUN result must not include failing_case")


@runtime_checkable
class CodeRunner(Protocol):
    """Injectable runner contract. Shipped implementation must be unavailable."""

    name: str
    version: str

    async def run(self, *, candidate: str, case: CodeBenchmarkCase) -> CodeRunResult:
        ...


class UnavailableRunner:
    """The only shipped runner. It never executes candidate code."""

    name = "unavailable"
    version = "v1"

    async def run(self, *, candidate: str, case: CodeBenchmarkCase) -> CodeRunResult:
        # Candidate and case are intentionally ignored. No execution, no import,
        # no process, no filesystem, no network.
        return CodeRunResult(status=CodeRunStatus.NOT_RUN)


__all__ = [
    "CodeRunResult",
    "CodeRunStatus",
    "CodeRunner",
    "UnavailableRunner",
]
