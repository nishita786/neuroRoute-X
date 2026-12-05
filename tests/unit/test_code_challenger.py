"""Unit tests for CodeChallenger (Phase 2.3, Step 5).

All tests are offline. Fake runners here are explicitly simulated test fixtures;
they do not prove real execution safety. The shipped default runner is
UnavailableRunner, which must never execute candidate code.
"""

from __future__ import annotations

import asyncio
from inspect import iscoroutinefunction

import pytest

import neuroroute.challengers.code as code_module
import neuroroute.challengers.code_benchmarks as code_benchmarks_module
import neuroroute.challengers.code_extraction as code_extraction_module
import neuroroute.challengers.code_runner as code_runner_module
from neuroroute.challengers.base import (
    DETAIL_ALLOWLIST,
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.code import CodeChallenger
from neuroroute.challengers.code_benchmarks import get_code_benchmark_by_id
from neuroroute.challengers.code_runner import CodeRunResult, CodeRunStatus
from neuroroute.domain.enums import AnswerStage, EvidenceStatus, FinishReason, ModelTier, TaskType
from neuroroute.domain.models import Answer, ModelRef
from neuroroute.errors import ValidationError


def make_answer(text: str) -> Answer:
    return Answer(
        text=text,
        model=ModelRef(name="mock-base-1", tier=ModelTier.BASE),
        stage=AnswerStage.INITIAL,
    )


def code_context(
    case_id: str = "code_add_v1", finish_reason: FinishReason | None = None
) -> VerificationContext:
    return VerificationContext(
        query="Write add(a, b)",
        task_type=TaskType.CODE,
        case_id=case_id,
        finish_reason=finish_reason,
    )


class SimulatedFakeRunner:
    """Simulated test fixture only - not a real execution runner."""

    name = "fake_runner"
    version = "test-v1"

    def __init__(self, result: CodeRunResult) -> None:
        self._result = result
        self.calls: list[dict[str, str]] = []

    async def run(self, *, candidate: str, case) -> CodeRunResult:  # type: ignore[no-untyped-def]
        self.calls.append({"candidate": candidate, "case_id": case.case_id})
        return self._result


def run_verify(
    challenger: CodeChallenger, answer: Answer, context: VerificationContext
) -> ChallengeResult:
    return asyncio.run(challenger.verify(answer, context))


def _assert_latency(result: ChallengeResult) -> None:
    assert isinstance(result.latency_ms, int)
    assert not isinstance(result.latency_ms, bool)
    assert result.latency_ms >= 0


# ---------------------------------------------------------------------------
# Protocol / context
# ---------------------------------------------------------------------------


def test_applies_only_to_code() -> None:
    challenger = CodeChallenger()

    assert challenger.applies_to(TaskType.CODE) is True
    assert challenger.applies_to(TaskType.MATH) is False


def test_verify_is_async() -> None:
    challenger = CodeChallenger()
    assert iscoroutinefunction(challenger.verify)


def test_verify_rejects_non_code_context() -> None:
    challenger = CodeChallenger()
    math_ctx = VerificationContext(query="2+2", task_type=TaskType.MATH)

    with pytest.raises(ValidationError, match="CODE context"):
        run_verify(challenger, make_answer("```python\nx=1\n```"), math_ctx)


def test_verify_rejects_invalid_context_type() -> None:
    challenger = CodeChallenger()

    with pytest.raises(ValidationError, match="VerificationContext"):
        run_verify(
            challenger,
            make_answer("```python\nx=1\n```"),
            object(),  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Finish reason precedence
# ---------------------------------------------------------------------------


def test_length_returns_truncated_before_lookup_or_runner() -> None:
    fake = SimulatedFakeRunner(CodeRunResult(status=CodeRunStatus.PASSED))
    challenger = CodeChallenger(runner=fake)

    result = run_verify(
        challenger,
        make_answer("```python\ndef add(a,b): return a+b\n```"),
        code_context(case_id="missing_case", finish_reason=FinishReason.LENGTH),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.TRUNCATED_ANSWER
    assert result.score is None
    assert result.detail["case_id"] == "missing_case"
    assert result.detail["output_truncated"] is True
    assert fake.calls == []
    _assert_latency(result)


def test_error_returns_unsupported_before_lookup_or_runner() -> None:
    fake = SimulatedFakeRunner(CodeRunResult(status=CodeRunStatus.PASSED))
    challenger = CodeChallenger(runner=fake)

    result = run_verify(
        challenger,
        make_answer("```python\ndef add(a,b): return a+b\n```"),
        code_context(case_id="missing_case", finish_reason=FinishReason.ERROR),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.UNSUPPORTED_ANSWER
    assert result.detail["case_id"] == "missing_case"
    assert fake.calls == []
    _assert_latency(result)


# ---------------------------------------------------------------------------
# Benchmark lookup
# ---------------------------------------------------------------------------


def test_unknown_case_returns_inconclusive() -> None:
    challenger = CodeChallenger()

    result = run_verify(
        challenger, make_answer("```python\nx=1\n```"), code_context("unknown_case")
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.UNKNOWN_CASE
    assert result.score is None
    assert result.detail["case_id"] == "unknown_case"
    _assert_latency(result)


# ---------------------------------------------------------------------------
# Extraction mappings
# ---------------------------------------------------------------------------


def test_no_code_candidate_maps_to_no_answer_extracted() -> None:
    challenger = CodeChallenger()

    result = run_verify(challenger, make_answer("I would write a function."), code_context())

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.NO_ANSWER_EXTRACTED
    assert result.detail["case_id"] == "code_add_v1"
    assert result.detail["candidates_considered"] == 0
    _assert_latency(result)


def test_empty_code_block_maps_to_no_answer_extracted() -> None:
    challenger = CodeChallenger()

    result = run_verify(
        challenger, make_answer("```python\n\n```"), code_context()
    )

    assert result.reason is VerificationReason.NO_ANSWER_EXTRACTED


def test_multiple_code_blocks_map_to_unsupported_answer() -> None:
    challenger = CodeChallenger()

    result = run_verify(
        challenger,
        make_answer("```python\nx=1\n```\n```python\ny=2\n```"),
        code_context(),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.UNSUPPORTED_ANSWER
    assert result.detail["candidates_considered"] == 2
    _assert_latency(result)


def test_malformed_fence_maps_to_unsupported_answer() -> None:
    challenger = CodeChallenger()

    result = run_verify(
        challenger, make_answer("```python\ndef add(a,b): return a+b"), code_context()
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.UNSUPPORTED_ANSWER
    _assert_latency(result)


# ---------------------------------------------------------------------------
# Runner mappings
# ---------------------------------------------------------------------------


def test_default_runner_is_unavailable_and_never_verifies() -> None:
    challenger = CodeChallenger()

    result = run_verify(
        challenger,
        make_answer("```python\ndef add(a,b): return a+b\n```"),
        code_context(),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.EXECUTION_NOT_ENABLED
    assert result.evidence_status is EvidenceStatus.UNAVAILABLE
    assert result.is_execution_unavailable is True
    assert result.score is None
    _assert_latency(result)


@pytest.mark.parametrize(
    ("status", "verdict", "reason", "evidence", "score"),
    [
        (
            CodeRunStatus.NOT_RUN,
            VerificationVerdict.INCONCLUSIVE,
            VerificationReason.EXECUTION_NOT_ENABLED,
            EvidenceStatus.UNAVAILABLE,
            None,
        ),
        (
            CodeRunStatus.TIMEOUT,
            VerificationVerdict.INCONCLUSIVE,
            VerificationReason.TIMEOUT,
            EvidenceStatus.UNAVAILABLE,
            None,
        ),
        (
            CodeRunStatus.ERROR,
            VerificationVerdict.INCONCLUSIVE,
            VerificationReason.RUNNER_ERROR,
            EvidenceStatus.UNAVAILABLE,
            None,
        ),
        (
            CodeRunStatus.PASSED,
            VerificationVerdict.VERIFIED,
            VerificationReason.TESTS_PASSED,
            EvidenceStatus.PASS,
            1.0,
        ),
        (
            CodeRunStatus.FAILED,
            VerificationVerdict.CONTRADICTED,
            VerificationReason.TESTS_FAILED,
            EvidenceStatus.FAIL,
            0.0,
        ),
    ],
)
def test_runner_status_mapping(
    status: CodeRunStatus,
    verdict: VerificationVerdict,
    reason: VerificationReason,
    evidence: EvidenceStatus,
    score: float | None,
) -> None:
    # Simulated fake runner fixture - not real execution.
    fake = SimulatedFakeRunner(CodeRunResult(status=status))
    challenger = CodeChallenger(runner=fake)

    result = run_verify(
        challenger,
        make_answer("```python\ndef add(a,b): return a+b\n```"),
        code_context(),
    )

    assert result.verdict is verdict
    assert result.reason is reason
    assert result.evidence_status is evidence
    assert result.score == score
    assert result.reason is not VerificationReason.CANDIDATE_INVALID
    _assert_latency(result)


def test_failed_runner_failing_case_is_included_when_valid() -> None:
    fake = SimulatedFakeRunner(CodeRunResult(status=CodeRunStatus.FAILED, failing_case="add_neg"))
    challenger = CodeChallenger(runner=fake)

    result = run_verify(
        challenger,
        make_answer("```python\ndef add(a,b): return a+b\n```"),
        code_context(),
    )

    assert result.reason is VerificationReason.TESTS_FAILED
    assert result.detail["failing_case"] == "add_neg"


def test_invalid_runner_failing_case_is_not_copied() -> None:
    fake = SimulatedFakeRunner(
        CodeRunResult(status=CodeRunStatus.FAILED, failing_case="not_in_registry")
    )
    challenger = CodeChallenger(runner=fake)

    result = run_verify(
        challenger,
        make_answer("```python\ndef add(a,b): return a+b\n```"),
        code_context(),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.RUNNER_ERROR
    assert "failing_case" not in result.detail
    assert "not_in_registry" not in repr(result.detail)


def test_safe_exit_status_is_allowlisted_and_unsafe_is_dropped() -> None:
    safe = SimulatedFakeRunner(CodeRunResult(status=CodeRunStatus.ERROR, exit_status="timeout"))
    unsafe = SimulatedFakeRunner(
        CodeRunResult(status=CodeRunStatus.ERROR, exit_status="bad status with spaces")
    )

    safe_result = run_verify(
        CodeChallenger(runner=safe), make_answer("```python\nx=1\n```"), code_context()
    )
    unsafe_result = run_verify(
        CodeChallenger(runner=unsafe), make_answer("```python\nx=1\n```"), code_context()
    )

    assert safe_result.detail.get("exit_status") == "timeout"
    assert "exit_status" not in unsafe_result.detail
    assert "bad status with spaces" not in repr(unsafe_result.detail)


class RaisingRunner:
    """Simulated test fixture only - raises to test challenger exception handling."""

    name = "raising_runner"
    version = "test-v1"

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    async def run(self, *, candidate: str, case) -> CodeRunResult:  # type: ignore[no-untyped-def]
        raise self.exc


def test_runner_exception_maps_to_runner_error_without_leak() -> None:
    challenger = CodeChallenger(runner=RaisingRunner(RuntimeError("secret-traceback-marker")))

    result = run_verify(
        challenger,
        make_answer("```python\ndef add(a,b): return a+b\n```"),
        code_context(),
    )

    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.reason is VerificationReason.RUNNER_ERROR
    assert result.evidence_status is EvidenceStatus.UNAVAILABLE
    assert set(result.detail.keys()).issubset(DETAIL_ALLOWLIST)
    assert "secret-traceback-marker" not in repr(result)
    assert "secret-traceback-marker" not in repr(result.detail)
    _assert_latency(result)


def test_runner_cancellation_propagates() -> None:
    challenger = CodeChallenger(runner=RaisingRunner(asyncio.CancelledError()))

    with pytest.raises(asyncio.CancelledError):
        run_verify(
            challenger,
            make_answer("```python\ndef add(a,b): return a+b\n```"),
            code_context(),
        )


# ---------------------------------------------------------------------------
# Benchmark identity / privacy
# ---------------------------------------------------------------------------


def test_benchmark_identity_comes_from_context_not_candidate() -> None:
    case = get_code_benchmark_by_id("code_add_v1")
    assert case is not None
    fake = SimulatedFakeRunner(CodeRunResult(status=CodeRunStatus.NOT_RUN))
    challenger = CodeChallenger(runner=fake)
    answer = make_answer("```python\n# code_is_even_v1\ndef is_even(n): return n % 2 == 0\n```")

    result = run_verify(challenger, answer, code_context("code_add_v1"))

    assert fake.calls[0]["case_id"] == "code_add_v1"
    assert result.detail["case_id"] == "code_add_v1"
    assert result.reason is not VerificationReason.TESTS_PASSED


def test_detail_is_allowlisted_and_contains_no_raw_code_or_prose() -> None:
    fake = SimulatedFakeRunner(CodeRunResult(status=CodeRunStatus.FAILED, failing_case="add_pos"))
    challenger = CodeChallenger(runner=fake)
    raw = "```python\ndef add(a,b):\n    return a-b  # secret\n```"

    result = run_verify(challenger, make_answer(raw), code_context())

    assert set(result.detail.keys()).issubset(DETAIL_ALLOWLIST)
    serialized = repr(result.detail)
    assert "def add" not in serialized
    assert "secret" not in serialized
    assert "```" not in serialized


# ---------------------------------------------------------------------------
# Purity guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [code_module, code_benchmarks_module, code_extraction_module, code_runner_module],
)
def test_shipped_code_modules_have_no_execution_or_network_calls(module) -> None:
    source = module.__file__
    assert source is not None
    text = open(source, encoding="utf-8").read()

    for forbidden in (
        "subprocess",
        "os.system",
        "eval(",
        "exec(",
        "__import__(",
        "importlib",
        "socket",
        "httpx",
        "requests",
        "TRUSTED_CHECKERS",
        "EvidenceProjector",
        "project_evidence",
    ):
        assert forbidden not in text
    # Allow re.compile(...), but forbid builtin/dynamic compile(...) calls.
    stripped = text.replace("re.compile(", "")
    assert "compile(" not in stripped
