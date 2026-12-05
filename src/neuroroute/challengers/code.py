"""Deterministic code challenger foundation for Phase 2.3.

This challenger verifies code answers against controlled benchmark identities. It
never executes candidate code. The shipped default runner is
:class:`~neuroroute.challengers.code_runner.UnavailableRunner`, which always
reports execution as unavailable.
"""

from __future__ import annotations

import re
import time

from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.code_benchmarks import CodeBenchmarkCase, get_code_benchmark_by_id
from neuroroute.challengers.code_extraction import (
    CodeExtractionStatus,
    extract_code_candidate,
)
from neuroroute.challengers.code_runner import (
    CodeRunResult,
    CodeRunner,
    CodeRunStatus,
    UnavailableRunner,
)
from neuroroute.domain.enums import FinishReason, TaskType
from neuroroute.domain.models import Answer
from neuroroute.errors import ValidationError

_CHALLENGER_NAME = "code_benchmark"
_CHALLENGER_VERSION = "v1"
_SAFE_EXIT_STATUS = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _result(
    *,
    verdict: VerificationVerdict,
    reason: VerificationReason,
    latency_ms: int,
    detail: dict[str, object] | None = None,
) -> ChallengeResult:
    score = {
        VerificationVerdict.VERIFIED: 1.0,
        VerificationVerdict.CONTRADICTED: 0.0,
        VerificationVerdict.INCONCLUSIVE: None,
    }[verdict]
    return ChallengeResult(
        challenger=_CHALLENGER_NAME,
        challenger_version=_CHALLENGER_VERSION,
        verdict=verdict,
        reason=reason,
        score=score,
        detail={} if detail is None else detail,
        latency_ms=latency_ms,
        cost_usd=0.0,
    )


def _safe_exit_status(value: str | None) -> str | None:
    if value is None:
        return None
    if _SAFE_EXIT_STATUS.fullmatch(value) is None:
        return None
    return value


class CodeChallenger:
    """Verify code answers using a trusted benchmark case and injected runner."""

    name = _CHALLENGER_NAME
    version = _CHALLENGER_VERSION

    def __init__(self, runner: CodeRunner | None = None) -> None:
        self._runner = runner if runner is not None else UnavailableRunner()

    def applies_to(self, task_type: TaskType) -> bool:
        return task_type is TaskType.CODE

    async def verify(self, answer: Answer, context: VerificationContext) -> ChallengeResult:
        start = time.perf_counter()
        if not isinstance(context, VerificationContext):
            raise ValidationError("context must be a VerificationContext")
        if context.task_type is not TaskType.CODE:
            raise ValidationError("CodeChallenger.verify requires a CODE context")
        if not isinstance(context.case_id, str) or context.case_id.strip() == "":
            raise ValidationError("CODE context requires a non-empty case_id")

        def finish(
            *,
            verdict: VerificationVerdict,
            reason: VerificationReason,
            detail: dict[str, object] | None = None,
        ) -> ChallengeResult:
            elapsed_ms = max(0, int((time.perf_counter() - start) * 1000))
            return _result(
                verdict=verdict,
                reason=reason,
                detail=detail,
                latency_ms=elapsed_ms,
            )

        case_id = context.case_id.strip()
        detail_base: dict[str, object] = {"case_id": case_id}

        if context.finish_reason is FinishReason.LENGTH:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.TRUNCATED_ANSWER,
                detail={"case_id": case_id, "output_truncated": True},
            )

        if context.finish_reason is FinishReason.ERROR:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.UNSUPPORTED_ANSWER,
                detail=detail_base,
            )

        benchmark = get_code_benchmark_by_id(case_id)
        if benchmark is None:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.UNKNOWN_CASE,
                detail=detail_base,
            )

        extraction = extract_code_candidate(answer)
        detail_base["candidates_considered"] = extraction.candidates_considered

        if extraction.status is CodeExtractionStatus.NO_CANDIDATE:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.NO_ANSWER_EXTRACTED,
                detail=detail_base,
            )

        if extraction.status in {
            CodeExtractionStatus.AMBIGUOUS,
            CodeExtractionStatus.MALFORMED,
        }:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.UNSUPPORTED_ANSWER,
                detail=detail_base,
            )

        # ExtractionStatus.EXTRACTED - candidate code is passed as data only.
        try:
            run_result = await self._runner.run(
                candidate=extraction.candidate or "", case=benchmark
            )
        except Exception:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.RUNNER_ERROR,
                detail=dict(detail_base),
            )
        return finish(
            **self._map_run_result(
                run_result=run_result, benchmark=benchmark, detail_base=detail_base
            )
        )

    def _map_run_result(
        self,
        *,
        run_result: CodeRunResult,
        benchmark: CodeBenchmarkCase,
        detail_base: dict[str, object],
    ) -> dict[str, object]:
        if not isinstance(run_result, CodeRunResult):
            return {
                "verdict": VerificationVerdict.INCONCLUSIVE,
                "reason": VerificationReason.RUNNER_ERROR,
                "detail": dict(detail_base),
            }

        detail = dict(detail_base)
        exit_status = _safe_exit_status(run_result.exit_status)
        if exit_status is not None:
            detail["exit_status"] = exit_status

        failing_case = run_result.failing_case
        if failing_case is not None and failing_case not in benchmark.test_case_ids:
            return {
                "verdict": VerificationVerdict.INCONCLUSIVE,
                "reason": VerificationReason.RUNNER_ERROR,
                "detail": dict(detail_base),
            }
        if failing_case is not None:
            detail["failing_case"] = failing_case

        if run_result.status is CodeRunStatus.NOT_RUN:
            return {
                "verdict": VerificationVerdict.INCONCLUSIVE,
                "reason": VerificationReason.EXECUTION_NOT_ENABLED,
                "detail": detail,
            }
        if run_result.status is CodeRunStatus.TIMEOUT:
            return {
                "verdict": VerificationVerdict.INCONCLUSIVE,
                "reason": VerificationReason.TIMEOUT,
                "detail": detail,
            }
        if run_result.status is CodeRunStatus.ERROR:
            return {
                "verdict": VerificationVerdict.INCONCLUSIVE,
                "reason": VerificationReason.RUNNER_ERROR,
                "detail": detail,
            }
        if run_result.status is CodeRunStatus.PASSED:
            return {
                "verdict": VerificationVerdict.VERIFIED,
                "reason": VerificationReason.TESTS_PASSED,
                "detail": detail,
            }
        if run_result.status is CodeRunStatus.FAILED:
            return {
                "verdict": VerificationVerdict.CONTRADICTED,
                "reason": VerificationReason.TESTS_FAILED,
                "detail": detail,
            }

        return {
            "verdict": VerificationVerdict.INCONCLUSIVE,
            "reason": VerificationReason.RUNNER_ERROR,
            "detail": dict(detail_base),
        }


__all__ = ["CodeChallenger"]
