"""Deterministic math challenger backed by the static benchmark registry.

The challenger composes three narrow steps:

1. :mod:`neuroroute.challengers.extraction` finds a candidate expression.
2. :mod:`neuroroute.challengers.arithmetic` evaluates that expression exactly.
3. :mod:`neuroroute.challengers.benchmarks` supplies the trusted expected value
   for the normalized query.

A valid arithmetic evaluation is **not** a correct answer. The challenger only
reports ``VERIFIED``/``EXACT_MATCH`` or ``CONTRADICTED``/``VALUE_MISMATCH`` when
it can compare an exact evaluated :class:`fractions.Fraction` against the
trusted expected fraction for a known benchmark case. All other outcomes are
``INCONCLUSIVE`` with a specific reason.

This module is pure and offline: no network, no model calls, no provider or
controller imports, and no code execution.
"""

from __future__ import annotations

import time
from fractions import Fraction

from neuroroute.challengers.arithmetic import EvaluationStatus, evaluate_expression
from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.benchmarks import MATH_BENCHMARK_VERSION, get_math_benchmark_by_query
from neuroroute.challengers.extraction import ExtractionStatus, extract_candidate
from neuroroute.domain.enums import FinishReason, TaskType
from neuroroute.domain.models import Answer
from neuroroute.errors import ValidationError

_CHALLENGER_NAME = "math_benchmark"


def _canonical_rational(value: Fraction) -> str:
    """Render an exact Fraction as a stable, prose-free rational string."""

    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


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
        challenger_version=MATH_BENCHMARK_VERSION,
        verdict=verdict,
        reason=reason,
        score=score,
        detail={} if detail is None else detail,
        latency_ms=latency_ms,
        cost_usd=0.0,
    )


class MathChallenger:
    """Verify arithmetic answers against the static math benchmark registry."""

    name = _CHALLENGER_NAME
    version = MATH_BENCHMARK_VERSION

    def applies_to(self, task_type: TaskType) -> bool:
        return task_type is TaskType.MATH

    async def verify(self, answer: Answer, context: VerificationContext) -> ChallengeResult:
        start = time.perf_counter()
        if not isinstance(context, VerificationContext):
            raise ValidationError("context must be a VerificationContext")
        if context.task_type is not TaskType.MATH:
            raise ValidationError("MathChallenger.verify requires a MATH context")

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

        if context.finish_reason is FinishReason.LENGTH:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.TRUNCATED_ANSWER,
                detail={"output_truncated": True},
            )

        if context.finish_reason is FinishReason.ERROR:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.UNSUPPORTED_ANSWER,
            )

        benchmark = get_math_benchmark_by_query(context.query)
        if benchmark is None:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.UNSUPPORTED_QUERY,
            )

        detail_base: dict[str, object] = {
            "case_id": benchmark.case_id,
            "expected": _canonical_rational(benchmark.expected),
        }

        extraction = extract_candidate(answer)
        detail_base["candidates_considered"] = extraction.candidates_considered

        if extraction.status is ExtractionStatus.NO_CANDIDATE:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.NO_ANSWER_EXTRACTED,
                detail=detail_base,
            )

        if extraction.status is ExtractionStatus.AMBIGUOUS:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.AMBIGUOUS_ANSWER,
                detail=detail_base,
            )

        if extraction.status is ExtractionStatus.MALFORMED:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.UNSUPPORTED_ANSWER,
                detail=detail_base,
            )

        # ExtractionStatus.EXTRACTED: evaluate the candidate exactly.
        evaluated = evaluate_expression(extraction.candidate or "")
        if evaluated.status is not EvaluationStatus.VALID or evaluated.value is None:
            return finish(
                verdict=VerificationVerdict.INCONCLUSIVE,
                reason=VerificationReason.INVALID_EXPRESSION,
                detail=detail_base,
            )

        observed = evaluated.value
        detail = dict(detail_base)
        detail["observed"] = _canonical_rational(observed)

        if observed == benchmark.expected:
            return finish(
                verdict=VerificationVerdict.VERIFIED,
                reason=VerificationReason.EXACT_MATCH,
                detail=detail,
            )

        return finish(
            verdict=VerificationVerdict.CONTRADICTED,
            reason=VerificationReason.VALUE_MISMATCH,
            detail=detail,
        )


__all__ = ["MathChallenger"]
