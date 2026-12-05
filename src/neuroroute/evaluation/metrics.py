"""Pure metric computations for Phase 4 evaluation.

All functions are deterministic given their inputs. Unknown costs and latencies
are represented as ``None`` and are never coerced to zero. Aggregates report
coverage so missing measurements are visible.

Percentiles use deterministic linear interpolation on ascending-sorted values:
for percentile ``p`` in [0, 100] and ``n`` values, ``rank = (p/100) * (n-1)``,
``lo=floor(rank)``, ``hi=ceil(rank)``, result = ``v[lo]*(1-frac)+v[hi]*frac``.

Bootstrap confidence intervals use an injected ``random.Random`` instance. Small
samples are reported with ``exploratory_small_sample=True``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from neuroroute.errors import ValidationError

SMALL_SAMPLE_N = 30


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _finite_number(value: object, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be numeric"
    )
    f = float(value)
    _require(math.isfinite(f), f"{name} must be finite")
    return f


@dataclass(frozen=True, slots=True)
class CaseEvalRecord:
    """One evaluated case outcome for one strategy.

    ``cost_usd`` and ``latency_ms`` are measured values; ``None`` means unknown.
    They must never be replaced by zero. ``counterfactual_correct`` is the paired
    no-intervention/baseline correctness for the same case; it is required for
    intervention precision/harm metrics.
    """

    case_id: str
    strategy: str
    correct: bool | None
    cost_usd: float | None
    latency_ms: int | None
    intervention: bool
    counterfactual_correct: bool | None
    budget_adherent: bool
    missing: bool = False
    abstained: bool = False
    degraded_decision: bool | None = None
    verification_status: str | None = None
    verification_authoritative: bool = False

    def __post_init__(self) -> None:
        _require(
            isinstance(self.case_id, str) and self.case_id.strip(), "case_id must be non-empty"
        )
        _require(
            isinstance(self.strategy, str) and self.strategy.strip(), "strategy must be non-empty"
        )
        _require(
            self.correct is None or isinstance(self.correct, bool), "correct must be bool or None"
        )
        if self.cost_usd is not None:
            cost = _finite_number(self.cost_usd, "cost_usd")
            _require(cost >= 0.0, "cost_usd must be >= 0")
            object.__setattr__(self, "cost_usd", cost)
        if self.latency_ms is not None:
            _require(
                isinstance(self.latency_ms, int) and not isinstance(self.latency_ms, bool),
                "latency_ms must be int or None",
            )
            _require(self.latency_ms >= 0, "latency_ms must be >= 0")
        _require(isinstance(self.intervention, bool), "intervention must be bool")
        _require(
            self.counterfactual_correct is None or isinstance(self.counterfactual_correct, bool),
            "counterfactual_correct must be bool or None",
        )
        _require(isinstance(self.budget_adherent, bool), "budget_adherent must be bool")
        _require(isinstance(self.missing, bool), "missing must be bool")
        _require(isinstance(self.abstained, bool), "abstained must be bool")
        _require(
            self.degraded_decision is None or isinstance(self.degraded_decision, bool),
            "degraded_decision must be bool or None",
        )
        _require(
            self.verification_status is None
            or (
                isinstance(self.verification_status, str) and self.verification_status.strip() != ""
            ),
            "verification_status must be a non-empty string or None",
        )
        _require(
            isinstance(self.verification_authoritative, bool),
            "verification_authoritative must be bool",
        )
        if self.verification_authoritative:
            _require(
                self.verification_status in {"pass", "fail"},
                "only an authoritative PASS/FAIL verdict can be verification_authoritative",
            )


MIN_GRADED_FOR_ACCURACY_CI = 10


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    low: float | None
    high: float | None
    level: float
    n: int
    samples: int
    seed: int
    exploratory_small_sample: bool
    method: str = "paired_bootstrap_percentile"
    unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "low": self.low,
            "high": self.high,
            "level": self.level,
            "n": self.n,
            "samples": self.samples,
            "seed": self.seed,
            "exploratory_small_sample": self.exploratory_small_sample,
            "method": self.method,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True, slots=True)
class MetricSummary:
    n_queries: int
    n_missing: int
    n_graded: int
    n_correct: int
    accuracy: float | None
    graded_coverage: float | None
    n_abstained: int
    abstention_rate: float | None
    n_degraded: int | None
    n_degraded_reported: int
    degraded_rate: float | None
    accuracy_ci: BootstrapCI | None
    total_cost_usd: float | None
    n_cost_known: int
    cost_coverage: float | None
    cost_per_query: float | None
    cost_per_query_ci: BootstrapCI | None
    cost_per_correct: float | None
    n_latency_known: int
    latency_coverage: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    intervention_rate: float | None
    n_interventions: int
    n_interventions_with_counterfactual: int
    intervention_precision: float | None
    harmful_intervention_count: int | None
    harmful_intervention_rate: float | None
    n_budget_adherent: int
    budget_adherence: float | None
    n_verification_pass: int = 0
    n_verification_fail: int = 0
    n_verification_inconclusive: int = 0
    n_verification_unavailable: int = 0
    n_verification_authoritative_pass: int = 0
    n_verification_authoritative_fail: int = 0
    verification_coverage: float | None = None
    verification_pass_rate: float | None = None
    authoritative_verification_rate: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_queries": self.n_queries,
            "n_missing": self.n_missing,
            "n_graded": self.n_graded,
            "n_correct": self.n_correct,
            "accuracy": self.accuracy,
            "graded_coverage": self.graded_coverage,
            "n_abstained": self.n_abstained,
            "abstention_rate": self.abstention_rate,
            "n_degraded": self.n_degraded,
            "n_degraded_reported": self.n_degraded_reported,
            "degraded_rate": self.degraded_rate,
            "accuracy_ci": None if self.accuracy_ci is None else self.accuracy_ci.to_dict(),
            "total_cost_usd": self.total_cost_usd,
            "n_cost_known": self.n_cost_known,
            "cost_coverage": self.cost_coverage,
            "cost_per_query": self.cost_per_query,
            "cost_per_query_ci": (
                None if self.cost_per_query_ci is None else self.cost_per_query_ci.to_dict()
            ),
            "cost_per_correct": self.cost_per_correct,
            "n_latency_known": self.n_latency_known,
            "latency_coverage": self.latency_coverage,
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "intervention_rate": self.intervention_rate,
            "n_interventions": self.n_interventions,
            "n_interventions_with_counterfactual": self.n_interventions_with_counterfactual,
            "intervention_precision": self.intervention_precision,
            "harmful_intervention_count": self.harmful_intervention_count,
            "harmful_intervention_rate": self.harmful_intervention_rate,
            "n_budget_adherent": self.n_budget_adherent,
            "budget_adherence": self.budget_adherence,
            "n_verification_pass": self.n_verification_pass,
            "n_verification_fail": self.n_verification_fail,
            "n_verification_inconclusive": self.n_verification_inconclusive,
            "n_verification_unavailable": self.n_verification_unavailable,
            "n_verification_authoritative_pass": self.n_verification_authoritative_pass,
            "n_verification_authoritative_fail": self.n_verification_authoritative_fail,
            "verification_coverage": self.verification_coverage,
            "verification_pass_rate": self.verification_pass_rate,
            "authoritative_verification_rate": self.authoritative_verification_rate,
        }


def percentile(values: Sequence[float | int], p: float) -> float | None:
    """Deterministic linear-interpolation percentile.

    Returns ``None`` for empty inputs. ``p`` must be in [0, 100].
    """

    _require(isinstance(p, (int, float)) and not isinstance(p, bool), "p must be numeric")
    p_f = float(p)
    _require(math.isfinite(p_f) and 0.0 <= p_f <= 100.0, "p must be in [0, 100]")
    vals = [float(v) for v in values]
    if not vals:
        return None
    vals.sort()
    if len(vals) == 1:
        return vals[0]
    rank = (p_f / 100.0) * (len(vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return vals[lo]
    frac = rank - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def bootstrap_ci(
    records: Sequence[CaseEvalRecord],
    statistic: Callable[[Sequence[CaseEvalRecord]], float | None],
    *,
    seed: int,
    samples: int = 1000,
    level: float = 0.95,
    method: str = "paired_bootstrap_percentile",
    unavailable_reason: str | None = None,
) -> BootstrapCI:
    """Bootstrap percentile CI over case records.

    The bootstrap resamples records with replacement. If the statistic is
    undefined for a resample, that resample is skipped. When no valid resamples
    exist, the CI bounds are ``None``.
    """

    _require(isinstance(seed, int) and not isinstance(seed, bool), "seed must be int")
    _require(isinstance(samples, int) and not isinstance(samples, bool), "samples must be int")
    _require(samples > 0, "samples must be > 0")
    level_f = _finite_number(level, "level")
    _require(0.0 < level_f < 1.0, "level must be in (0, 1)")
    n = len(records)
    if n == 0:
        return BootstrapCI(None, None, level_f, 0, samples, seed, True, method, unavailable_reason)

    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        value = statistic(sample)
        if value is not None and math.isfinite(value):
            estimates.append(float(value))
    if not estimates:
        return BootstrapCI(
            None, None, level_f, n, samples, seed, n < SMALL_SAMPLE_N, method, unavailable_reason
        )
    estimates.sort()
    alpha = 1.0 - level_f
    low_idx = int(math.floor((alpha / 2.0) * (len(estimates) - 1)))
    high_idx = int(math.ceil((1.0 - alpha / 2.0) * (len(estimates) - 1)))
    return BootstrapCI(
        low=estimates[low_idx],
        high=estimates[high_idx],
        level=level_f,
        n=n,
        samples=samples,
        seed=seed,
        exploratory_small_sample=n < SMALL_SAMPLE_N,
        method=method,
        unavailable_reason=unavailable_reason,
    )


def _accuracy(records: Sequence[CaseEvalRecord]) -> float | None:
    graded = [r for r in records if not r.missing and r.correct is not None]
    if not graded:
        return None
    correct = sum(1 for r in graded if r.correct is True)
    return correct / len(graded)


def _cost_per_query(records: Sequence[CaseEvalRecord]) -> float | None:
    known = [r for r in records if not r.missing and r.cost_usd is not None]
    if not known:
        return None
    return sum(float(r.cost_usd) for r in known) / len(known)


def summarize_records(
    records: Sequence[CaseEvalRecord],
    *,
    bootstrap_seed: int = 0,
    bootstrap_samples: int = 1000,
    bootstrap_level: float = 0.95,
) -> MetricSummary:
    """Compute Phase 4 metrics for one strategy.

    Unknown costs/latencies remain unknown; they are excluded from cost/latency
    aggregates and reflected in coverage. Intervention precision/harm are
    computed only over interventions with a paired counterfactual.
    """

    _require(isinstance(records, Sequence), "records must be a sequence")
    for r in records:
        _require(isinstance(r, CaseEvalRecord), "records must contain CaseEvalRecord")

    included = [r for r in records if not r.missing]
    n_queries = len(included)
    n_missing = sum(1 for r in records if r.missing)

    graded = [r for r in included if r.correct is not None]
    n_graded = len(graded)
    n_correct = sum(1 for r in graded if r.correct is True)
    accuracy = (n_correct / n_graded) if n_graded else None
    graded_coverage = (n_graded / n_queries) if n_queries else None

    n_abstained = sum(1 for r in included if r.abstained)
    abstention_rate = (n_abstained / n_queries) if n_queries else None

    degraded_reported = [r for r in included if r.degraded_decision is not None]
    n_degraded_reported = len(degraded_reported)
    if n_degraded_reported:
        n_degraded = sum(1 for r in degraded_reported if r.degraded_decision is True)
        degraded_rate = n_degraded / n_degraded_reported
    else:
        n_degraded = None
        degraded_rate = None

    known_cost = [r for r in included if r.cost_usd is not None]
    n_cost_known = len(known_cost)
    total_cost = sum(float(r.cost_usd) for r in known_cost) if known_cost else None
    cost_coverage = (n_cost_known / n_queries) if n_queries else None
    cost_per_query = (
        (total_cost / n_cost_known) if n_cost_known and total_cost is not None else None
    )
    # Cost per correct is only reported when every included case has known cost;
    # otherwise unknown costs would make the denominator/cost basis ambiguous.
    if n_cost_known == n_queries and n_queries > 0 and n_correct > 0 and total_cost is not None:
        cost_per_correct = total_cost / n_correct
    else:
        cost_per_correct = None

    known_latency = [r for r in included if r.latency_ms is not None]
    n_latency_known = len(known_latency)
    latency_coverage = (n_latency_known / n_queries) if n_queries else None
    latencies = [int(r.latency_ms) for r in known_latency]
    latency_p50 = percentile(latencies, 50)
    latency_p95 = percentile(latencies, 95)

    interventions = [r for r in included if r.intervention]
    n_interventions = len(interventions)
    intervention_rate = (n_interventions / n_queries) if n_queries else None
    with_cf = [
        r for r in interventions if r.counterfactual_correct is not None and r.correct is not None
    ]
    n_with_cf = len(with_cf)
    helpful = sum(1 for r in with_cf if r.counterfactual_correct is False and r.correct is True)
    harmful = sum(1 for r in with_cf if r.counterfactual_correct is True and r.correct is False)
    intervention_precision = (helpful / n_with_cf) if n_with_cf else None
    harmful_count = harmful if n_with_cf else None
    harmful_rate = (harmful / n_with_cf) if n_with_cf else None

    n_budget_adherent = sum(1 for r in included if r.budget_adherent)
    budget_adherence = (n_budget_adherent / n_queries) if n_queries else None

    verified = [r for r in included if r.verification_status is not None]
    n_verified = len(verified)
    n_verification_pass = sum(1 for r in verified if r.verification_status == "pass")
    n_verification_fail = sum(1 for r in verified if r.verification_status == "fail")
    n_verification_inconclusive = sum(
        1 for r in verified if r.verification_status == "inconclusive"
    )
    n_verification_unavailable = sum(1 for r in verified if r.verification_status == "unavailable")
    n_auth_pass = sum(
        1 for r in verified if r.verification_authoritative and r.verification_status == "pass"
    )
    n_auth_fail = sum(
        1 for r in verified if r.verification_authoritative and r.verification_status == "fail"
    )
    verification_coverage = (n_verified / n_queries) if n_queries else None
    verification_pass_rate = (n_verification_pass / n_verified) if n_verified else None
    authoritative_verification_rate = (
        (n_auth_pass + n_auth_fail) / n_verified if n_verified else None
    )

    if n_graded == 0:
        acc_ci = None
    elif n_graded < MIN_GRADED_FOR_ACCURACY_CI:
        acc_ci = BootstrapCI(
            low=None,
            high=None,
            level=_finite_number(bootstrap_level, "bootstrap_level"),
            n=n_graded,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
            exploratory_small_sample=n_graded < SMALL_SAMPLE_N,
            method="bootstrap_percentile_graded_accuracy",
            unavailable_reason=f"fewer than {MIN_GRADED_FOR_ACCURACY_CI} graded answers",
        )
    else:
        acc_ci = bootstrap_ci(
            graded,
            _accuracy,
            seed=bootstrap_seed,
            samples=bootstrap_samples,
            level=bootstrap_level,
            method="bootstrap_percentile_graded_accuracy",
        )
    cpq_ci = (
        bootstrap_ci(
            included,
            _cost_per_query,
            seed=bootstrap_seed + 1,
            samples=bootstrap_samples,
            level=bootstrap_level,
        )
        if included
        else None
    )

    return MetricSummary(
        n_queries=n_queries,
        n_missing=n_missing,
        n_graded=n_graded,
        n_correct=n_correct,
        accuracy=accuracy,
        graded_coverage=graded_coverage,
        n_abstained=n_abstained,
        abstention_rate=abstention_rate,
        n_degraded=n_degraded,
        n_degraded_reported=n_degraded_reported,
        degraded_rate=degraded_rate,
        accuracy_ci=acc_ci,
        total_cost_usd=total_cost,
        n_cost_known=n_cost_known,
        cost_coverage=cost_coverage,
        cost_per_query=cost_per_query,
        cost_per_query_ci=cpq_ci,
        cost_per_correct=cost_per_correct,
        n_latency_known=n_latency_known,
        latency_coverage=latency_coverage,
        latency_p50_ms=latency_p50,
        latency_p95_ms=latency_p95,
        intervention_rate=intervention_rate,
        n_interventions=n_interventions,
        n_interventions_with_counterfactual=n_with_cf,
        intervention_precision=intervention_precision,
        harmful_intervention_count=harmful_count,
        harmful_intervention_rate=harmful_rate,
        n_budget_adherent=n_budget_adherent,
        budget_adherence=budget_adherence,
        n_verification_pass=n_verification_pass,
        n_verification_fail=n_verification_fail,
        n_verification_inconclusive=n_verification_inconclusive,
        n_verification_unavailable=n_verification_unavailable,
        n_verification_authoritative_pass=n_auth_pass,
        n_verification_authoritative_fail=n_auth_fail,
        verification_coverage=verification_coverage,
        verification_pass_rate=verification_pass_rate,
        authoritative_verification_rate=authoritative_verification_rate,
    )


__all__ = [
    "BootstrapCI",
    "CaseEvalRecord",
    "MetricSummary",
    "SMALL_SAMPLE_N",
    "bootstrap_ci",
    "percentile",
    "summarize_records",
]
