from __future__ import annotations

import pytest

from neuroroute.errors import ValidationError
from neuroroute.evaluation.metrics import (
    CaseEvalRecord,
    bootstrap_ci,
    percentile,
    summarize_records,
)


def rec(
    case_id: str,
    *,
    correct: bool | None = True,
    cost_usd: float | None = 0.01,
    latency_ms: int | None = 100,
    intervention: bool = False,
    counterfactual_correct: bool | None = None,
    budget_adherent: bool = True,
    missing: bool = False,
    abstained: bool = False,
    degraded_decision: bool | None = None,
) -> CaseEvalRecord:
    return CaseEvalRecord(
        case_id=case_id,
        strategy="s",
        correct=correct,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        intervention=intervention,
        counterfactual_correct=counterfactual_correct,
        budget_adherent=budget_adherent,
        missing=missing,
        abstained=abstained,
        degraded_decision=degraded_decision,
    )


def test_percentile_linear_interpolation_is_deterministic() -> None:
    vals = [10, 20, 30, 40]
    # rank p50 = 0.5*3=1.5 -> 25
    assert percentile(vals, 50) == 25.0
    # rank p95 = 0.95*3=2.85 -> 30*0.15 + 40*0.85 = 38.5
    assert percentile(vals, 95) == pytest.approx(38.5)
    assert percentile([5], 95) == 5.0
    assert percentile([], 50) is None


def test_percentile_validates_input() -> None:
    with pytest.raises(ValidationError, match="p must be in"):
        percentile([1, 2], 101)


def test_summarize_records_basic_metrics() -> None:
    records = [
        rec("1", correct=True, cost_usd=0.10, latency_ms=100, budget_adherent=True),
        rec("2", correct=False, cost_usd=0.20, latency_ms=200, budget_adherent=True),
        rec("3", correct=True, cost_usd=0.30, latency_ms=300, budget_adherent=False),
        rec("4", correct=None, cost_usd=None, latency_ms=None, budget_adherent=True),
    ]
    s = summarize_records(records, bootstrap_seed=7, bootstrap_samples=200)

    assert s.n_queries == 4
    assert s.n_missing == 0
    assert s.n_graded == 3
    assert s.n_correct == 2
    assert s.accuracy == pytest.approx(2 / 3)
    assert s.total_cost_usd == pytest.approx(0.60)
    assert s.n_cost_known == 3
    assert s.cost_coverage == pytest.approx(3 / 4)
    assert s.cost_per_query == pytest.approx(0.20)
    # One cost is unknown, so cost_per_correct is intentionally not reported.
    assert s.cost_per_correct is None
    assert s.n_latency_known == 3
    assert s.latency_coverage == pytest.approx(3 / 4)
    assert s.latency_p50_ms == pytest.approx(200.0)
    assert s.latency_p95_ms == pytest.approx(290.0)
    assert s.intervention_rate == 0.0
    assert s.intervention_precision is None
    assert s.harmful_intervention_count is None
    assert s.budget_adherence == pytest.approx(3 / 4)
    # Fewer than 10 graded answers: CI bounds are unavailable/not estimated.
    assert s.accuracy_ci is not None
    assert s.accuracy_ci.low is None
    assert s.accuracy_ci.high is None
    assert s.accuracy_ci.n == 3
    assert s.accuracy_ci.seed == 7
    assert s.accuracy_ci.exploratory_small_sample is True
    assert s.accuracy_ci.method == "bootstrap_percentile_graded_accuracy"
    assert s.accuracy_ci.unavailable_reason == "fewer than 10 graded answers"


def test_unknown_costs_and_latencies_are_not_coerced() -> None:
    records = [rec("1", correct=True, cost_usd=None, latency_ms=None)]
    s = summarize_records(records)
    assert s.total_cost_usd is None
    assert s.cost_per_query is None
    assert s.cost_per_correct is None
    assert s.cost_coverage == 0.0
    assert s.latency_p50_ms is None
    assert s.latency_coverage == 0.0


def test_cost_per_correct_is_none_when_no_correct() -> None:
    records = [rec("1", correct=False, cost_usd=1.0), rec("2", correct=False, cost_usd=2.0)]
    s = summarize_records(records)
    assert s.cost_per_correct is None
    assert s.total_cost_usd == pytest.approx(3.0)


def test_intervention_precision_and_harm_use_paired_counterfactuals() -> None:
    records = [
        # helpful: baseline wrong, final correct
        rec("1", correct=True, intervention=True, counterfactual_correct=False),
        # harmful: baseline correct, final wrong
        rec("2", correct=False, intervention=True, counterfactual_correct=True),
        # neutral: both wrong
        rec("3", correct=False, intervention=True, counterfactual_correct=False),
        # intervention but missing counterfactual -> excluded
        rec("4", correct=True, intervention=True, counterfactual_correct=None),
        # no intervention
        rec("5", correct=True, intervention=False, counterfactual_correct=True),
    ]
    s = summarize_records(records)
    assert s.n_interventions == 4
    assert s.n_interventions_with_counterfactual == 3
    assert s.intervention_precision == pytest.approx(1 / 3)
    assert s.harmful_intervention_count == 1
    assert s.harmful_intervention_rate == pytest.approx(1 / 3)
    assert s.intervention_rate == pytest.approx(4 / 5)


def test_bootstrap_ci_is_deterministic_with_fixed_seed() -> None:
    records = [rec(str(i), correct=(i % 2 == 0)) for i in range(10)]
    a = bootstrap_ci(records, lambda rs: summarize_records(rs).accuracy, seed=42, samples=100)
    b = bootstrap_ci(records, lambda rs: summarize_records(rs).accuracy, seed=42, samples=100)
    c = bootstrap_ci(records, lambda rs: summarize_records(rs).accuracy, seed=43, samples=100)
    assert a == b
    assert a.seed == 42
    assert a.n == 10
    assert a.exploratory_small_sample is True
    # different seed may differ; at minimum it is well-formed
    assert c.seed == 43


def test_bootstrap_ci_handles_empty_and_undefined() -> None:
    empty = bootstrap_ci([], lambda rs: None, seed=0)
    assert empty.low is None and empty.high is None

    records = [rec("1", correct=None)]
    ci = bootstrap_ci(records, lambda rs: summarize_records(rs).accuracy, seed=0, samples=50)
    assert ci.low is None and ci.high is None


def test_record_validation_rejects_bad_values() -> None:
    with pytest.raises(ValidationError, match="cost_usd must be >= 0"):
        rec("1", cost_usd=-0.1)
    with pytest.raises(ValidationError, match="latency_ms must be >= 0"):
        rec("1", latency_ms=-1)
    with pytest.raises(ValidationError, match="intervention must be bool"):
        CaseEvalRecord("1", "s", True, 0.0, 0, "yes", None, True)  # type: ignore[arg-type]


def test_graded_coverage_abstention_and_degraded_metrics() -> None:
    records = [
        rec("1", correct=True, abstained=False, degraded_decision=True),
        rec("2", correct=None, abstained=True, degraded_decision=True),
        rec("3", correct=None, abstained=True, degraded_decision=False),
    ]
    s = summarize_records(records)
    assert s.n_queries == 3
    assert s.n_graded == 1
    assert s.graded_coverage == pytest.approx(1 / 3)
    assert s.n_abstained == 2
    assert s.abstention_rate == pytest.approx(2 / 3)
    assert s.n_degraded_reported == 3
    assert s.n_degraded == 2
    assert s.degraded_rate == pytest.approx(2 / 3)


def test_missing_records_not_counted_as_abstentions() -> None:
    records = [
        rec("1", correct=True, abstained=False, missing=False),
        rec("2", correct=None, abstained=False, missing=True),
    ]
    s = summarize_records(records)
    assert s.n_queries == 1
    assert s.n_missing == 1
    assert s.n_abstained == 0
    assert s.abstention_rate == 0.0
    assert s.graded_coverage == 1.0


def test_degraded_metrics_none_when_not_reported() -> None:
    records = [rec("1", correct=True, degraded_decision=None), rec("2", correct=False, degraded_decision=None)]
    s = summarize_records(records)
    assert s.n_degraded_reported == 0
    assert s.n_degraded is None
    assert s.degraded_rate is None


def test_zero_query_edge_case() -> None:
    s = summarize_records([])
    assert s.n_queries == 0
    assert s.n_missing == 0
    assert s.n_graded == 0
    assert s.accuracy is None
    assert s.graded_coverage is None
    assert s.n_abstained == 0
    assert s.abstention_rate is None
    assert s.n_degraded is None
    assert s.n_degraded_reported == 0
    assert s.degraded_rate is None


def test_accuracy_ci_unavailable_for_one_graded_answer_plus_abstentions() -> None:
    records = [
        rec("1", correct=True, abstained=False),
        rec("2", correct=None, abstained=True),
        rec("3", correct=None, abstained=True),
    ]
    s = summarize_records(records, bootstrap_seed=42, bootstrap_samples=1000)
    assert s.accuracy == 1.0
    assert s.n_graded == 1
    assert s.n_queries == 3
    assert s.accuracy_ci is not None
    assert s.accuracy_ci.low is None
    assert s.accuracy_ci.high is None
    assert s.accuracy_ci.n == 1
    assert s.accuracy_ci.method == "bootstrap_percentile_graded_accuracy"
    assert s.accuracy_ci.unavailable_reason == "fewer than 10 graded answers"


def test_accuracy_ci_unavailable_for_two_graded_answers_plus_abstention() -> None:
    records = [
        rec("1", correct=True, abstained=False),
        rec("2", correct=False, abstained=False),
        rec("3", correct=None, abstained=True),
    ]
    s = summarize_records(records, bootstrap_seed=42, bootstrap_samples=1000)
    assert s.n_graded == 2
    assert s.accuracy == pytest.approx(0.5)
    assert s.accuracy_ci is not None
    assert s.accuracy_ci.low is None
    assert s.accuracy_ci.high is None
    assert s.accuracy_ci.n == 2
    assert s.accuracy_ci.unavailable_reason == "fewer than 10 graded answers"


def test_accuracy_ci_unavailable_for_nine_graded_answers() -> None:
    records = [rec(str(i), correct=(i < 6)) for i in range(9)]
    s = summarize_records(records, bootstrap_seed=42, bootstrap_samples=1000)
    assert s.n_graded == 9
    assert s.accuracy == pytest.approx(6 / 9)
    assert s.accuracy_ci is not None
    assert s.accuracy_ci.low is None
    assert s.accuracy_ci.high is None
    assert s.accuracy_ci.n == 9
    assert s.accuracy_ci.unavailable_reason == "fewer than 10 graded answers"


def test_accuracy_ci_calculated_for_ten_or_more_graded_answers_over_graded_only() -> None:
    graded = [rec(str(i), correct=(i < 7)) for i in range(10)]  # 7/10 correct
    s = summarize_records(graded, bootstrap_seed=123, bootstrap_samples=500)
    assert s.n_graded == 10
    assert s.accuracy == pytest.approx(0.7)
    assert s.accuracy_ci is not None
    assert s.accuracy_ci.low is not None
    assert s.accuracy_ci.high is not None
    assert s.accuracy_ci.n == 10
    assert s.accuracy_ci.method == "bootstrap_percentile_graded_accuracy"
    assert s.accuracy_ci.unavailable_reason is None
    assert 0.0 <= s.accuracy_ci.low <= s.accuracy_ci.high <= 1.0


def test_ungraded_abstentions_do_not_change_accuracy_bootstrap_population() -> None:
    graded = [rec(str(i), correct=(i % 2 == 0)) for i in range(10)]
    with_abstentions = graded + [
        rec("a1", correct=None, abstained=True),
        rec("a2", correct=None, abstained=True),
    ]
    a = summarize_records(graded, bootstrap_seed=99, bootstrap_samples=300)
    b = summarize_records(with_abstentions, bootstrap_seed=99, bootstrap_samples=300)
    assert a.n_graded == b.n_graded == 10
    assert a.accuracy == b.accuracy
    assert a.accuracy_ci is not None and b.accuracy_ci is not None
    assert a.accuracy_ci.n == b.accuracy_ci.n == 10
    assert a.accuracy_ci.low == b.accuracy_ci.low
    assert a.accuracy_ci.high == b.accuracy_ci.high
    assert a.accuracy_ci.method == b.accuracy_ci.method == "bootstrap_percentile_graded_accuracy"
    assert a.accuracy_ci.unavailable_reason is None
    assert b.accuracy_ci.unavailable_reason is None


def test_zero_graded_answers_accuracy_and_ci_remain_safely_undefined() -> None:
    records = [
        rec("1", correct=None, abstained=True),
        rec("2", correct=None, abstained=True),
    ]
    s = summarize_records(records, bootstrap_seed=5, bootstrap_samples=100)
    assert s.n_queries == 2
    assert s.n_graded == 0
    assert s.accuracy is None
    assert s.accuracy_ci is None
