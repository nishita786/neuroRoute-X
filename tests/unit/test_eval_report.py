from __future__ import annotations

import asyncio
import json
from pathlib import Path

from neuroroute.domain.enums import TaskType
from neuroroute.domain.models import Budget, CostEstimate
from neuroroute.evaluation.cases import EvalCase, EvalDataset
from neuroroute.evaluation.report import build_report_markdown, build_summary_dict, write_run_report
from neuroroute.evaluation.runner import run_evaluation_async
from neuroroute.evaluation.strategies import StrategyCaseResult, StrategySpec


class FixedStrategy:
    def __init__(self, sid: str, answers: dict[str, str | None], intervention: bool = False):
        self.spec = StrategySpec(sid, "v1", f"{sid} desc")
        self.answers = answers
        self.intervention = intervention

    def config_snapshot(self) -> dict[str, object]:
        return {
            "strategy_id": self.spec.strategy_id,
            "strategy_version": self.spec.version,
            "description": self.spec.description,
            "evidence_source": "simulated_fixture_output",
            "declared_model_identity": {"status": "declared", "value": "mock-base-1"},
            "declared_provider_identity": {"status": "declared", "value": "deterministic-mock"},
        }

    async def run_case(self, *, case, budget, estimate, episode_id):
        ans = self.answers[case.case_id]
        return StrategyCaseResult(
            case_id=case.case_id,
            strategy_id=self.spec.strategy_id,
            strategy_version=self.spec.version,
            task_type=case.task_type,
            final_answer=ans,
            correct=None,
            cost_usd=0.01,
            latency_ms=10,
            intervention=self.intervention,
            intervention_kind="challenge" if self.intervention else None,
            counterfactual_correct=None,
            budget_adherent=True,
            budget_violation=False,
            open_reservation_ids=(),
            status="ok",
            confidence_source=None,
            confidence_score_type=None,
            confidence_calibration_status=None,
            confidence_value=None,
            evidence_source="simulated_fixture_output",
            model_id="mock-base-1",
            provider_id="deterministic-mock",
            missing=False,
            notes=(),
            provenance={"episode_id": episode_id},
        )


def run_result():
    ds = EvalDataset(
        dataset_id="ds",
        version="v1",
        split="dev",
        cases=(
            EvalCase("c1", TaskType.MATH, "What is 2 + 2?", "4", 0.9),
            EvalCase("c2", TaskType.MATH, "What is 6 * 7?", "42", 0.2),
        ),
    )
    return asyncio.run(
        run_evaluation_async(
            run_id="r1",
            dataset=ds,
            strategies=[
                FixedStrategy("always_cheap", {"c1": "4", "c2": "41"}, intervention=False),
                FixedStrategy("neuroroute_adaptive_challenge_v1", {"c1": "4", "c2": "42"}, intervention=True),
            ],
            budget=Budget(max_usd=1.0, max_ms=5000),
            estimate=CostEstimate(usd=0.05, latency_ms=100),
            seed=7,
            clock=lambda: "2026-01-01T00:00:00+00:00",
            purpose="evaluation",
        )
    )


def test_summary_contains_manifest_metrics_and_caveats() -> None:
    result = run_result()
    summary = build_summary_dict(result)
    assert summary["schema_version"] == "phase4-eval-summary-v1"
    assert summary["manifest"]["dataset"]["checksum"] == result.manifest.dataset_checksum
    assert summary["manifest"]["seed"] == 7
    assert summary["paired_comparisons_complete"] is True
    assert any("not real-model measurements" in c for c in summary["caveats"])
    assert any("not a complete real-world benchmark" in c.lower() for c in summary["caveats"])


def test_markdown_includes_n_ci_coverage_and_caveats() -> None:
    report = build_report_markdown(run_result())
    assert "N queries: 2" in report
    assert "cost_coverage=" in report
    assert "latency_coverage=" in report
    assert "exploratory_small_sample=True" in report
    assert "not a calibrated probability" in report.lower() or "uncalibrated" in report.lower()
    assert "Never" not in report  # avoid overclaim style; caveats are present
    assert "not a complete real-world benchmark" in report


def test_write_run_report_writes_machine_and_human_files(tmp_path: Path) -> None:
    result = run_result()
    paths = write_run_report(result, tmp_path)
    assert paths["summary_json"].exists()
    assert paths["report_md"].exists()
    assert paths["case_results_jsonl"].exists()

    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert summary["manifest"]["run_id"] == "r1"
    lines = paths["case_results_jsonl"].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4


def test_report_includes_coverage_abstention_degraded_and_caveats() -> None:
    from neuroroute.evaluation.metrics import BootstrapCI, MetricSummary
    from neuroroute.evaluation.runner import RunResult, StrategyRunSummary
    from neuroroute.evaluation.artifacts import RunManifest

    manifest = RunManifest(
        run_id="r",
        started_at="2026-01-01T00:00:00+00:00",
        dataset_id="ds",
        dataset_version="v1",
        dataset_split="dev",
        dataset_checksum="abc",
        strategies=(),
        config={"purpose": "evaluation"},
        config_checksum="cfg",
        seed=1,
        python_version="3.12.0",
        platform="test",
        notes=(),
    )
    summary = StrategyRunSummary(
        strategy_id="neuroroute_adaptive_challenge_v1",
        strategy_version="v1",
        description="desc",
        metrics=MetricSummary(
            n_queries=3,
            n_missing=0,
            n_graded=1,
            n_correct=1,
            accuracy=1.0,
            graded_coverage=1 / 3,
            n_abstained=2,
            abstention_rate=2 / 3,
            n_degraded=2,
            n_degraded_reported=3,
            degraded_rate=2 / 3,
            accuracy_ci=BootstrapCI(1.0, 1.0, 0.95, 3, 1000, 42, True),
            total_cost_usd=0.0,
            n_cost_known=3,
            cost_coverage=1.0,
            cost_per_query=0.0,
            cost_per_query_ci=None,
            cost_per_correct=0.0,
            n_latency_known=3,
            latency_coverage=1.0,
            latency_p50_ms=5.0,
            latency_p95_ms=5.0,
            intervention_rate=1.0,
            n_interventions=3,
            n_interventions_with_counterfactual=1,
            intervention_precision=0.0,
            harmful_intervention_count=0,
            harmful_intervention_rate=0.0,
            n_budget_adherent=3,
            budget_adherence=1.0,
        ),
        n_records=3,
        n_missing_records=0,
    )
    result = RunResult(
        manifest=manifest,
        case_results=(),
        summaries=(summary,),
        counterfactual_strategy_id="always_cheap",
        paired_comparisons_complete=True,
        missing_comparisons=(),
    )
    report = build_report_markdown(result)
    assert "graded_coverage=0.3333333333333333" in report
    assert "accuracy over graded answers only" in report
    assert "Abstention: 0.6666666666666666 (n_abstained=2)" in report
    assert "Degraded decisions: 0.6666666666666666 (n_degraded=2, n_degraded_reported=3)" in report
    summary_dict = build_summary_dict(result)
    caveats = " ".join(summary_dict["caveats"])
    assert "provisional uncalibrated" in caveats.lower()
    assert "low graded coverage" in caveats.lower()


def test_report_explains_when_accuracy_ci_is_unavailable() -> None:
    from neuroroute.evaluation.artifacts import RunManifest
    from neuroroute.evaluation.metrics import BootstrapCI, MetricSummary
    from neuroroute.evaluation.runner import RunResult, StrategyRunSummary

    manifest = RunManifest(
        run_id="r",
        started_at="2026-01-01T00:00:00+00:00",
        dataset_id="ds",
        dataset_version="v1",
        dataset_split="dev",
        dataset_checksum="abc",
        strategies=(),
        config={"purpose": "evaluation"},
        config_checksum="cfg",
        seed=1,
        python_version="3.12.0",
        platform="test",
        notes=(),
    )
    summary = StrategyRunSummary(
        strategy_id="neuroroute_adaptive_challenge_v1",
        strategy_version="v1",
        description="desc",
        metrics=MetricSummary(
            n_queries=3,
            n_missing=0,
            n_graded=1,
            n_correct=1,
            accuracy=1.0,
            graded_coverage=1 / 3,
            n_abstained=2,
            abstention_rate=2 / 3,
            n_degraded=3,
            n_degraded_reported=3,
            degraded_rate=1.0,
            accuracy_ci=BootstrapCI(
                low=None,
                high=None,
                level=0.95,
                n=1,
                samples=1000,
                seed=42,
                exploratory_small_sample=True,
                method="bootstrap_percentile_graded_accuracy",
                unavailable_reason="fewer than 10 graded answers",
            ),
            total_cost_usd=0.0,
            n_cost_known=3,
            cost_coverage=1.0,
            cost_per_query=0.0,
            cost_per_query_ci=None,
            cost_per_correct=0.0,
            n_latency_known=3,
            latency_coverage=1.0,
            latency_p50_ms=5.0,
            latency_p95_ms=5.0,
            intervention_rate=1.0,
            n_interventions=3,
            n_interventions_with_counterfactual=1,
            intervention_precision=0.0,
            harmful_intervention_count=0,
            harmful_intervention_rate=0.0,
            n_budget_adherent=3,
            budget_adherence=1.0,
        ),
        n_records=3,
        n_missing_records=0,
    )
    result = RunResult(
        manifest=manifest,
        case_results=(),
        summaries=(summary,),
        counterfactual_strategy_id="always_cheap",
        paired_comparisons_complete=True,
        missing_comparisons=(),
    )
    report = build_report_markdown(result)
    assert "Accuracy 95% CI: not estimated" in report
    assert "fewer than 10 graded answers" in report
    assert "n_graded=1" in report
    assert "accuracy over graded answers only" in report
