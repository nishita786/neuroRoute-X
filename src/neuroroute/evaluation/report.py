"""Human-readable and machine-readable evaluation reports.

Reports must not fabricate measurements or claim real-world benchmark validity
from deterministic fixture runs alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError
from neuroroute.evaluation.runner import RunResult


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _observed_identities(result: RunResult) -> dict[str, dict[str, Any]]:
    observed: dict[str, dict[str, set[str]]] = {}
    for record in result.case_results:
        entry = observed.setdefault(record.strategy_id, {"model_ids": set(), "provider_ids": set()})
        if record.model_id is not None:
            entry["model_ids"].add(record.model_id)
        if record.provider_id is not None:
            entry["provider_ids"].add(record.provider_id)
    out: dict[str, dict[str, Any]] = {}
    for sid, vals in observed.items():
        model_ids = sorted(vals["model_ids"])
        provider_ids = sorted(vals["provider_ids"])
        out[sid] = {
            "model_identity": (
                {"status": "observed", "values": model_ids}
                if model_ids
                else {"status": "unavailable", "reason": "no_runtime_model_identity_observed"}
            ),
            "provider_identity": (
                {"status": "observed", "values": provider_ids}
                if provider_ids
                else {"status": "unavailable", "reason": "no_runtime_provider_identity_observed"}
            ),
        }
    return out


def build_summary_dict(result: RunResult) -> dict[str, Any]:
    _require(isinstance(result, RunResult), "result must be a RunResult")
    evidence_sources = sorted({r.evidence_source for r in result.case_results})
    return {
        "schema_version": "phase4-eval-summary-v1",
        "manifest": result.manifest.to_dict(),
        "counterfactual_strategy_id": result.counterfactual_strategy_id,
        "paired_comparisons_complete": result.paired_comparisons_complete,
        "missing_comparisons": [dict(m) for m in result.missing_comparisons],
        "evidence_sources_present": evidence_sources,
        "runtime_observed_identities": _observed_identities(result),
        "summaries": [s.to_dict() for s in result.summaries],
        "caveats": [
            "Deterministic fixture results are not real-model measurements.",
            "Mock and real-provider results are summarized separately; "
            "never combine aggregates across evidence sources.",
            "Authoritative verification is a trusted exact verdict within its domain; "
            "not proof or a calibrated probability.",
            "This framework is not a complete real-world benchmark based solely on fixtures.",
            "Heuristic confidence is uncalibrated unless an explicit calibration artifact exists.",
            "Adaptive priors, challenger planning priors, and planning cost/latency estimates may be provisional uncalibrated heuristics; see strategy configs/provenance.",
            "Accuracy is calculated only over graded answers; high accuracy with low graded coverage or high abstention does not establish strategy superiority.",
            "No code execution, calibration, or learning claims are supported by Phase 4.",
            "Configuration/provenance manifests do not make external model outputs fully reproducible.",
        ],
    }


def build_report_markdown(result: RunResult) -> str:
    summary = build_summary_dict(result)
    m = summary["manifest"]
    lines: list[str] = []
    lines.append("# NeuroRoute-X Evaluation Report")
    lines.append("")
    lines.append("## Run manifest")
    lines.append("")
    lines.append(f"- Run ID: `{m['run_id']}`")
    lines.append(f"- Started at: `{m['started_at']}`")
    lines.append(
        f"- Dataset: `{m['dataset']['dataset_id']}` v`{m['dataset']['version']}` split=`{m['dataset']['split']}` checksum=`{m['dataset']['checksum']}`"
    )
    lines.append(f"- Config checksum: `{m['config_checksum']}`")
    lines.append(f"- Seed: `{m['seed']}`")
    lines.append(f"- Paired comparisons complete: `{summary['paired_comparisons_complete']}`")
    lines.append(f"- Counterfactual strategy: `{summary['counterfactual_strategy_id']}`")
    lines.append(f"- Evidence sources present: `{', '.join(summary['evidence_sources_present'])}`")
    lines.append("")
    lines.append("## Strategy configurations")
    lines.append("")
    observed = summary.get("runtime_observed_identities", {})
    for strat in m.get("strategies", []):
        sid = strat.get("strategy_id", "unknown")
        lines.append(f"### {sid} ({strat.get('version', 'unknown')})")
        lines.append("")
        lines.append(f"- Config status: `{strat.get('config_status', 'unknown')}`")
        lines.append("- Declared/runtime identity:")
        cfg = strat.get("config", {})
        lines.append(
            f"  - Declared model identity: `{json.dumps(cfg.get('declared_model_identity'), sort_keys=True)}`"
        )
        lines.append(
            f"  - Declared provider identity: `{json.dumps(cfg.get('declared_provider_identity'), sort_keys=True)}`"
        )
        obs = observed.get(sid, {})
        lines.append(
            f"  - Runtime-observed model identity: `{json.dumps(obs.get('model_identity'), sort_keys=True)}`"
        )
        lines.append(
            f"  - Runtime-observed provider identity: `{json.dumps(obs.get('provider_identity'), sort_keys=True)}`"
        )
        lines.append("- Effective config:")
        lines.append("```json")
        lines.append(json.dumps(cfg, indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    lines.append("## Strategy summaries")
    lines.append("")
    for s in summary["summaries"]:
        met = s["metrics"]
        lines.append(f"### {s['strategy_id']} ({s['strategy_version']})")
        lines.append("")
        lines.append(f"- Description: {s['description']}")
        lines.append(f"- N queries: {met['n_queries']} (missing records: {met['n_missing']})")
        lines.append(
            f"- Accuracy: {met['accuracy']} "
            f"(n_graded={met['n_graded']}, n_correct={met['n_correct']}, "
            f"graded_coverage={met['graded_coverage']}; accuracy over graded answers only)"
        )
        acc_ci = met["accuracy_ci"]
        if acc_ci is None:
            lines.append(
                "- Accuracy 95% CI: not estimated "
                f"(n_graded={met['n_graded']}; accuracy is still calculated over graded answers only)"
            )
        else:
            reason = acc_ci.get("unavailable_reason")
            if acc_ci.get("low") is None or acc_ci.get("high") is None or reason:
                reason_text = reason or "insufficient graded sample for bootstrap CI"
                lines.append(
                    "- Accuracy 95% CI: not estimated "
                    f"({reason_text}; n_graded={acc_ci['n']}, samples={acc_ci['samples']}, "
                    f"seed={acc_ci['seed']}, method={acc_ci.get('method')}, "
                    f"exploratory_small_sample={acc_ci.get('exploratory_small_sample')})"
                )
            else:
                lines.append(
                    f"- Accuracy 95% CI: [{acc_ci['low']}, {acc_ci['high']}] "
                    f"(bootstrap, n_graded={acc_ci['n']}, samples={acc_ci['samples']}, seed={acc_ci['seed']}, "
                    f"method={acc_ci.get('method')}, exploratory_small_sample={acc_ci['exploratory_small_sample']})"
                )
        lines.append(f"- Abstention: {met['abstention_rate']} (n_abstained={met['n_abstained']})")
        if met.get("n_degraded_reported", 0):
            lines.append(
                f"- Degraded decisions: {met['degraded_rate']} "
                f"(n_degraded={met['n_degraded']}, n_degraded_reported={met['n_degraded_reported']})"
            )
        lines.append(
            f"- Cost per query: {met['cost_per_query']} (total={met['total_cost_usd']}, "
            f"n_cost_known={met['n_cost_known']}, cost_coverage={met['cost_coverage']})"
        )
        lines.append(f"- Cost per correct: {met['cost_per_correct']}")
        lines.append(
            f"- Latency ms P50/P95: {met['latency_p50_ms']} / {met['latency_p95_ms']} "
            f"(n_latency_known={met['n_latency_known']}, latency_coverage={met['latency_coverage']})"
        )
        lines.append(
            f"- Intervention rate: {met['intervention_rate']} (n_interventions={met['n_interventions']}, "
            f"with_counterfactual={met['n_interventions_with_counterfactual']})"
        )
        lines.append(
            f"- Intervention precision: {met['intervention_precision']}; "
            f"harmful interventions: {met['harmful_intervention_count']} "
            f"(rate={met['harmful_intervention_rate']})"
        )
        lines.append(
            f"- Verification: coverage={met.get('verification_coverage')} "
            f"pass_rate={met.get('verification_pass_rate')} "
            f"(pass={met.get('n_verification_pass', 0)}, fail={met.get('n_verification_fail', 0)}, "
            f"inconclusive={met.get('n_verification_inconclusive', 0)}, "
            f"unavailable={met.get('n_verification_unavailable', 0)}; "
            f"authoritative pass/fail={met.get('n_verification_authoritative_pass', 0)}/"
            f"{met.get('n_verification_authoritative_fail', 0)}, "
            f"authoritative_rate={met.get('authoritative_verification_rate')})"
        )
        lines.append(
            f"- Budget adherence: {met['budget_adherence']} (n_budget_adherent={met['n_budget_adherent']})"
        )
        lines.append("")

    lines.append("## Missing comparisons")
    lines.append("")
    if summary["missing_comparisons"]:
        for item in summary["missing_comparisons"]:
            lines.append(f"- {item}")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    for caveat in summary["caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    lines.append("## Reproducibility / provenance")
    lines.append("")
    lines.append(
        "- Records include dataset version/split/checksum, strategy versions, effective strategy config snapshots, config checksum, seed, and injectable run timestamp."
    )
    lines.append(
        "- Configuration/provenance manifests support experiment identification; they do not make external model outputs fully reproducible."
    )
    lines.append(
        "- Confidence provenance is recorded per case; heuristic confidence is not calibrated probability."
    )
    lines.append(
        "- Unknown costs/latencies are reported as null with explicit coverage, never coerced to zero."
    )
    lines.append("")
    return "\n".join(lines)


def write_run_report(result: RunResult, output_dir: str | Path) -> dict[str, Path]:
    _require(isinstance(result, RunResult), "result must be a RunResult")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = build_summary_dict(result)
    summary_path = out / "summary.json"
    report_path = out / "report.md"
    records_path = out / "case_results.jsonl"
    summary_path.write_text(
        json.dumps(to_jsonable(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path.write_text(build_report_markdown(result), encoding="utf-8")
    with records_path.open("w", encoding="utf-8") as f:
        for record in result.case_results:
            f.write(json.dumps(to_jsonable(record.to_dict()), sort_keys=True) + "\n")
    return {
        "summary_json": summary_path,
        "report_md": report_path,
        "case_results_jsonl": records_path,
    }


__all__ = ["build_report_markdown", "build_summary_dict", "write_run_report"]
