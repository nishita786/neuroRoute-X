# Phase 4 Report — Evaluation Framework (Deterministic Fixtures)

**Status:** implemented and verified offline. No live provider calls, no network
requests, no code execution, no billing activation. Phase 5 was not started.

**Research objective (framework scope):** provide a minimal, reproducible
evaluation harness to compare NeuroRoute-X adaptive challenge decisions against
an always-cheap baseline and a confidence-threshold baseline while respecting
cost and latency budgets. This report documents the framework and deterministic
fixture validation only; it does **not** report real-model accuracy, cost, or
latency measurements.

## 1. Files created / changed

### Created
- `src/neuroroute/evaluation/__init__.py`
- `src/neuroroute/evaluation/cases.py` — versioned dataset schema/load/validation, split/checksum guardrails.
- `src/neuroroute/evaluation/graders.py` — independent deterministic graders (math exact/normalized); no MathChallenger verdict used as ground truth.
- `src/neuroroute/evaluation/metrics.py` — metric records, deterministic linear-interpolation percentiles, paired bootstrap CI with injected seed, coverage-aware aggregates.
- `src/neuroroute/evaluation/strategies.py` — `AlwaysCheap`, `ConfidenceThreshold`, `NeuroRouteXAdaptive` adapters.
- `src/neuroroute/evaluation/runner.py` — identical-case ordered runner, independent grading, counterfactual attachment, missing-comparison reporting.
- `src/neuroroute/evaluation/report.py` — machine-readable `summary.json`, JSONL case records, human-readable `report.md`.
- `src/neuroroute/evaluation/artifacts.py` — run manifest, config hash, injectable clock.
- `tests/fixtures/evaluation/math_eval_v1_dev.json`
- `tests/fixtures/evaluation/math_eval_v1_eval.json`
- `tests/unit/test_eval_cases.py`
- `tests/unit/test_eval_graders.py`
- `tests/unit/test_eval_metrics.py`
- `tests/unit/test_eval_strategies.py`
- `tests/unit/test_eval_runner.py`
- `tests/unit/test_eval_report.py`
- `tests/integration/test_eval_end_to_end_fixture.py`
- `docs/PHASE4_REPORT.md`

### Changed
- No protected Phase 1, Phase 2, or Phase 3 source modules were modified.
- Existing uncommitted work was preserved; no Git operations were performed.

## 2. Baselines and strategy semantics

| Strategy | Behavior | Confidence provenance |
| --- | --- | --- |
| `always_cheap` v1 | One initial provider execution, no challenge/escalation. | None |
| `confidence_threshold` v1 | Accept initial answer when fixture self-reported confidence >= threshold; otherwise abstain. Default below-threshold action is abstention because STRONG escalation is unverified. | `confidence_source=fixture_self_report`, `ScoreType.UNCALIBRATED_HEURISTIC`, `CalibrationStatus.NONE` |
| `neuroroute_adaptive_challenge_v1` v1 | Existing `AdaptiveEpisodeCoordinator`: one initial answer, one adaptive decision, at most one challenge. No repair/escalation/learning/calibration. | Configured `RateEstimate` provenance recorded per case; heuristic rates remain uncalibrated unless explicitly labeled otherwise. |

Confidence-threshold confidence is an uncalibrated heuristic fixture signal and is
**not** a calibrated probability.

## 3. Dataset integrity and fairness

- Datasets are versioned JSON fixtures with `dataset_id`, `version`, `split`, and
  checksum (`sha256` of canonical JSON payload).
- Dev/eval splits are separate (`math_eval_v1_dev.json`, `math_eval_v1_eval.json`).
- `assert_evaluation_not_used_for_tuning` rejects eval split for tuning workflows.
- Grading uses independent `ExactMathGrader` over case `gold_answer`; it does not
  use `MathChallenger`/verifier verdicts as accuracy ground truth.
- Runner executes all strategies on identical cases in identical order.
- Missing records and incomplete paired comparisons are reported explicitly.
- Mock/simulated outputs are labeled by `evidence_source`; they must not be
  compared as equivalent to real provider outputs.

## 4. Metrics

Implemented in `evaluation/metrics.py`:
- Accuracy (`n_graded`, `n_correct`)
- Cost per query (over known-cost records)
- Cost per correct answer (reported only when cost coverage is complete for included cases and `n_correct>0`; otherwise `null`)
- P50/P95 latency (deterministic linear interpolation on sorted known-latency values)
- Intervention rate
- Intervention precision (paired counterfactual required)
- Harmful intervention count/rate (paired counterfactual required)
- Budget adherence
- Cost and latency coverage

Unknown costs/latencies are represented as `null`/`None` and are never coerced to
zero. Paired bootstrap CIs use injected/fixed seeds; small samples
(`n < 30`) are marked `exploratory_small_sample=true`.

## 5. Reproducibility evidence

Run manifests/records include:
- Dataset id/version/split/checksum
- Strategy id/version/description
- Config snapshot and config checksum
- Seed
- Injectable run timestamp
- Model/provider identity or explicit mock identity where available
- Confidence provenance
- Evidence source (`simulated_fixture_output`, `simulated_initial_with_deterministic_local_verification`, etc.)

The integration test (`tests/integration/test_eval_end_to_end_fixture.py`) runs a
fixed-clock/fixed-seed fixture evaluation and writes `summary.json`,
`report.md`, and `case_results.jsonl` to a temp directory. It asserts manifest
fields and deterministic aggregate values for the fixture run.

## 6. Test results

Focused Phase 4 tests:

```text
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q \
  tests/unit/test_eval_cases.py \
  tests/unit/test_eval_graders.py \
  tests/unit/test_eval_metrics.py \
  tests/unit/test_eval_strategies.py \
  tests/unit/test_eval_runner.py \
  tests/unit/test_eval_report.py \
  tests/integration/test_eval_end_to_end_fixture.py
-> 38 passed
```

Full offline suite:

```text
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q
-> 1259 passed
```

Previous full-suite count before Phase 4 was 1221; +38 tests.

## 7. Deterministic fixture results vs. real-model measurements

The passing end-to-end test is a **deterministic fixture validation**:
- Initial answers come from a scripted mock provider.
- Math challenge verification uses the real local deterministic MathChallenger.
- No real Gemini/model API call was made.
- No latency/cost numbers in this test are real provider measurements.
- No accuracy result here should be interpreted as real-model performance.

Real-model evaluation remains separate and requires explicit approval, configured
model identities, spend/billing controls as applicable, and complete run
provenance. STRONG Gemini remains unverified.

## 8. Known limitations

- No real-model runs were executed; framework correctness is validated on deterministic fixtures only.
- Math is the only task with a real local deterministic verifier in this scope; code execution remains unavailable.
- Confidence-threshold uses fixture self-reported confidence (`UNCALIBRATED_HEURISTIC`); no calibration claim.
- No learning, bandit updates, repair, escalation, or multi-challenge policy.
- Cost-per-correct is intentionally `null` when cost coverage is incomplete.
- Intervention precision/harm require paired counterfactuals; missing counterfactuals are reported as not computable/incomplete.
- Bootstrap CIs are exploratory on small fixture samples.
- The framework is not a complete real-world benchmark based solely on fixtures.

## 9. Phase boundary

Phase 4 stopped after the evaluation framework, tests, and this report. No Phase 5
frontend work, no real-model experiments, no network/provider calls, and no code
execution were started.

## 10. Phase 4.1 Fix 1 — Evaluation leakage guard

**Behavior implemented**
- `run_evaluation_async`/`run_evaluation` now require an explicit keyword-only `purpose` argument with **no default**: `"evaluation"` or `"tuning"`.
- `purpose="evaluation"` allows legitimate eval-split measurement runs.
- `purpose="tuning"` calls `assert_evaluation_not_used_for_tuning(dataset)` before manifest construction and before any strategy execution; eval-split tuning is rejected with a clear `ValidationError`.
- `purpose="tuning"` + dev split is allowed.
- Unknown/ambiguous purpose values are rejected (fail closed). Omitting `purpose` raises `TypeError` before strategy execution.
- The ineffective `allow_eval_split_tuning` bypass was removed; any caller passing it receives a clear `ValidationError` directing them to `purpose`.
- Run manifest config now records `purpose`; it no longer records `allow_eval_split_tuning`.
- Caller-supplied `config` cannot override reserved runner keys (`budget`, `estimate`, `counterfactual_strategy_id`, `purpose`); reserved-key overrides are rejected with `ValidationError` before strategy execution/manifest construction.
- All internal evaluation call sites/tests were updated to pass an explicit purpose; no purpose is inferred from dataset split.

**Files modified**
- `src/neuroroute/evaluation/runner.py`
- `tests/unit/test_eval_runner.py`
- `tests/unit/test_eval_report.py`
- `tests/integration/test_eval_end_to_end_fixture.py`
- `docs/PHASE4_REPORT.md`

**Tests and results**
- Focused: `tests/unit/test_eval_runner.py` → **9 passed**.
- Phase 4 eval suite: `tests/unit/test_eval_cases.py tests/unit/test_eval_graders.py tests/unit/test_eval_metrics.py tests/unit/test_eval_strategies.py tests/unit/test_eval_runner.py tests/unit/test_eval_report.py tests/integration/test_eval_end_to_end_fixture.py` → **45 passed**.
- Full offline suite: `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -p no:cacheprovider -o addopts="" -q` → **1266 passed**.

**Confirmation**
- `test_eval_split_tuning_is_rejected_before_strategy_execution` proves eval-split `purpose="tuning"` raises `ValidationError` and a spy strategy records `calls == 0`.
- `test_omitting_purpose_raises_before_strategy_execution` proves missing `purpose` raises `TypeError` with `spy.calls == 0`.
- `test_eval_split_evaluation_run_succeeds` proves legitimate eval-split evaluation still works with `purpose="evaluation"`.
- `test_reserved_config_purpose_cannot_misrepresent_tuning_run` proves `config={"purpose":"evaluation"}` cannot misrepresent a tuning run (rejected before strategy execution, `spy.calls == 0`).
- `test_manifest_records_actual_accepted_purpose` proves the manifest records the actual accepted purpose.

**Remaining limitations**
- The guard enforces the runner/API boundary; it cannot prevent out-of-band manual tuning using exported eval artifacts.
- Strategy-internal result-affecting config capture/hashing is addressed by Phase 4.1 Fix 2 below.

## 11. Phase 4.1 Fix 2 — Configuration capture and hash sensitivity

**Behavior implemented**
- Every evaluation strategy exposes an explicit `config_snapshot()` returning a JSON-safe dict. The runner requires a valid snapshot from every strategy before execution and fails closed on missing/invalid/non-JSON-safe/non-deterministically-serializable snapshots.
- Runner validates snapshot `strategy_id` and `strategy_version` match the `StrategySpec`, rejects duplicate strategy IDs before execution, and rejects caller attempts to override runner-owned `strategy_configs`.
- Strategy snapshots are captured before strategy execution and included in manifest strategy rows (`config_status="captured"`, `config=...`) and in `run_config["strategy_configs"]`, so `config_checksum` (SHA-256 of canonical JSON) is sensitive to result-affecting strategy settings.
- Reserved caller config keys now include `budget`, `estimate`, `counterfactual_strategy_id`, `purpose`, and `strategy_configs`.
- Report includes per-strategy effective configuration and distinguishes declared model/provider identity, runtime-observed model/provider identity, and unavailable identity with reason. Report states configuration/provenance does not make external model outputs fully reproducible.
- Snapshot validation rejects obvious secret-like keys (`api_key`, `apikey`, `secret`, `password`, `credential`, `authorization`, `private_key`) and does not use `str()` fallback for unsupported values (`to_jsonable`/ValidationError path).

**Configuration fields captured**
- `AlwaysCheapStrategy`: strategy_id/version/description, evidence_source, declared_model_identity, declared_provider_identity.
- `ConfidenceThresholdStrategy`: strategy_id/version/description, evidence_source, threshold, below_threshold_action, confidence_source (`fixture_self_report`), confidence_score_type (`uncalibrated_heuristic`), confidence_calibration_status (`none`), declared_model_identity, declared_provider_identity.
- `NeuroRouteXAdaptiveStrategy`: strategy_id/version/description, evidence_source, accept_rate (full `RateEstimate` provenance including rate_type/calibration_status/sample_size/note), policy (all `AdaptivePolicy` fields), executor (`timeout_s`, `max_answer_chars`), registry (`planning_estimate_version`, normalized offers including challenger/version/task/availability/reason/planning_cost/cost_basis/latency_basis/p_pass_given_correct/p_fail_given_wrong), coordinator_version, declared_model_identity, declared_provider_identity.

**Example manifest configuration (shape)**
```json
{
  "strategies": [
    {
      "strategy_id": "confidence_threshold",
      "version": "v1",
      "description": "...",
      "config_status": "captured",
      "config": {
        "strategy_id": "confidence_threshold",
        "strategy_version": "v1",
        "threshold": 0.65,
        "below_threshold_action": "abstain",
        "confidence_source": "fixture_self_report",
        "confidence_score_type": "uncalibrated_heuristic",
        "confidence_calibration_status": "none",
        "evidence_source": "simulated_fixture_output",
        "declared_model_identity": {"status": "unavailable", "reason": "declared_model_identity_not_provided"},
        "declared_provider_identity": {"status": "unavailable", "reason": "declared_provider_identity_not_provided"}
      }
    }
  ],
  "config": {
    "budget": {"max_usd": 1.0, "max_ms": 5000},
    "estimate": {"usd": 0.05, "latency_ms": 100},
    "counterfactual_strategy_id": "confidence_threshold",
    "purpose": "evaluation",
    "strategy_configs": {"confidence_threshold": {"...": "same snapshot"}}
  },
  "config_checksum": "sha256:..."
}
```

**Files modified**
- `src/neuroroute/evaluation/strategies.py`
- `src/neuroroute/evaluation/runner.py`
- `src/neuroroute/evaluation/artifacts.py` (no logic change required; existing hash covers config containing strategy_configs)
- `src/neuroroute/evaluation/report.py`
- `tests/unit/test_eval_runner.py`
- `tests/unit/test_eval_report.py`
- `docs/PHASE4_REPORT.md`

**Tests and results**
- Focused: `tests/unit/test_eval_runner.py` → **20 passed**.
- Phase 4 eval suite: `tests/unit/test_eval_cases.py tests/unit/test_eval_graders.py tests/unit/test_eval_metrics.py tests/unit/test_eval_strategies.py tests/unit/test_eval_runner.py tests/unit/test_eval_report.py tests/integration/test_eval_end_to_end_fixture.py` → **56 passed**.
- Full offline suite: `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -p no:cacheprovider -o addopts="" -q` → **1277 passed**.

**Hash-sensitivity confirmations**
- `test_different_confidence_thresholds_produce_different_checksums`
- `test_different_adaptive_policy_settings_produce_different_checksums`
- `test_different_accept_rate_estimates_produce_different_checksums`
- `test_different_executor_and_challenger_settings_produce_different_checksums` (executor timeout and challenger planning setting)
- `test_identical_configurations_produce_identical_checksums`
- `test_caller_config_cannot_override_strategy_configs`
- `test_missing_strategy_snapshot_rejected_before_execution`
- `test_non_json_safe_snapshot_rejected`
- `test_duplicate_strategy_ids_rejected`
- `test_manifest_and_report_contain_effective_strategy_configurations`
- `test_secrets_and_runtime_objects_are_never_included`

**Unresolved configuration gaps / limitations**
- Declared model/provider identity is captured only when explicitly supplied by strategy construction; runtime-observed model/provider IDs are reported separately from case results. External model/provider behavior is not fully reproducible from config alone.
- AlwaysCheap/ConfidenceThreshold strategies do not capture full orchestrator/provider internal configuration beyond declared identity and evidence source; provider/model identity should be passed explicitly when known.
- Secret detection is a defensive key-name guard, not a complete data-loss-prevention system. Snapshots must still be constructed to avoid secrets.
- No protected Phase 1/2/3 decision/execution behavior was modified; NeuroRouteX snapshot reads executor/registry/policy through existing public/read-only attributes.

**Confirmation**
- Protected Phase 1/2/3 modules were not modified.
- No Git operations were run.
- No network calls, Gemini calls, paid provider calls, or candidate code execution occurred.
