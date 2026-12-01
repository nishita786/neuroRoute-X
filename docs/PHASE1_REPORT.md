# Phase 1 Report — Core Domain and Decision Engine

**Date:** 2026-12-01
**Scope:** Phase 1 of `docs/HACKATHON_IMPLEMENTATION_BLUEPRINT.md`, as approved
**Status:** Phase 1 complete; Phase 1.1 (§9) and Phase 1.2 (§10) corrections applied. Awaiting review before Phase 2.
**Model calls:** none · **Packages installed:** none · **Network calls:** none
**Benchmark results:** none claimed

---

## 1. What was built

A dependency-free core that turns evidence + a priced action set + a remaining
budget into an auditable accept / repair / escalate / abstain decision.

Not built (by instruction): providers, generation, challenge engines, code
execution, storage infrastructure, FastAPI, UI, model calls.

---

## 2. Environment observed

| Item | Value |
| --- | --- |
| OS / CPU | macOS, Apple M2, 8 GB RAM |
| Python | 3.12.7 |
| pytest | 9.0.3 (already installed, not installed by this phase) |
| pydantic | 2.12.5 (already installed; not imported by the core) |
| ruff | not installed — lint not run |
| Docker / Ollama | not installed |

The local pytest installation auto-loads an unrelated broken global plugin
(`openmetadata`), so the run command disables third-party plugin autoload. This
is an environment workaround, not a project requirement.

---

## 3. Files created

### 3.1 Project and package

| File | Responsibility |
| --- | --- |
| `pyproject.toml` | Package metadata; **zero runtime dependencies**; pytest/ruff config. Provider deps are declared only when their phase is approved. |
| `.gitignore` | Keeps secrets, data, artifacts, caches and virtualenvs out of git. |
| `src/neuroroute/__init__.py` | Package version only; no side effects. |
| `src/neuroroute/errors.py` | `NeuroRouteError`, `ValidationError`, `BudgetExceeded` (with over-budget amounts). |

### 3.2 Domain

| File | Responsibility |
| --- | --- |
| `src/neuroroute/domain/__init__.py` | Package marker. |
| `src/neuroroute/domain/enums.py` | `TaskType`, `Action`, `ModelTier`, `AnswerStage`, `EvidenceStatus`, `ScoreType`, `CalibrationStatus`, `LabelSource`, `LabelStrength`, `EpisodeStatus`, `DecisionReason`. Stable string values for persistence. |
| `src/neuroroute/domain/models.py` | Frozen, slotted schemas: `Budget`, `CostEstimate`, `ModelRef`, `RequestContext`, `Answer`, `RateEstimate`, `EvidenceItem`, `CandidateEvaluation`, `Decision`, `Outcome`, `CostRecord`, `Episode`; `SCHEMA_VERSION = "1.0"`. |
| `src/neuroroute/domain/scoring.py` | Pure math: expected utility, abstain utility, budget feasibility checks. No I/O. |
| `src/neuroroute/domain/serialization.py` | Canonical JSON projection (enums → values, dataclasses → mappings) for the future JSONL log; rejects unknown/non-finite values. |

### 3.3 Controller

| File | Responsibility |
| --- | --- |
| `src/neuroroute/controller/__init__.py` | Package marker. |
| `src/neuroroute/controller/budget.py` | `BudgetState` ledger: remaining USD/ms, feasibility, reserve, reconcile. Invariants forbid overspend. |
| `src/neuroroute/controller/decision.py` | `DecisionPolicy`, `ActionOffer`, `decide()`. Guard precedence, utility ranking, `tau_gain` hysteresis, budget filter, abstention, deterministic tie-breaks, propensity/policy version. |

### 3.4 Tests

| File | Responsibility |
| --- | --- |
| `tests/unit/test_scoring.py` | Formula exactness, extremes, invalid inputs, exact-budget feasibility, per-dimension violations. |
| `tests/unit/test_budget.py` | Reserve/reconcile, zero budget, exact budget, overspend rejection, invalid states. |
| `tests/unit/test_models.py` | Rate-provenance contract, evidence bounds/authority, outcome rescued/damaged truth table, decision invariants, schema version, serialization projection. |
| `tests/unit/test_decision.py` | Guard behaviour, intervention economics, budget and latency blocking, abstention, ties, duplicates, determinism, 200-scene randomized invariants. |
| `tests/unit/test_serialization.py` | Canonical JSON, enum projection, non-finite rejection. |
| `tests/unit/test_purity.py` | Subprocess import audit: domain/controller load no FastAPI, LangGraph, HTTP, provider SDK, pydantic, NumPy or scikit-learn. |

### 3.5 Documentation updated (not research claims)

| File | Change |
| --- | --- |
| `AGENTS.md` | §0 phase gate updated from "Phase 0" to "Phase 1 approved scope", per its own instruction to keep the gate current. |
| `README.md` | Status block, roadmap row, development commands and repository map updated to reflect Phase 1. No research claim changed. |

No existing research document (`RESEARCH_PROBLEM.md`, `TECHNICAL_ARCHITECTURE.md`,
`EXPERIMENT_PLAN.md`, `PROJECT_STRUCTURE.md`, `OPEN_DECISIONS.md`,
`HACKATHON_IMPLEMENTATION_BLUEPRINT.md`) was modified.

---

## 4. Key design decisions

### 4.1 Stdlib dataclasses instead of pydantic in the core

**Deviation from the blueprint**, which named pydantic for schemas. pydantic is
already installed, but Phase 1 forbids installing anything, and the architecture
requires the decision core to be independent of infrastructure. Frozen
dataclasses with explicit `__post_init__` validation achieve the same guarantees
with zero imports, and the purity test enforces it. Pydantic can still be used
at the API boundary in Phase 7 without touching the core.

### 4.2 The rate-provenance contract is structural, not advisory

`RateEstimate` refuses to exist in an incoherent state:

- `empirical_group_rate` **requires** `sample_size >= 1` and
  `calibration_status = NONE`;
- `calibrated_probability` **requires** `calibration_status = CALIBRATED`;
- `verifier_score` and `bandit_statistic` are rejected as success rates;
- `EvidenceItem.score` accepts only `verifier_score`.

This means the controller physically cannot present an empirical group rate as
a calibrated probability. `Decision` records `rate_type`, `calibration_status`
and `sample_size` for every non-abstain candidate.

### 4.3 Guard precedence

Order of evaluation in `decide()`:

1. authoritative verifier PASS (score ≥ `guard_min_score` or no score) and no
   authoritative FAIL/ERROR → **accept**, even if the prior rate is 0 and even
   if abstention would score higher;
2. budget feasibility filter (hard);
3. best feasible intervention must beat acceptance by more than `tau_gain`;
4. abstain wins only if it beats the chosen action.

Rationale: a demonstrated-correct answer must not be discarded because a prior
is pessimistic or because escalation is affordable. This is the direct
implementation of the brief's "avoid harmful escalation" requirement.

### 4.4 Reject is not a scored action

`Action.REJECT` exists for a future deterministic safety pre-gate. It is not
accepted as an `ActionOffer`, never appears in candidates, and is never compared
against accuracy or cost.

### 4.5 Budget is a hard filter with reservation

`BudgetState` cannot be constructed above budget, `reserve()` raises
`BudgetExceeded` rather than clamping, and `reconcile()` re-checks the budget
after replacing an estimate with measured cost. Zero-cost interventions remain
allowed under a zero-USD budget (free tier), but latency is still constrained.

### 4.6 Utility defaults are provisional

`DecisionPolicy` defaults (`V=1`, `W=3`, `lambda_usd=100`,
`lambda_ms=0.00005`, `tau_gain=0.05`, `abstain_penalty=0.05`) are **design
parameters**, not measured values. They are stored on every decision through
`policy_version`. They must be fixed on the dev split before any evaluation
claim.

---

## 5. Test results (actual)

> Phase 1 baseline: **98 passed**. Phase 1.1: **118**. Phase 1.2: **165** — see
> §9.5 and §10.4 for the current breakdown. The Phase 1 figures below are
> retained as a historical record.

Command:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest --tb=short
```

Observed output:

```
........................................................................ [ 73%]
..........................                                               [100%]
98 passed in 0.21s
```

(A repeat run: `98 passed in 0.13s`. Timing is machine-dependent and is not a
performance claim.)

Breakdown (collected):

| File | Tests |
| --- | --- |
| `test_decision.py` | 33 |
| `test_models.py` | 32 |
| `test_scoring.py` | 16 |
| `test_budget.py` | 10 |
| `test_serialization.py` | 5 |
| `test_purity.py` | 2 |
| **Total** | **98** |

Timing is machine-dependent and is not a performance claim.

### 5.1 Behaviours covered

- Utility formula exactness and monotonicity at `r = 0` and `r = 1`.
- Rejection of NaN, negative, out-of-range and zero-signal inputs.
- Exact-budget acceptance; per-dimension (USD/ms) budget violations.
- Reserve/reconcile arithmetic; overspend and underspend errors.
- Empirical-rate support requirement; calibrated/empirical confusion rejected.
- Verified-correct guard: fires on authoritative PASS; ignores
  non-authoritative PASS, low-score PASS and INCONCLUSIVE; is blocked by
  authoritative FAIL; overrides abstention; can be disabled.
- Intervention selection: escalation, repair, gain threshold, utility ties.
- Budget-blocked escalation flagged with `budget_exhausted=True`.
- Abstention when no action beats the abstain penalty.
- Duplicate offers and non-intervention offers rejected.
- Determinism across repeated calls and 200 pseudo-random scenes, including
  budget-adherence invariants.
- JSONL projection: stable enum strings, schema version, non-finite rejection.
- Import purity of the domain and controller.

### 5.2 Not run (honest gaps)

- `ruff` / `mypy`: not installed; style and static typing were not verified by
  tooling. `python3 -m compileall src` succeeded.
- No coverage measurement (`pytest-cov` not used).
- No property-based testing library; the randomized invariant test uses a fixed
  seed and 200 hand-rolled cases.

---

## 6. Known limitations of the Phase 1 engine

1. **Evidence only affects the guard.** The accept/repair/escalate success
   rates are supplied by the caller. Mapping evidence (PASS/FAIL/INCONCLUSIVE)
   to group rates is Phase 4/5 work (`evidence_prior` / `features`). Until then,
   a caller could pass an accept rate that contradicts the evidence, and the
   engine would not object.
2. **The abstain threshold is a policy consequence, not a bug.** With
   `W/V = 3` and `abstain_penalty = 0.05`, acceptance must have roughly
   `r > 0.6` to beat abstention. That is intended risk aversion, but it means
   accuracy reporting must always be paired with coverage.
3. **`sample_size >= 1` is a schema floor, not a statistical standard.** A
   rate backed by one observation is valid by schema but meaningless in
   practice. A minimum support threshold (e.g. 30 observations per cell) must
   be enforced before training/serving; not implemented in Phase 1.
4. **No calibration exists.** Nothing in the MVP may be called a probability.
5. **Utility weights are unvalidated defaults.** No experiment has been run to
   choose them.
6. **No safety pre-gate yet.** `REJECT` is only an enum value.
7. **`Decision.propensity` is always 1.0**, because the policy is
   deterministic. This satisfies the logging invariant but does not enable
   off-policy evaluation, and must not be presented as if it does.

---

## 7. Unresolved decisions after Phase 1

Extend `docs/OPEN_DECISIONS.md` after review. New IDs continue from D36.

| ID | Question | Recommendation | Blocks |
| --- | --- | --- | --- |
| **D37** | Confirm stdlib dataclasses for the core, pydantic only at API boundaries? | Yes; keeps core install-free and testable | Phase 2 |
| **D38** | Should an authoritative PASS always override abstention (current behaviour)? | Yes for math/code where the checker is sound; revisit for noisy verifiers | Phase 3 |
| **D39** | Minimum support before an empirical group rate may be used in a decision (schema allows 1)? | 30 observations per (task, evidence state, action) cell, else fall back to a documented prior and mark it | Phase 4/5 |
| **D40** | Which challengers are allowed to set `authoritative=True`? | Only `math_symbolic` and `code_executor` after their soundness tests; never a self-consistency check | Phase 3 |
| **D41** | Final utility weights (`V`, `W`, `lambda_usd`, `lambda_ms`, `tau_gain`, `abstain_penalty`)? | Fix on dev split; report at `W/V ∈ {1, 3}`; log per run | Phase 6 |
| **D42** | Should abstention count as an incorrect answer or as a separate coverage decision in the results table? | Report accuracy **and** coverage; never fold abstention into accuracy silently | Phase 6 |

Also still open from earlier: **D31** (model access) and **D9** (sandbox), both
required before Phase 2/3 work can be accepted.

New decisions from the Phase 1.1 pass: **D43–D45** in §9.8.

---

## 8. Stop point

Phase 1 and its Phase 1.1 correction pass are complete. No provider is
configured, no model has been called, no dataset loaded, no UI exists, and no
performance number has been produced.

Awaiting review before Phase 2 (model-provider abstraction).

---

## 9. Phase 1.1 correction pass

**Date:** 2026-12-01
**Scope:** four approved corrections. No new architecture, providers, API calls,
packages, storage, UI or research claims.
**Expected-utility formula:** unchanged.

### 9.1 Budget reconciliation

The previous ledger accepted an arbitrary `CostEstimate` at reconciliation, so a
caller could "release" budget that had never been reserved. It now tracks
reservations explicitly.

| Change | Behaviour |
| --- | --- |
| `Reservation` record | Immutable `(reservation_id, estimate)` pair; IDs are deterministic (`res-1`, `res-2`, …) from a per-ledger counter, so tests and replays are stable. |
| `BudgetState.reservations` | Immutable tuple of open reservations. `spent_usd`/`spent_ms` remain *committed* amounts (settled actual + open reservations); `remaining_*` already excludes reservations. |
| `reserve(estimate)` | Returns `(new_state, reservation_id)`. Rejects unaffordable estimates with `BudgetExceeded`. |
| `reconcile(reservation_id, actual)` | Looks up the ID, replaces that reservation with measured cost, and removes it. Unknown, fabricated, or already-settled IDs raise `ReservationNotFound`. |
| Measured overspend | Raises `BudgetExceeded` carrying `actual_usd`, `actual_ms`, `usd_over`, `ms_over`, `reservation_id`, and an explicit "must be logged" message. No clamped state is returned; the reservation remains open on the pre-call state. |

Immutability and determinism are preserved: every operation returns a new
`BudgetState`; no clock, UUID or randomness is involved.

Tests added/updated in `tests/unit/test_budget.py`: unreserved reconciliation,
valid reconciliation, duplicate reconciliation, fabricated ID, actual overspend
(including assertion that the error exposes the real spend), settling one of
several reservations, releasing unused reservation budget, deterministic IDs,
and constructor consistency checks.

**Not hidden:** the ledger never constructs a state whose spend exceeds the
budget. An actual overspend surfaces as an exception with the measured amount,
so it can be logged; it is never silently clamped to the budget.

### 9.2 Authoritative evidence and the trust boundary

`EvidenceItem.authoritative` is now validated as a **strict bool**. `1`, `0`,
`"true"`, `"false"` and `None` are rejected. Truthiness is not trust.

The trust boundary is documented in the `EvidenceItem` docstring:

- `authoritative=True` may only be set by **trusted server-side checker
  configuration** (a future challenger registry), never by model output,
  request JSON, retrieved text or any other untrusted source.
- Phase 1 has no registry, so this is a **contract, not an enforced
  provenance check**. Any in-process caller can still construct the dataclass
  with `authoritative=True`; the type system prevents malformed values, not
  malicious construction.

**Interface contract for the future registry (Phase 3):**

1. A static, server-side allowlist maps challenger IDs to authority
   (`math_symbolic`, `code_executor` candidates after soundness tests).
2. The registry, not the challenger, sets `authoritative` when it builds
   `EvidenceItem`; challengers return status/detail only.
3. Provider adapters return text and usage only; they never construct evidence.
4. The `POST /v1/infer` request schema must not accept evidence items or
   authority flags; evidence is generated server-side.
5. Self-consistency checks and LLM judges are never authoritative.

**Preserved PASS semantics.** A trusted PASS with `score=None` still triggers
the verified-correct guard. This is safe because authority is carried by the
trusted boolean, not by the score; when a score is present it must clear
`guard_min_score`, and when absent the checker simply emitted no numeric detail.
This is tested at model level and at decision level.

**Conflicting authoritative evidence.** An authoritative `FAIL` or `ERROR`
blocks the guard. An authoritative `INCONCLUSIVE` does not, because it is the
absence of a verdict rather than a contradiction, and an authoritative
`UNAVAILABLE` does not either, because "the checker did not run" is not evidence
that the answer is wrong — imputing a failure there would violate the rule that
challenger failure is never evidence. All four cases are tested explicitly.

The `ERROR`/`UNAVAILABLE` asymmetry (a checker that ran and broke blocks, one
that never ran does not) is a deliberate but provisional choice, recorded as
open decision **D46**.

### 9.3 Rate terminology

Documentation was corrected; no formula or behaviour changed.

- `RateEstimate` now states that the numeric field is a generic rate whose
  meaning comes from `rate_type`: empirical group rate (frequency on a described
  sample, requires `sample_size`), uncalibrated heuristic (no calibration
  artifact), or calibrated probability (only with
  `calibration_status = CALIBRATED`).
- `CandidateEvaluation` warns that `success_rate` is a calibrated probability
  **only** when its `rate_type` says so.
- `expected_utility` states that it is provenance-agnostic and performs no
  calibration; the formula is deliberately unchanged.

### 9.4 Evidence behaviour

A new parametrized test feeds identical supplied rates while varying evidence
status across `FAIL`, `INCONCLUSIVE`, `UNAVAILABLE` and non-authoritative
`PASS`. The chosen action and every candidate's expected utility are identical
in all cases. This demonstrates, rather than hides, the current limitation.

`decision.py` now documents that evidence affects only the verified-correct
guard in Phase 1. Mapping evidence to `empirical_group_rate` values is Phase 4/5
work and is **not implemented**.

### 9.5 Test results (Phase 1.1)

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest --tb=short
```

Observed:

```
........................................................................ [ 61%]
..............................................                           [100%]
118 passed in 0.16s
```

| File | Tests |
| --- | --- |
| `test_budget.py` | 17 |
| `test_decision.py` | 40 |
| `test_models.py` | 38 |
| `test_scoring.py` | 16 |
| `test_serialization.py` | 5 |
| `test_purity.py` | 2 |
| **Total** | **118** |

Timing is machine-dependent and is not a performance claim. `ruff`/`mypy` are
still not installed, so lint and static typing remain unverified by tooling.

### 9.6 Files modified in Phase 1.1

| File | Change |
| --- | --- |
| `src/neuroroute/errors.py` | Added `ReservationNotFound`; `BudgetExceeded` now carries reservation ID and measured actual spend. |
| `src/neuroroute/controller/budget.py` | Immutable reservation tracking; `reserve` returns a deterministic ID; `reconcile` requires and consumes it; overspend surfaced with actuals. |
| `src/neuroroute/domain/models.py` | Strict bool validation for `authoritative`; trust-boundary documentation; rate-provenance docstrings; `score=None` rationale. |
| `src/neuroroute/domain/scoring.py` | Clarified that `success_rate` is provenance-agnostic; formula untouched. |
| `src/neuroroute/controller/decision.py` | Documented the Phase 1 evidence limitation; no logic change. |
| `tests/unit/test_budget.py` | Rewritten for the reservation lifecycle plus overspend/duplicate/unreserved cases. |
| `tests/unit/test_models.py` | Strict-bool and `score=None` evidence tests. |
| `tests/unit/test_decision.py` | Conflicting-evidence and evidence-invariance tests. |
| `docs/PHASE1_REPORT.md` | This section and status updates. |

No research document, API surface, provider, package, storage or frontend was
added or modified.

### 9.7 Remaining limitations

1. **Authority provenance is not enforced in Phase 1.** Only the type is
   validated. A trusted registry must own construction of `EvidenceItem` in
   Phase 3; until then, `authoritative=True` is an in-process programming
   contract.
2. **Overspend is surfaced but not persisted.** The exception carries the real
   spend, but there is no audit sink yet (Phase 5). A caller that catches and
   discards the exception would still hide the overspend; the contract requires
   logging, and the API layer must never swallow it.
3. **Reservation IDs are in-memory only.** They are not serialized into the
   JSONL episode log yet; persistence is Phase 5 work.
4. **Evidence still does not feed utility rates.** Only the guard uses evidence.
   This is demonstrated by test, not implied otherwise.
5. **`sample_size >= 1` remains a schema floor**, not a statistical standard.
6. **No calibrated probabilities exist**, and no calibration claim is made.
7. **Utility weights and `tau_gain` remain provisional.**

### 9.8 New unresolved decisions

| ID | Question | Recommendation | Blocks |
| --- | --- | --- | --- |
| **D43** | When is the authoritative allowlist introduced, and who owns it? | Phase 3 challenger registry; static server-side config; only objectively checkable challengers | Phase 3 |
| **D44** | On measured overspend, should the request fail or return the answer with an audited overspend record? | Return the answer, persist an `overspend` event; never clamp, never silently continue | Phase 5 |
| **D45** | Are reservation IDs persisted in the episode log? | Yes, with reserve/settle events, so cost accounting is reconstructible | Phase 5 |
| **D46** | Should an authoritative `ERROR` block the guard while an authoritative `UNAVAILABLE` does not? | Keep the asymmetry: an errored checker produced a verdict failure, an unavailable one produced no verdict. Revisit when the registry defines required checkers per task | Phase 3 |

---

## 10. Phase 1.2 correction pass

**Date:** 2026-12-01
**Scope:** targeted input validation and documentation. No change to the utility
formula, default policy weights, or guard semantics.

### 10.1 Controller validation

- `_prefer()` now documents that ties are broken by a fixed action priority
  (`ACCEPT < REPAIR < ESCALATE < ABSTAIN`), not by comparing actual cost or
  latency. The code is unchanged.
- `decide()` rejects a `policy` that is neither `None` nor a `DecisionPolicy`.
  A falsy non-policy (e.g. `0`, `False`) is no longer silently replaced by the
  default policy.
- `decide()` rejects evidence sequences containing anything but `EvidenceItem`,
  and non-iterable evidence. Evidence is materialised once, so a generator can
  no longer be half-consumed by the two guard scans.
- `DecisionPolicy` validates `guard_enabled` as a strict `bool` and
  `guard_min_score` as a finite numeric value in `[0, 1]`, rejecting booleans.

### 10.2 Domain validation

- `RateEstimate` requires `sample_size` to be a genuine positive integer for
  `empirical_group_rate`; booleans, fractional values and numeric strings are
  rejected. The same contract applies through `CandidateEvaluation`.
- `EvidenceItem.latency_ms` rejects booleans (which are `int` subclasses).
- `Decision.candidates` must be a tuple of `CandidateEvaluation` objects with no
  repeated action.
- `EvidenceItem.detail` is documented as **shallowly** immutable: the top-level
  mapping is frozen, nested containers are not.

### 10.3 Budget documentation

`BudgetState.reserve()` now documents that reservation IDs are deterministic
per-ledger counters and must not be merged across independently forked states.
The immutable reservation/reconciliation design is unchanged.

### 10.4 Test results (Phase 1.2)

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -p no:cacheprovider
```

Observed:

```
........................................................................ [ 43%]
........................................................................ [ 87%]
.....................                                                    [100%]
165 passed in 0.19s
```

| File | Tests |
| --- | --- |
| `test_decision.py` | 69 |
| `test_models.py` | 55 |
| `test_budget.py` | 18 |
| `test_scoring.py` | 16 |
| `test_serialization.py` | 5 |
| `test_purity.py` | 2 |
| **Total** | **165** |

`python3 -m compileall -q src` succeeded. `ruff`/`mypy` remain uninstalled.

### 10.5 Remaining limitations after Phase 1.2

1. `EvidenceItem.detail` is shallowly immutable; deep freezing is deferred to
   the persistence/JSON-safety work.
2. Deterministic reservation IDs collide across independent forks by design;
   merging forked histories is unsupported (and rejected by the constructor).
3. Evidence still does not influence utility rates; only the guard uses
   evidence.
4. Authority provenance remains a contract, not an enforcement, until the
   Phase 3 registry exists.
5. `sample_size >= 1` is still a schema floor, not a statistical standard.
6. Lint and static typing were not run because the tools are not installed.
