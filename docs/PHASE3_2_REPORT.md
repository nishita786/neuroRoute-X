# Phase 3.2 report — challenger registry, challenge executor, post-challenge policy, single-challenge episode

**Status:** implemented and unit-tested; verified offline. No live provider call,
no network request, no code execution, no billing activation. Phase 4 has not
been started.

**Scope approved by the maintainer:** the four new modules below, package
docstrings/exports for them, tests, and this report. No Phase 1, 2.2, 2.3 or 3.1
source module was modified.

---

## 1. What was added

| File | Contents |
| --- | --- |
| `src/neuroroute/challengers/registry.py` | `ChallengerRegistry`, `ChallengeOffer`, `ChallengeOfferStatus`, `RegisteredChallenger`, `ChallengeAvailability`, `default_registry()`, `EvidenceProjector`, `project_evidence()`, `TRUSTED_CHECKERS` |
| `src/neuroroute/challengers/__init__.py` | re-exports the Phase 2.3 and Phase 3.2 challenger API |
| `src/neuroroute/execution/challenge.py` | `ChallengeExecutor`, `ChallengeExecutionResult`, `ChallengeFailure`, `ChallengeFailureCode`, `ChallengeBudgetStatus` |
| `src/neuroroute/controller/post_challenge.py` | `apply_post_challenge()`, `PostChallengeOutcome`, `PostChallengeAction`, `PostChallengeReason` |
| `src/neuroroute/execution/episode.py` | `AdaptiveEpisodeCoordinator`, `AdaptiveEpisodeResult`, `EpisodeAction`, `EpisodeReason` |
| `src/neuroroute/controller/__init__.py`, `src/neuroroute/execution/__init__.py` | docstrings only; no eager re-exports, so importing a controller or execution module still does not construct a provider, a challenger or a registry |
| `tests/unit/test_challenger_registry.py` | 23 tests |
| `tests/unit/test_evidence_projection.py` | 23 tests |
| `tests/unit/test_challenge_executor.py` | 30 tests |
| `tests/unit/test_post_challenge.py` | 30 tests |
| `tests/unit/test_adaptive_episode.py` | 35 tests |
| `tests/integration/test_adaptive_episode_integration.py` | 4 tests |

`TRUSTED_CHECKERS` ships empty, so every projected `EvidenceItem` is
non-authoritative. Nothing in this phase produces a proof, a calibrated
correctness probability, or an authoritative verification claim.

---

## 2. Registry and evidence projection

- The registry is **static source data**: no discovery, no plugins, no dynamic
  import, no filesystem or network lookup, no per-call challenger construction.
- Entries are validated against their offer at construction: the challenger name
  and version must match, and the challenger must report `applies_to(task_type)`.
- `offers_for()` and `status_for()` expose **all** offers, including unavailable
  ones, for audit. `available_offers()` is the only source of selectable options,
  and the execution layer builds the controller's `ChallengeOption`s from it.
- The `code_benchmark` challenger is registered but `UNAVAILABLE` with reason
  `code_execution_not_enabled`. It is therefore never offered to the controller;
  its only shipped runner remains `UnavailableRunner`.
- `EvidenceProjector` is the only place that sets `EvidenceItem.authoritative`.
  It copies the checker's `detail`, adds `challenger_version`, and never converts
  a verifier score into a rate. A PASS is a checker verdict, not proof.
- A challenger whose USD cost is not known by construction is rejected when the
  offer is built, because `CostEstimate` has no "unknown" representation and the
  ledger reconciles all-or-nothing.

## 3. Challenge executor

One already-selected verifier runs under a hard ledger and a cooperative
deadline.

- **Reservation before invocation, one reconciliation after.** The measured
  actual cost is a complete `CostEstimate` (elapsed time is measured; the local
  marginal API cost is known to be zero by construction).
- **Oversize gate.** An answer longer than `max_answer_chars` (default
  `200_000`) is rejected *before* any reservation or invocation, producing
  `budget_status=REJECTED`, `failure.code=INPUT_TOO_LARGE` and
  `verification_status=UNAVAILABLE`.
- **Budget gate.** An infeasible estimate or a refused reservation also produces
  `REJECTED` without invoking the verifier.
- **Overspend is preserved.** If `reconcile` refuses the measured actual, the
  pre-settlement ledger is kept, the reservation stays open,
  `budget_status=OVERSPEND` records the overage, and any verdict is still
  reported. `COST_OVERSPEND` is never hidden behind a successful verdict.
- **Timeout classification.** `asyncio.wait_for` is cooperative, not preemptive:
  a coroutine that never yields cannot be interrupted. The executor measures
  wall-clock time independently and sets `deadline_exceeded=True` when a
  non-yielding verifier returns after the deadline; it does not claim hard
  preemption. A `TimeoutError` raised *by the challenger* is classified as
  `CHECKER_ERROR`, not as an executor deadline. A challenger that suppresses
  cancellation is detected and its verdict is discarded
  (`CANCELLATION_SUPPRESSED`, `evidence=None`); it is never trusted as a success.
- Failures produce `UNAVAILABLE`, never `PASS`. `INVALID_RESULT` emits no
  evidence at all.
- The shipped `OPEN_UNKNOWN_COST` settlement path is defensive only: the registry
  cannot admit an unknown-cost challenger, so it is unreachable through
  `default_registry()`.

## 4. Post-challenge policy

Pure function; no I/O, no second controller call, no evidence-to-rate conversion.

| Verdict | Action | Recorded reason | Acceptance basis |
| --- | --- | --- | --- |
| `PASS` | `ACCEPT` | `accept_non_authoritative_checker_pass` | `non_authoritative_checker_pass` |
| `FAIL` | `ABSTAIN` | `abstain_contradicted_by_challenge` | none |
| `INCONCLUSIVE` / `UNAVAILABLE` | baseline comparison (`U_abstain > U_accept + EPS` → `ABSTAIN`, else `ACCEPT`) | `*_baseline_fallback` | `baseline_accept_rate` on accept |

- A PASS acceptance carries `proof=False`, `verification_authoritative=False`,
  `correctness_claim=None` and the note `checker_pass_is_not_proof`. These are
  real fields, not derived properties, so they survive JSON serialization.
- A FAIL is never silently accepted, regardless of the baseline rate.
- No verdict is never treated as a passing signal; it falls back to the same
  accept-versus-abstain comparison `decide_adaptive` uses (accept wins ties).
- A budget violation is orthogonal to the verdict: the action is unchanged, but
  `budget_violation`, the overage, and the note `budget_violation_recorded` are
  preserved.
- Evidence with `status=ERROR`, evidence claiming authority, or a PASS/FAIL
  status without evidence fails loudly with `ValidationError`.

## 5. Episode coordinator

A single straight-line method:

1. `generate_initial` through the existing orchestrator;
2. if generation did not succeed → degraded result, **no** adaptive decision;
3. otherwise `decide_adaptive` is called exactly once;
4. `ACCEPT`/`ABSTAIN` → return immediately, no challenge;
5. `CHALLENGE` → resolve the identity in the static registry (registered,
   available, offered for this task type), run the challenge executor **once**,
   directly awaited with no extra timeout wrapper;
6. apply the post-challenge policy and return the auditable record.

Additional guarantees:

- The controller's chosen identity is re-resolved in the registry, so a tampered
  or stale decision cannot reach an unregistered verifier.
- The verification context must describe the same query and task type as the
  request, and the completion's `finish_reason` is injected into the context (a
  contradicting caller value fails loudly). A `LENGTH` answer is therefore never
  verified as if it were complete.
- The initial call's ledger state is handed to the executor; the final ledger is
  whatever the last step accepted. `open_reservation_ids` is always reported.
- `degraded` means "a layer failed and the episode fell back": an initial
  generation failure/overspend, or a challenge failure. It is kept separate from
  `controller_degraded`, which reports the adaptive controller's own
  uncalibrated-rate warning.
- An initial overspend keeps the answer (the work happened) but returns
  `degraded=True`, `budget_violation=True`, no decision and no challenge.

---

## 6. Test evidence

Commands run from the repository root:

```
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q
→ 1219 passed

python3 -m mypy <new modules and new tests>
→ Success: no issues found in 11 source files
```

The suite grew from 1075 to 1219 tests (+144). All are offline: no network, no
API key, no subprocess, no code execution, no clock or random dependence.

`ruff` is not installed in this environment, so `ruff check` and
`ruff format --check` were **not** run. Line length was checked mechanically
against the configured 100-character limit for every new and changed file; no
line exceeds it.

### Pre-existing mypy errors (disclosed, not fixed)

`mypy src/neuroroute` still reports errors in older modules that this phase was
not allowed to modify: `domain/models.py`, `challengers/benchmarks.py`,
`challengers/code_benchmarks.py`, `challengers/code_runner.py`,
`challengers/code_extraction.py`, `challengers/base.py`, `challengers/code.py`,
`providers/fake.py`, `execution/results.py`. They are pre-existing, they do not
involve Phase 3.2 code, and the new modules type-check cleanly.

---

## 7. Limitations (what this phase does not show)

1. **No performance, accuracy, cost-saving or latency claim.** Every number in
   the tests is a fixture or a configured constant.
2. **Planning latency is configured, not measured.** Math is charged `5 ms` and
   code `25 ms` under `planning_estimate_version="phase3.2-provisional-v1"` with
   `latency_basis="configured_provisional_estimate"`. These are provisional
   design values and must be reviewed before any performance statement.
3. **Priors are uncalibrated heuristics.** `p_pass_given_correct = 0.9`,
   `p_fail_given_wrong = 0.9`, `sample_size=None`. There is no calibration
   artifact; the controller's `degraded` flag reports this.
4. **No authoritative checker exists.** `TRUSTED_CHECKERS` is empty, so a PASS
   is a non-authoritative checker verdict. It is not proof and not a calibrated
   correctness probability.
5. **Timeout handling is cooperative.** A verifier that blocks the event loop
   cannot be preempted; the executor reports an overrun instead of claiming it
   stopped the work. The shipped math verifier is synchronous inside its
   `async def` and always completes this way.
6. **The code challenger is unselectable.** No sandbox, runner or execution
   capability was added. `UnavailableRunner` remains the only shipped runner.
7. **Single challenge, no loop.** No repair, escalation, hysteresis, retry,
   termination policy, or learning from outcomes is wired in.
8. **The shipped fakes are fixtures.** Fake runners and fake challengers in the
   tests are simulated outcomes, never real benchmark execution.
9. **Overage convention.** The existing ledger reports the overage against the
   declared budget for the total spend, not against the reservation. The report
   and tests use that definition unchanged.
10. **`EvidenceItem.authoritative` is not globally protected.** The projector is
    the only sanctioned writer, but the Phase 1 public constructor still accepts
    the flag. That remains a known limitation.

## 8. Unresolved issues

- `docs/PHASE2_3_REPORT.md` still does not exist; the Phase 2.3 completion record
  is incomplete. It was outside this phase's approved file list, so it was not
  created.
- `pytest.ini`/`pyproject.toml` has no mypy configuration; the pre-existing type
  errors above need a separate, approved cleanup.
- `AGENTS.md` §0 still records Phase 2.3 as the active phase gate. Updating the
  phase gate is the maintainer's decision, so it was not edited here.
- Audit follow-up applied: `ChallengeExecutor.run()` now rejects non-admitted
  cost bases before reserve/invoke (`UNSUPPORTED_COST_BASIS`), and the episode
  OPEN_UNKNOWN_COST branch is exercised by a controlled test double. The
  OPEN_UNKNOWN_COST settlement path remains defensive.
- `ruff` is unavailable in this environment.
- The working tree is uncommitted by instruction; no Git operations were
  performed.

## 9. Phase boundary

Phase 4 was not started. No live provider call, network request, sandbox,
controller-loop integration, evaluation run, dataset download, or dashboard work
was performed in this phase.
