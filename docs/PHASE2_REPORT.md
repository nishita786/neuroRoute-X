# Phase 2 Report — Execution Layer Skeleton (Phase 2.1)

**Date:** 2026-12-01
**Scope:** First approved part of Phase 2 only: provider protocols, deterministic
mocks, typed execution results, a minimal orchestrator, and unit tests.
**Status:** Complete for review. The real provider adapter, configuration and
the decision loop are **not** implemented.
**Model calls:** none · **Packages installed:** none · **Network calls:** none
**Benchmark results:** none claimed

---

## 1. What was built

A stdlib-only execution skeleton that can run an initial, repair or escalation
call through an injected provider, enforce the Phase 1 budget ledger, and
return an auditable typed result.

It deliberately contains **no** language model. The only providers are
deterministic mocks whose model names start with `mock-` and whose text starts
with `[mock ...]`.

Not built (by instruction): real HTTP/provider adapter, retries, provider
registry, YAML configuration, pricing, tokenizers, challengers, code execution,
the decision loop, persistence, FastAPI, UI.

---

## 2. Files added or changed

| File | Change |
| --- | --- |
| `src/neuroroute/domain/enums.py` | Added `FinishReason` and `ProviderFailureKind`. Existing enum values unchanged. |
| `src/neuroroute/errors.py` | Added `ProviderError` with provider/model identity, failure kind, measured elapsed time, and optional measured cost. |
| `src/neuroroute/providers/__init__.py` | New package marker. |
| `src/neuroroute/providers/base.py` | `Completion`, three request DTOs, and three runtime-checkable async protocols. |
| `src/neuroroute/providers/fake.py` | `MockBehavior` and deterministic initial/repair/escalation mocks. |
| `src/neuroroute/execution/__init__.py` | New package marker. |
| `src/neuroroute/execution/results.py` | `ExecutionStatus`, `ExecutionFailureCode`, `ExecutionFailure`, `ExecutionResult` and its invariants. |
| `src/neuroroute/execution/orchestrator.py` | Constructor-injected `ExecutionOrchestrator` with budget reserve/settle, timeout, and failure mapping. |
| `tests/unit/test_providers.py` | 51 contract, determinism, failure and validation tests. |
| `tests/unit/test_execution.py` | 41 success, budget, timeout, invalid-output, overspend and invariant tests. |
| `tests/unit/test_purity.py` | One additional import-purity test for the new modules. |

No Phase 1 file was rewritten and no Phase 1 test was changed except the
additive purity test.

---

## 3. Provider contract

`providers/base.py` defines three narrow protocols instead of one generic
`generate(prompt)` method:

| Protocol | Method | Request |
| --- | --- | --- |
| `InitialAnswerProvider` | `async generate(request)` | `InitialAnswerRequest(query, task_type)` |
| `RepairProvider` | `async repair(request)` | `RepairRequest(query, task_type, prior, critique)` |
| `EscalationProvider` | `async escalate(request)` | `EscalationRequest(query, task_type, prior, reason)` |

Every successful call returns a `Completion` carrying:

- answer text;
- `ModelRef` (name, tier, optional quantization);
- answer stage;
- input/output tokens;
- measured latency;
- cost in USD;
- finish reason (`stop`, `length`, `error`).

Expected failures raise `ProviderError` with a stable `ProviderFailureKind`
(`timeout`, `unavailable`, `invalid_output`, `rate_limit`, `auth`, `internal`).
`cost_usd=None` means **unmeasured**, not zero. A measured cost requires a
measured elapsed time so the ledger cannot settle with an invented latency.

`Completion.as_answer()` projects onto the existing `domain.models.Answer`
without changing that model.

---

## 4. Deterministic mocks

`providers/fake.py` provides `MockInitialProvider`, `MockRepairProvider` and
`MockEscalationProvider`.

- Model names must start with `mock-`; a real-looking model ID is rejected.
- Output is a pure function of the request and the configured fixture.
- No clock, random source, network, filesystem or environment access.
- Failures happen only when `MockBehavior.failure` is explicitly set.
- Initial/repair mocks require a base-tier model; escalation requires a
  strong-tier model.
- Token counts, latency and cost are **configured fixtures, not measurements**.

The default mock cost is `0.0` because a mock has no external billing. It is a
fixture value, not evidence about any real provider's price.

---

## 5. Typed execution result

`ExecutionStatus` has five values:

| Status | Meaning |
| --- | --- |
| `success` | Usable completion; actual cost measured and settled. |
| `provider_failure` | Adapter raised `ProviderError` or returned unusable output. |
| `timeout` | Adapter reported a timeout or exceeded the orchestrator wall clock. |
| `budget_rejected` | The estimate did not fit; no provider call was made. |
| `cost_overspend` | Work happened, but measured cost exceeded the declared budget. |

`ExecutionResult` keeps `estimate` and `actual` as separate fields and records
the post-operation `BudgetState`, the completion when usable, the failure
payload, and the reservation ID.

Invariants enforced at construction:

- `success` requires a completion, measured actual cost, a reservation ID, and
  no failure;
- `budget_rejected` has no completion, no actual cost, no reservation, and the
  `budget_rejected` code;
- `provider_failure` and `timeout` have no usable completion and must carry a
  provider failure kind;
- `cost_overspend` requires measured actual cost and the
  `actual_cost_overspend` code;
- a completion's stage must match the result stage;
- a completion with `finish_reason=error` can never be a success.

`ExecutionStatus`, `ExecutionFailureCode` and `ProviderFailureKind` values are
intended for logs, so new values should be added rather than renamed.

---

## 6. Budget and failure semantics

1. **Check before reserve.** If the estimate does not fit the remaining budget,
   the result is `budget_rejected` and the provider is never called.
2. **Reserve before the call.** The ledger commits the estimate.
3. **Settle on success.** The reservation is replaced by measured actual cost.
   Unused reservation is released; an overspend is not clamped.
4. **Unmeasured provider failure leaves the reservation open.** Releasing it
   would silently assume the failed call was free. The result records
   `actual=None` and `reservation_is_open=True` instead.
5. **Measured failure cost is settled.** A failure that reports cost and elapsed
   time settles the reservation with actuals.
6. **Overspend is surfaced.** If reconciliation exceeds the budget, the result
   is `cost_overspend`, carries the measured actual cost, and leaves the ledger
   in the reserved state because `BudgetState.reconcile` refuses to hide the
   overage.
7. **Timeout is enforced twice.** The adapter can raise
   `ProviderError(kind=timeout)`, and the orchestrator independently applies a
   wall-clock timeout with `asyncio.wait_for`.
8. **No fallback.** A failing provider is never replaced by a different one.

Invalid provider output (wrong type, wrong stage, empty text, or
`finish_reason=error`) is classified as a provider failure. It is never accepted
as an answer and never treated as evidence that an answer was correct.

---

## 7. Verification

Commands run exactly as requested:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -p no:cacheprovider
python3 -m compileall -q src
```

Result at the time of this report:

| Check | Result |
| --- | --- |
| Full test suite | **258 passed**, 0 failed |
| Phase 1 tests preserved | 165 passed |
| New tests | 93 (51 provider, 41 execution, 1 purity) |
| `compileall` | OK |
| `ruff` / `mypy` | Not run; `ruff` was not installed, while `mypy 1.11.2` was available but not run in that phase |
| Model/network calls | None |
| Packages installed | None |

New-test breakdown is a count only; it is not a coverage measurement. No
decision-path coverage number is claimed.

---

## 8. Limitations and explicit non-claims

1. **There is no real provider.** No model was called, and no claim is made
   about any provider's behavior, price, latency or reliability.
2. **Mock latency/cost are fixtures.** They are not benchmark results and must
   never be reported as such.
3. **No tokenizer or price table.** Token counts are configured, and no
   token-to-USD calculation exists yet. `configs/pricing.yaml` remains future
   work.
4. **No retries or circuit breaker.** A retry must become a new cost record when
   implemented; that logic does not exist yet.
5. **No provider registry or configuration.** Providers are injected directly.
6. **No decision loop.** The orchestrator executes an action chosen by the
   caller; it does not call `controller.decision`.
7. **No challengers, no verification, no outcomes.**
8. **No persistence or structured logging.** Results are in-memory objects.
9. **The orchestrator timeout is coarse.** It measures the wrapped coroutine,
   not provider-internal phases, and reports no provider/model identity when the
   wall-clock timeout fires before the adapter returns.
10. **`finish_reason=length` is a completed call.** Truncation handling is a
    policy decision for a later phase, not silently dropped here.

---

## 9. Next gate

The next Phase 2 part is **not** started. It requires explicit approval and
should cover, in order:

1. a real provider adapter with startup validation, timeouts, bounded retries
   and a circuit breaker;
2. `configs/models.yaml` and `configs/pricing.yaml` with `as_of` and source
   notes;
3. token-to-USD accounting with an explicit failure on an unknown model;
4. provider registry with no silent fallback;
5. contract tests shared by the real adapter and the mocks.

The provider choice (D31) and sandbox choice (D9) remain open.
