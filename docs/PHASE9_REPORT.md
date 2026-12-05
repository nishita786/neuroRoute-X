# Phase 9 report — optional per-request Gemini provider selection

**Status:** implementation and offline verification complete. **No live Gemini
request was made.** No billing, paid model, retry, fallback, or candidate-code
execution was added. No Git commit, push, reset, or checkout was performed.

**Scope:** make the demo's inference provider selectable per request (`mock` or
`gemini`) while keeping mock as the default, pinning Gemini to the audited
BASE-tier free-tier configuration, and preserving the controller, budget ledger,
challenge policy, and both orchestration modes unchanged.

## 1. Why this scope

The demo previously hard-coded deterministic scripted inference. Phase 9 adds a
narrowly scoped live path so an operator can demonstrate one real initial model
call without changing the decision logic:

- mock remains the default in the service, API, CLI, and dashboard;
- Gemini is opt-in per run;
- each episode makes at most one initial Gemini call;
- repair and escalation remain unwired;
- there is no retry and no fallback to mock after a Gemini failure;
- billing is disabled and the configured price table is free-tier zero.

## 2. Configuration

| Item | Value |
| --- | --- |
| Model | `gemini-3.1-flash-lite` (BASE) |
| Pricing | free-tier, `input_usd_per_million=0.0`, `output_usd_per_million=0.0`, `as_of=2026-12-02`, `verified_at=2026-12-02` |
| Budget | `max_usd=0.0`, `max_ms=30_000` |
| Estimate | `0.0 USD`, `10_000 ms` |
| Adapter timeout | `20 s` |
| Orchestrator timeout | `25 s` |
| Episode timeout | `35 s` |
| Challenge timeout | `1 s` |
| Key source | process `GEMINI_API_KEY`, then repository-root `.env` |
| Billing | disabled |

The zero-price table is an application-level policy, not a guarantee that Google
will not bill the project. The ledger records any measured nonzero provider cost
as an overspend instead of clamping it.

## 3. Implementation

### 3.1 New provider module

`src/neuroroute/demo/providers.py` owns everything provider-specific:

- `ProviderMode` (`mock`, `gemini`) and `parse_provider`;
- `PROVIDER_ENV` / `DEFAULT_PROVIDER` (`NEUROROUTE_PROVIDER`, `mock`);
- pinned model, pricing, budget, estimate, and timeout constants;
- a minimal `.env` reader and environment-first key resolution;
- `gemini_availability`, which reports whether the SDK and key are present
  without importing the SDK or exposing the key;
- `build_gemini_initial_provider`, which injects a fake client in tests;
- inert repair/escalation providers that fail loudly if a future path calls
  them.

The Gemini SDK is imported lazily, so importing the demo never requires
`google-genai`.

### 3.2 Gemini adapter

`src/neuroroute/providers/gemini.py`:

- maps HTTP `404` and provider status `NOT_FOUND` to
  `ProviderFailureKind.UNAVAILABLE` (previously `INTERNAL`);
- exposes a public `build_initial_provider` factory used by the demo module.

### 3.3 Demo service

`src/neuroroute/demo/service.py`:

- accepts `provider` (constructor default and per-run override) plus an injected
  fake client and optional env/`.env` paths;
- builds a Gemini coordinator and graph per run, so loop-bound SDK clients are
  not shared across threaded HTTP handlers;
- selects provider-specific budget, estimate, and timeouts;
- serializes `mode`, `mock_inference`, `real_model_inference`, `gemini_called`,
  provider/model identity, a `provider` block, and honest cost/latency/budget
  provenance from the actual provider state;
- keeps mock serialization values unchanged.

`gemini_called` means a call was attempted (not budget-rejected);
`real_model_inference` is true only when a Gemini completion exists. A Gemini
failure therefore reports `gemini_called=true` and
`real_model_inference=false`, and the final action is an abstain.

### 3.4 HTTP layer

`src/neuroroute/demo/app.py`:

- accepts `provider` in `POST /api/run`;
- adds provider availability to `GET /api/health` and `GET /api/scenarios`;
- maps `ProviderConfigurationError` to `503`: `provider_not_configured` when
  the key is missing, `provider_sdk_missing` (503) when the optional SDK is
  not installed;
- adds `--provider mock|gemini` to the CLI and prints safe startup state
  (availability is explicitly not a call test).

### 3.5 Dashboard

- provider selector in Scenario Lab (Gemini disabled when unavailable);
- scenario expected outcomes relabelled **mock-only** in Gemini mode;
- provider/model, call-attempted, tokens, and free-tier state surfaced;
- honest copy in the shell, overview, budget, decision, and evidence views;
- Gemini-specific run timeout of `45 s`; other requests stay at `20 s`;
- no new frontend dependency.

## 4. Tests

New and extended offline tests:

| File | Coverage |
| --- | --- |
| `tests/unit/test_demo_providers.py` | provider parsing, pinned pricing, `.env` parsing, environment-first key resolution, key-free availability, fake-client generation, inert repair/escalation, no SDK import on import. |
| `tests/unit/test_demo_provider_selection.py` | mock default and unchanged scenarios, env default, per-run override, one-call Gemini success, usage measurement, no grading against scripted answers, orchestration parity, rate-limit/timeout/not-found failures without fallback, missing-key `503`, HTTP provider block and error mapping. |
| `tests/unit/test_gemini_provider.py` | updated `404` / `NOT_FOUND` mapping to `UNAVAILABLE`. |

All Gemini tests use fake clients. No test opens a network connection or needs a
real key.

## 5. Verification performed

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q tests
# 1402 passed

python3 -m ruff check <changed files>
python3 -m ruff format --check <changed files>
# pass

python3 -m mypy src/neuroroute/demo src/neuroroute/providers/gemini.py
# Success: no issues found in 6 source files

cd frontend && npm run typecheck && npm run build
# pass
```

Repo-wide `ruff check src tests` still reports pre-existing findings outside the
files changed here; the changed files pass.

## 6. How to run

```bash
# offline / mock (default)
PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration langgraph

# optional live Gemini default for the process
python3 -m pip install -e ".[gemini]"
export GEMINI_API_KEY=...        # or put it in a gitignored .env
PYTHONPATH=src python3 -m neuroroute.demo.app --provider gemini
```

In the dashboard, open **Scenario Lab**, choose **Gemini** under **Inference
provider**, and run a scenario. Switch back to **Mock** for the default path.

## 7. What remains unverified

- **No live Gemini inference was attempted in Phase 9.** The adapter path is
  exercised only with fake clients.
- Availability (SDK installed and key present) is not proof of quota, model
  access, or successful inference.
- The zero-price table is a configured policy, not a provider-side billing
  guarantee. Billing stays disabled on the project.
- STRONG Gemini remains unverified and is not used.
- Repair, escalation, retries, multi-challenge episodes, and candidate-code
  execution remain unwired.

A first live Gemini call requires separate maintainer approval.
