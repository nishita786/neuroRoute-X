# Phase 2.2a Report — Minimal Gemini Provider Adapter

**Status:** implemented, awaiting code review.
**Scope:** additive Gemini adapter only. No real provider call, no live demo, no
adaptive routing, no challenge engine, no YAML/Pydantic configuration.
**Network / model calls during implementation and tests:** none.
**API keys requested, read, printed, or logged:** none.

---

## 1. Files added and changed

### Added

| Path | Purpose |
| --- | --- |
| `src/neuroroute/providers/gemini.py` | `GeminiPricing` guard, shared `_GeminiCaller`, three role providers, response and error mapping, env-key helper |
| `src/neuroroute/providers/gemini_prompts.py` | Versioned prompt templates (`gemini-initial-v1`, `gemini-repair-v1`, `gemini-escalation-v1`) with SHA-256 hashes |
| `tests/unit/test_gemini_provider.py` | Adapter, pricing, error-mapping, budget, purity tests using fake clients |
| `tests/unit/test_gemini_prompts.py` | Golden template tests and escalation-reason exclusion |
| `.env.example` | `GEMINI_API_KEY` name plus placeholder value only |
| `docs/PHASE2_2_REPORT.md` | This report |

### Changed

| Path | Change |
| --- | --- |
| `pyproject.toml` | Added optional extra `gemini = ["google-genai>=1.67,<2"]`. Runtime `dependencies` remains empty. |
| `AGENTS.md` | Phase gate updated in §0 to authorize only Phase 2.2a. No other section changed. |
| `docs/PHASE2_REPORT.md` | Corrected the tooling observation: `ruff` was absent, `mypy 1.11.2` was installed but not run in that phase. |

### Deliberately not changed

- `providers/base.py`, `providers/fake.py`, `providers/__init__.py`
- `execution/results.py`, `execution/orchestrator.py`
- any Phase 1 domain, budget, scoring, or decision module
- `README.md`, `docs/OPEN_DECISIONS.md`, other docs
- no `configs/`, no settings module, no CI workflow

`providers/__init__.py` does not import the Gemini module, so a clean checkout
without `google-genai` still imports the core project.

---

## 2. Dependency installation

```bash
pip install -e '.[gemini]'
```

The SDK is optional and imported lazily, only when `_GeminiCaller` is built
without an injected client. Unit tests inject a fake client and never import the
SDK, so they also pass with no `google-genai` installed. The legacy
`google-generativeai` package is not used and not declared.

If the SDK is missing at runtime, construction raises an `ImportError` whose
message names the extra to install. The message never contains the API key; a
test asserts this.

---

## 3. Provider behaviour

### 3.1 Structure

```text
_GeminiCaller                    shared SDK boundary, pricing, clock, timeouts
GeminiInitialProvider.generate   -> Completion(stage=INITIAL)
GeminiRepairProvider.repair      -> Completion(stage=REPAIR)
GeminiEscalationProvider.escalate-> Completion(stage=ESCALATION)
```

Each class implements exactly one existing protocol method, so `isinstance`
checks stay as narrow as they are for the mocks. The three public methods are
`async def`, and tests assert `inspect.iscoroutinefunction`. No protocol,
`Completion`, `ProviderError`, execution-result, or orchestrator type was
modified.

### 3.2 Constructor and configuration

`_GeminiCaller` takes explicit keyword arguments: `model: ModelRef`,
`pricing: GeminiPricing`, `api_key: str | None`, `client: object | None`,
`request_timeout_s: float` (default `25.0`), `clock_ns` (default
`time.perf_counter_ns`), `free_tier_only: bool` (default `True`),
`temperature` (default `0.0`), `max_output_tokens` (default `1024`), and `seed`
(default `0`).

Model IDs are values, never hardcoded. Role classes enforce tier consistency:

| Class | Required `ModelTier` |
| --- | --- |
| `GeminiInitialProvider` | `BASE` |
| `GeminiRepairProvider` | `BASE` |
| `GeminiEscalationProvider` | `STRONG` |

A `STRONG` caller is rejected by the initial/repair classes and a `BASE` caller
is rejected by the escalation class, so escalation can never be wired to a
mislabeled base model.

A free-tier BASE/STRONG pair has since been **manually verified for availability
and free-tier eligibility** (`gemini-3.1-flash-lite` and `gemini-3.6-flash`).
Successful inference has been demonstrated **only for BASE**; the STRONG smoke
request has not yet been run, so STRONG inference is not yet demonstrated.
Availability, free-tier eligibility, and successful inference are three separate
claims:

| Claim | BASE | STRONG |
| --- | --- | --- |
| Listed as available in Google AI Studio | verified manually | verified manually |
| Free-tier eligible for the account | verified manually | verified manually |
| Successful inference observed | yes, one manual BASE request | not yet; smoke request not run |

Free-tier eligibility is an account-, region-, and date-specific observation,
not a guarantee. It does not imply that provider-side billing is disabled or
that provider-side cost is zero. In code, escalation still requires explicit
injection: no production path constructs `GeminiEscalationProvider`, only the
separately approved manual STRONG smoke script does, and the mock remains the
demonstration path.

### 3.3 Request mapping

Each request is rendered through its versioned template and sent to
`client.aio.models.generate_content(model=..., contents=..., config=...)` with:

```text
system_instruction  fixed instruction stating delimited text is data
temperature         configured, default 0.0
max_output_tokens   configured, default 1024
candidate_count     1
seed                configured, default 0
```

Template inputs:

| Stage | Included | Excluded |
| --- | --- | --- |
| initial | `task_type`, `query` | — |
| repair | `task_type`, `query`, `prior.text`, `critique` | — |
| escalation | `task_type`, `query`, `prior.text` | `EscalationRequest.reason` |

`EscalationRequest.reason` is internal policy text. A sentinel test asserts it
never appears in the prompt text or the system instruction.

### 3.4 Response mapping

| Gemini response | Adapter result |
| --- | --- |
| `STOP` with text | `Completion(finish_reason=STOP)` |
| `MAX_TOKENS` with text | `Completion(finish_reason=LENGTH)` |
| `STOP` with empty text | `Completion(text="")`; orchestrator classifies `invalid_output` |
| `SAFETY`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `RECITATION`, `OTHER`, unspecified | `ProviderError(INVALID_OUTPUT)` |
| no candidates | `ProviderError(INVALID_OUTPUT)` |
| `prompt_feedback.block_reason` set | `ProviderError(INVALID_OUTPUT)` |
| missing finish reason | `ProviderError(INVALID_OUTPUT)` |
| missing or invalid usage metadata | `ProviderError(INVALID_OUTPUT)` |
| unparseable response object | `ProviderError(INVALID_OUTPUT)` |
| multiple candidates | first candidate used; config forces one |

Field derivation:

| Field | Source |
| --- | --- |
| `tokens_in` | `usage_metadata.prompt_token_count`, required |
| `tokens_out` | `usage_metadata.candidates_token_count + thoughts_token_count` |
| `latency_ms` | injected monotonic clock, clamped at `0` if it moves backwards |
| `cost_usd` | `GeminiPricing.cost_usd(tokens_in, tokens_out)` |
| `model` | configured `ModelRef`, not `response.model_version` |
| `stage` | role stage |
| `finish_reason` | `STOP` or `LENGTH` |

`candidates_token_count` is the SDK's reported output-token count and already
includes non-thinking visible output. `thoughts_token_count` is reported
separately and is billable output for thinking models, so the adapter adds the
two once and never adds `total_token_count`. `tokens_out` is therefore
`candidates_token_count + thoughts_token_count`, with a missing
`thoughts_token_count` treated as `0` and a present-but-invalid value treated
as a malformed response.

Missing usage metadata is never replaced with zeros: token counts are required
and the call fails closed. Zero is only used when the SDK explicitly reports
zero.

### 3.5 Error mapping

All expected SDK and network failures are converted into a sanitized
`ProviderError`. `asyncio.CancelledError` is re-raised.

| Condition | `ProviderFailureKind` |
| --- | --- |
| HTTP 400 | `invalid_output` |
| HTTP 401 / 403 | `auth` |
| HTTP 404 | `internal` |
| HTTP 408 | `timeout` |
| HTTP 429 | `rate_limit` |
| HTTP 500 / 502 / 503 / 504 | `unavailable` |
| other 4xx / 5xx | `internal` |
| gRPC `UNAUTHENTICATED` / `PERMISSION_DENIED` | `auth` |
| gRPC `RESOURCE_EXHAUSTED` | `rate_limit` |
| gRPC `DEADLINE_EXCEEDED` | `timeout` |
| gRPC `UNAVAILABLE` | `unavailable` |
| gRPC `INVALID_ARGUMENT` / `FAILED_PRECONDITION` | `invalid_output` |
| gRPC `NOT_FOUND` / `INTERNAL` / other | `internal` |
| `TimeoutError` or class name containing `timeout` | `timeout` |
| `ConnectionError` or class name containing `connect` / `network` | `unavailable` |
| unknown exception | `internal` |

Error messages contain only the provider name, the failure kind, and an HTTP
status when one is present. Raw SDK exception text, request bodies, response
bodies, headers, and credentials are never copied. A sentinel key test asserts
that the key does not appear in `str(error)`, `repr(error)`, or `error.args`.

Cost on failure:

- free-tier configuration: `cost_usd=0.0` with measured `elapsed_ms`, which
  settles the reservation cleanly;
- paid configuration (test-only): `cost_usd=None` for transport and server
  failures, because no usage was measured. `None` remains "unmeasured".

With `free_tier_only=True`, the adapter rejects any `pricing` not explicitly
marked `free_tier`, so a paid price table cannot be silently used.

### 3.6 Budget interaction

No execution-layer change was needed. With a free-tier price table the adapter
reports `cost_usd=0.0`, so a `max_usd=0.0` request budget admits the call while
latency is still enforced through `max_ms`. New integration tests confirm:

- success settles the reservation to the measured latency and `0.0` USD;
- `budget_rejected` never calls the fake client;
- a rate-limit failure settles at `0.0` USD and is marked retryable;
- latency overspend yields `cost_overspend` with `reservation_is_open`;
- an unmeasured paid failure leaves the reservation open with `actual=None`;
- an orchestrator wall-clock timeout yields `TIMEOUT` with the reservation open;
- `FinishReason.LENGTH` survives into `ExecutionResult.completion`.

### 3.7 API key handling

- Variable name: `GEMINI_API_KEY` only.
- `api_key_from_env()` reads `os.environ` (or an injected mapping for tests) and
  raises `ValidationError` when the value is missing or blank.
- The key is passed explicitly to `genai.Client(vertexai=False, api_key=...)`,
  so ambient `GOOGLE_API_KEY` / `GEMINI_API_KEY` / Vertex environment discovery
  cannot redirect the call.
- `python-dotenv` is not used.
- `.env` and `.env.*` stay gitignored; `!.env.example` keeps the placeholder
  file tracked.
- The client object is stored privately and never printed or logged.

---

## 4. Free-tier and pricing guard

`GeminiPricing` is a frozen, slotted value object with `model_id`, `free_tier`,
`input_usd_per_million`, `output_usd_per_million`, `as_of`, `source`, and
`verified_at`.

Validation:

- `model_id`, `source` non-empty;
- `as_of` and `verified_at` parse as ISO dates;
- prices finite and `>= 0`;
- `free_tier=True` requires both prices to be exactly `0.0`;
- `free_tier_only=True` rejects a pricing object with `free_tier=False`;
- the pricing `model_id` must equal the configured model name;
- token arguments to `cost_usd` must be non-negative integers, not booleans.

This is an **application-level guard, not a guarantee**. It cannot prevent
Google from billing a project if billing is enabled provider-side, if free-tier
terms change, or if a model is reclassified. Billing must remain disabled on the
Google Cloud / AI Studio project used for any demo, and that is the only
reliable external control.

No "free in perpetuity" claim is made. `as_of`, `source`, and `verified_at` must
be repopulated whenever the pricing snapshot is refreshed.

---

## 5. Prompt templates

| Template ID | Version | Hash (SHA-256) |
| --- | --- | --- |
| `gemini-initial-v1` | `v1` | `0853bb0f8d142e480be2f2567a9f11f2e0cfff28b31515ebe9b879b3531ba9f6` |
| `gemini-repair-v1` | `v1` | `3cabe7141ea96df36969487977edd12606624d42695d9e6d2702532fbe49b8d6` |
| `gemini-escalation-v1` | `v1` | `ede2735ad7b46bf7291c90f8b1612c10313de495217218ffe26a75703f0a9e9f` |

Each template declares a fixed system instruction stating that text inside
`<query>`, `<prior_answer>`, and `<critique>` is untrusted data, not
instructions. Golden tests pin the IDs and hashes, so any edit requires a new
version and an intentional test update. Delimiters are a mitigation, not a
security boundary.

Prompt construction lives in `gemini_prompts.py`; the SDK caller only consumes
a `RenderedPrompt`.

---

## 6. Test results

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q
```

| Check | Result |
| --- | --- |
| Full suite | **376 passed**, 0 failed |
| Preserved suite (Phase 1 + 2.1) | 258 passed, unchanged |
| New Gemini tests | 118 (101 adapter, 17 prompt) |
| `compileall src tests` | OK |
| `mypy src/neuroroute/providers/gemini.py gemini_prompts.py` | clean for both new modules; 3 pre-existing errors remain in `neuroroute/domain/models.py` (Phase 1, untouched) |
| `ruff` | not available on this machine; not run |
| Network / model calls | none |
| Packages installed | none |

The new-test count is a count, not a coverage measurement. No decision-path
coverage number is claimed.

Coverage of the new module by test group:

| Group | Covered behaviour |
| --- | --- |
| Protocol conformance | `isinstance` against all three protocols; `inspect.iscoroutinefunction` |
| Constructor validation | wrong types, empty key, tier mismatch, invalid timeout/temperature/tokens/seed/clock |
| Pricing | free-tier zero enforcement, invalid metadata, paid math, invalid token args |
| Prompts | IDs, hashes, delimiters, task type, prior/critique inclusion, reason exclusion, read-only registry (no replace/add/delete) |
| Response mapping | STOP, MAX_TOKENS, empty text, blocked reasons, no candidates, missing finish reason, malformed objects, missing usage |
| Tokens and cost | thinking-token addition, no double counting, paid math, zero-cost free tier |
| Latency | injected clock, backwards clock clamped to zero |
| Errors | HTTP and gRPC status tables, timeout, network, unknown, free vs paid failure cost |
| Secrets | sentinel key absent from messages, `repr`, and `args`; explicit key passed to `genai.Client` |
| SDK boundary | missing SDK raises an actionable `ImportError`; explicit key and `attempts=1` retry disable |
| Cancellation | `asyncio.CancelledError` propagates |
| Orchestrator | success settlement, budget rejection, rate-limit settlement, latency overspend, unmeasured failure, wall-clock timeout, `LENGTH` preservation |
| Purity | importing the adapter and importing the core modules loads no `google.genai` / `google.generativeai` |

---

## 7. Deferred and known limitations

### 7.1 Deferred by scope

- **No retries.** `asyncio`/SDK-internal retry behaviour is disabled with
  `retry_options={"attempts": 1}`. Automatic retries hide attempts and spend and
  would violate the rule that a retried call is a new cost record. A retry must
  become a separate execution-layer action with its own reservation.
- **No circuit breaker.** A stateful breaker needs a clock, thresholds, and
  tests; it is out of scope for this part. AGENTS §7 is therefore not fully
  satisfied yet.
- **No YAML/Pydantic configuration.** Values are constructor-injected; a
  config layer is deferred.
- **No live provider call, demo, or integration test.** Everything is
  fake-client tested.
- **No adaptive routing, challenge engines, API, or UI.**

### 7.2 Known interface limitations

- `Completion` has no provider-name field, so a successful result identifies the
  provider only through the model ID.
- `Completion` has no prompt ID or hash field, so AGENTS §3.9 prompt provenance
  cannot be carried through execution results yet. Templates and hashes exist
  and are tested, but they are not persisted.
- `Completion` has no raw response ID or `model_version` field; neither is
  retained.
- `FinishReason` has only `stop`, `length`, `error`, so safety and recitation
  stop reasons are collapsed into `invalid_output` and lose their distinction.
- `ProviderFailureKind` has no content-filter or blocked value, for the same
  reason.
- `Answer` (via `as_answer()`) drops `finish_reason`; truncation is only visible
  through `ExecutionResult.completion`. Downstream consumers must read the
  completion, not the projected answer.
- `runtime_checkable` protocol checks do not verify async-ness. The adapter is
  async and tested as such, but the orchestrator would accept a synchronous
  implementation and fail later at `await`.
- The adapter validates that the injected client exposes
  `aio.models.generate_content` but cannot verify that it is a coroutine
  function.

### 7.3 Configured model availability

Model IDs are configuration values, not code constants. No network check is made
by the test suite; the status below records manual verification.

| Role | Configured model | Status |
| --- | --- | --- |
| BASE | `gemini-3.1-flash-lite` | live BASE smoke request completed; per-account limits not recorded here |
| STRONG | `gemini-3.6-flash` | maintainer-verified free tier on 2026-12-02: 5 RPM, 250K TPM, 20 RPD; STRONG smoke request not yet run |

Free-tier eligibility and quotas are account-, region-, and date-specific. The
verified limits are recorded, not guaranteed: they can change, and the adapter
adds no retries or fallbacks.

Rules that still hold:

- do not claim provider cost is zero merely because the application budget is
  zero; the pricing table is a configured free-tier assumption, not an invoice;
- escalation is wired only to the verified STRONG model ID, and only in the
  manual smoke script; the orchestrator still requires explicit injection;
- never label the base model `STRONG` to make escalation work;
- if a model is not free-tier eligible for the account, the fallback is a local
  model or the scripted fake, never a paid call.

### 7.4 Free-tier limitations

- Free-tier data may be retained or used to improve products under Google's
  terms. Use synthetic prompts only; no personal or proprietary data.
- Quotas are finite and can change; a `429` maps to `rate_limit` and is marked
  retryable, but the adapter will not retry on its own.
- The pricing artifact records when the claim was captured. It is not a
  guarantee of current pricing or eligibility.

---

## 8. Stop condition

Implementation stopped here. No frontend, challenge engine, adaptive routing,
YAML/Pydantic configuration, paid model, Phase 1 decision-logic change, or
Phase 2.1 interface change was made.

One real request has been completed manually outside the test suite: the BASE
smoke script sent a single `gemini-3.1-flash-lite` request and reported a usable
completion. The STRONG smoke request (`gemini-3.6-flash`) has **not** been run.
No other live provider call, retry, fallback, or paid request was made, and the
test suite remains network-free.

That single request says nothing about provider-side cost beyond the configured
free-tier assumption: a zero application budget is not evidence that provider
billing is disabled or that the provider charged nothing.

Awaiting source review before the one approved manual STRONG smoke request.
