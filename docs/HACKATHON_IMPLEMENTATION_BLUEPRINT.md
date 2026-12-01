# Hackathon Implementation Blueprint — SNH-AI-02

**Project:** NeuroRoute-X — Challenge-First, Budget-Constrained AI Inference Controller
**Target:** SNH-AI-02 hackathon, judging 7–13 December 2026
**Status:** Phase 1 and the first part of Phase 2 are implemented. The rest of
this document remains the approved plan and is not yet built.
**Author role:** Solo developer, 24–48 focused hours.

---

## 0. How to read this document

### 0.1 What this document is

This is the build plan that turns the research documentation into a shippable
hackathon MVP. It defines what is mandatory, what is optional, what is
explicitly deferred, and how each official judging criterion will be evidenced.

It does **not** replace `docs/RESEARCH_PROBLEM.md`, `docs/EXPERIMENT_PLAN.md`,
or `docs/TECHNICAL_ARCHITECTURE.md`. Where the MVP narrows or contradicts those
documents, the contradiction is listed in §9 and a resolution is proposed.

### 0.2 Inputs used

1. The confirmed MVP direction and constraints in the implementation brief.
2. The existing documentation set (research problem, architecture, experiment
   plan, project structure, open decisions).
3. A read-only local environment probe: **macOS, Apple M2, 8 GB RAM, 8 cores,
   Python 3.12.7, no Ollama installed, no Docker installed.**
4. The official judging weights (Technical 25%, Innovation 20%, Problem
   Solving 20%, UX 15%, Scalability 10%, Presentation 10%).

### 0.3 What was *not* available

The official SNH-AI-02 rulebook / requirement text is **not present in this
workspace**. §1 therefore maps the requirements as stated in the implementation
brief (two tiers, two domains, two challenge engines, controller, independent
evaluation, four baselines, constraints).

> **Compliance caveat:** if the official rulebook contains mandatory items not
> listed in the brief (e.g. a required stack, a required dataset, a submission
> format), paste them before implementation starts. Do not treat §1 as a
> compliance audit against a document I have not seen.

### 0.4 Non-negotiable claims discipline

- No number in the demo, README, or slides exists until a committed script
  produced it.
- Every reported metric carries N, split, and a 95% confidence interval.
- "Confidence" is never used for an uncalibrated score. The MVP uses
  **assumed/empirical group rates**, explicitly labeled — not calibrated
  probabilities.
- No claim that the system is "self-learning" (that is deferred, §8).
- No claim of general superiority beyond the two measured domains.

---

## 1. Challenge-to-solution mapping

Requirement IDs below are derived from the implementation brief. Each row names
the module that satisfies it and the artifact that proves it.

| ID | Requirement (as given) | NeuroRoute-X component | How it is satisfied | Proof artifact |
| --- | --- | --- | --- | --- |
| **R1** | Decide accept / challenge / repair / escalate / reject-or-abstain | `controller/decision.py` (pure engine) over `domain/enums.py::Action` | Deterministic expected-utility selection over the feasible action set, with a separate safety pre-gate | Decision trace JSON per episode |
| **R2** | Two model tiers: low-cost initial, stronger escalation | `providers/` + `configs/models.yaml` (`role: base`, `role: strong`) | One `LLMProvider` interface, two configured model IDs; escalation is a real second call, never simulated | Provider call log with model IDs, tokens, latency |
| **R3** | Two task domains: math and code | `domain/enums.py::TaskType`, `configs/challengers.yaml`, two prompt templates | Task type selects prompt and challenger(s); both domains run through the same engine | Per-domain results table |
| **R4** | Independent mathematical verification | `challengers/math_checker.py` | Extract final expression, parse with SymPy, evaluate/compare independently of the dataset's gold answer | `EvidenceItem` with PASS/FAIL/INCONCLUSIVE + counterexample |
| **R5** | Code execution against independent tests, isolated | `challengers/code_executor.py` + `sandbox` runner | Extract fenced code, execute in a separate process with CPU/memory/wall-clock limits, temp dir, no shell interpolation | Execution record: exit code, failing assertion, duration |
| **R6** | Controller evaluates evidence | `controller/features.py`, `controller/evidence_prior.py` | Evidence → fixed feature vector; group success rates estimated from dev data, not invented | Feature snapshot stored per decision |
| **R7** | Estimates expected intervention benefit | `controller/decision.py` | Computes expected utility for each candidate action, including the null action | `CandidateEvaluation` list with EU per action |
| **R8** | Accounts for cost and latency | `controller/cost_model.py`, `controller/budget.py`, `configs/pricing.yaml` | Pre-call estimate, post-call actual, versioned price table, per-request USD and ms budget as hard filters | Cost ledger + estimate-vs-actual check |
| **R9** | Avoids harmful escalation | `controller/decision.py` (harm term `W > V`) + harm guard rule | A high-confidence verifier PASS blocks escalation even when the model *says* it is unsure; harm is measured, not assumed | `damaged` outcome rate per system |
| **R10** | Enforces strict budgets | `controller/budget.py` | Candidate-level filter + pre-call reservation; zero-budget and mid-episode-exhaustion are tested | Budget-adherence metric (target 100%) |
| **R11** | Independent evaluation of initial and final answers | `evaluation/graders.py` | Gold-answer comparison (math) and canonical test execution (code), separate from the challenge path | Outcome row: `initial_correct`, `final_correct`, `rescued`, `damaged` |
| **R12** | Record rescue vs damage | `evaluation/metrics.py` | 2×2 transition table per system: (initial correct?, final correct?) | `results.json` + generated `RESULTS.md` |
| **R13** | Four baselines | `evaluation/baselines.py` | `always_cheap`, `always_strong`, `confidence_threshold`, `neuroroute` | Paired comparison table, same items |
| **R14** | Solo, 24–48 h, ₹0, minimal infra | Phase plan (§4), `storage/jsonl.py`, single static UI page | No Postgres/Docker/LangGraph/XGBoost/bandits in MVP; JSONL storage; one HTTP adapter | Repo diff + run manifest |
| **R15** | Reject / abstain path | `domain/enums.py::Action`, safety pre-gate in episode runner | Safety rejection happens before utility ranking; abstention is an explicit action with its own utility | Episode with `action=abstain` + reason code |
| **R16** | Reproducible evidence | `evaluation/runner.py`, `artifacts/runs/` | Fixed item IDs, fixed seeds, config hash, git SHA, per-run metrics with CIs | Run manifest + report |

**What is deliberately absent from this mapping:** self-learning, calibration,
bandit policy, retrieval evidence, factual QA, React, Postgres. See §8.

---

## 2. Judging strategy

### 2.1 The one-sentence pitch

> "Most systems route on *how hard a question looks*. NeuroRoute-X routes on
> *what independent evidence says about the answer already produced*, and
> refuses to spend money unless the expected gain beats the cost — including
> the risk of making a correct answer wrong."

This framing matters because the judging panel will see four systems, three of
which are ordinary. The differentiator must be visible in the **trace** and in
the **harm metric**, not in a vague claim of "AI decides".

### 2.2 Criterion-by-criterion plan

| Criterion (weight) | What we build | Evidence we show | What judges see in the demo |
| --- | --- | --- | --- |
| **Technical Implementation (25%)** | Pure, typed decision engine separated from I/O; real sandboxed code execution; provider abstraction; budget accounting; deterministic tests | `pytest` output; decision trace with per-action EU; cost ledger; sandbox timeout test | A live trace panel: evidence → candidates → chosen action → cost. Point at the unit-test count and the "zero budget" test passing. |
| **Innovation & Originality (20%)** | Challenge-first evidence gating with *harm-aware* utility, rather than difficulty-based routing; explicit "do not escalate a verified-correct answer" rule | Side-by-side with the confidence-threshold baseline on the same item, showing different decisions for the same model output | Scenario 3: the baseline escalates because the model *sounds* unsure; NeuroRoute-X accepts because the checker proves it right. |
| **Problem Solving & Impact (20%)** | Measured cost–reliability trade-off on two domains; abstention; strict budget; rescue/damage accounting | Results table with N, accuracy, cost/query, cost per correct answer, rescue rate, damage rate, CIs | One chart: cost vs accuracy, four systems. One number: "X% of interventions rescued an answer; Y% damaged one." (filled from artifacts) |
| **User Experience (15%)** | Single-page demo: query input, budget slider, live trace, cost meter, verdict badge; unambiguous labels (`verified`, `unverified`, `assumed rate`) | Screenshots + live interaction; empty/error states | Judge changes the budget slider and watches the action change from `escalate` to `accept`. No jargon is left unexplained on screen. |
| **Scalability & Feasibility (10%)** | Stateless engine, config-driven models/challengers, JSONL→Postgres migration path, per-request budget, provider swap in one adapter | Architecture diagram; a second provider config swap; note on what changes at 10k req/day | Show `configs/models.yaml` swap and explain the scaling boundary honestly (no claim of production readiness). |
| **Presentation & Demonstration (10%)** | 5-minute scripted demo with three scenarios, live + recorded backup, slides with one architecture diagram and one results chart | Video + slide deck + README results section | A rehearsed narrative: problem → decision → evidence → result → limitation. |

### 2.3 What judges should *not* hear

- "It's self-learning" — not in the MVP, and no measurement supports it.
- "Calibrated confidence" — the MVP uses assumed/empirical group rates.
- "State of the art" — no benchmark claim is made.
- "It cuts cost by X%" — only the measured number from the run, with N and CI.
- "Novel" without the qualifier "integration of established ideas".

### 2.4 Where the demo can fail gracefully

Every scenario has a fallback (§5.5). The demo must never depend on a live
network call that has not been tested that morning, and cached replay must be
labeled as replay on screen.

---

## 3. Final MVP architecture

### 3.1 Minimal diagram

```
                 dataset item (math | code)
                            │
                            ▼
                 ┌─────────────────────┐
                 │  Run harness        │  evaluation/runner.py
                 │  (per system,       │  same items, same budget
                 │   same items)       │
                 └──────────┬──────────┘
                            ▼
                 ┌─────────────────────┐
                 │  Cheap model        │  providers/openai_compatible.py
                 │  (role: base)       │  → answer y0 + token usage
                 └──────────┬──────────┘
                            ▼
                 ┌─────────────────────┐
                 │  Challenge router   │  task_type → challenger
                 └────┬───────────┬────┘
                      ▼           ▼
            ┌──────────────┐  ┌──────────────────┐
            │ math_checker │  │ code_executor    │
            │ (SymPy)      │  │ (subprocess jail)│
            └──────┬───────┘  └────────┬─────────┘
                   └────────┬──────────┘
                            ▼
                 evidence: PASS | FAIL | INCONCLUSIVE | UNAVAILABLE
                            │
                            ▼
        ┌──────────────────────────────────────────────┐
        │  Decision engine (pure Python, no I/O)       │
        │  features → evidence prior → EU per action   │
        │  EU = p·V − (1−p)·W − λ$·cost − λt·latency   │
        │  hard budget filter · τ_gain hysteresis      │
        │  harm guard: verifier PASS blocks escalation │
        └───────┬───────────────────────┬──────────────┘
                │ accept/abstain        │ repair | escalate
                ▼                       ▼
        ┌───────────────┐      ┌─────────────────────┐
        │ final answer  │◄─────│ strong model        │
        │ = y0          │      │ + re-challenge (1×) │
        └───────┬───────┘      └──────────┬──────────┘
                │                         │
                └────────────┬────────────┘
                             ▼
                 ┌──────────────────────────┐
                 │ Independent grader       │  gold answer / canonical tests
                 │ (separate from challenger)│
                 └────────────┬─────────────┘
                              ▼
        outcome + cost + latency + decision trace → JSONL episode log
                              │
                              ▼
        metrics (paired, with CIs) → results.json → RESULTS.md / UI
```

### 3.2 Components

| Component | Module | Responsibility | Depends on |
| --- | --- | --- | --- |
| Domain | `domain/` | Enums, frozen models, utility math | stdlib, pydantic |
| Config | `config.py`, `configs/*.yaml` | Models, prices, budgets, thresholds | pydantic, pyyaml |
| Providers | `providers/` | One OpenAI-compatible adapter + fake provider; usage parsing | httpx |
| Challengers | `challengers/` | Answer extraction, math check, code execution | sympy |
| Controller | `controller/` | Features, evidence priors, cost, budget, decision | stdlib, domain |
| Storage | `storage/jsonl.py` | Append-only episode log, reader for analysis | stdlib |
| Evaluation | `evaluation/` | Datasets, graders, baselines, metrics, runner | stdlib |
| API | `api/` | `POST /infer`, `GET /episodes/{id}`, static UI | fastapi |
| UI | `api/static/index.html` | Query form, budget slider, trace view | vanilla JS |

### 3.3 The decision rule (MVP)

```
For each feasible action a ∈ {accept, repair, escalate, abstain}:

  r(a)  = empirical success rate for (task, evidence_state, action)
          estimated on the dev split; labelled "assumed group rate"
  U(a)  = r(a)·V − (1 − r(a))·W − λ_usd·Ĉ(a) − λ_ms·L̂(a)

feasible = { a : Ĉ(a) + spent ≤ B_usd  and  L̂(a) + elapsed ≤ B_ms }
best     = argmax U(a)
if best is an intervention and U(best) − U(accept) ≤ τ_gain:
    best = accept
```

Guards, in order:

1. **Safety pre-gate** (malformed/unsafe input) → reject, outside the ranking.
2. **Verified-correct guard** → if a task-appropriate challenger returns PASS
   with a reliable mechanism, accept. Do not escalate a proven answer even if
   the model's verbalized confidence is low.
3. **Budget guard** → filter infeasible actions; if none remain, accept `y₀`
   with `budget_exhausted=true`.
4. **Hysteresis** → interventions must clear `τ_gain` (config; selected on dev).
5. **Intervention cap** → at most one repair or escalation per episode.

`r(a)` is **not** a calibrated probability. The decision record carries
`rate_type: "empirical_group_rate"` and `calibration_status: "NONE"`. The UI
must display it as "historical success for this evidence pattern", not
"confidence".

### 3.4 What makes this "challenge-first"

Ordinary routing asks: *is the question hard?* NeuroRoute-X asks:
*what does independent evidence say about the answer we already have?*

| Signal | Ordinary difficulty router | NeuroRoute-X |
| --- | --- | --- |
| Model self-report | Primary signal | One weak feature among several |
| Question length/embedding | Primary signal | Not used in MVP |
| Symbolic check of the produced answer | Absent | Primary evidence |
| Test execution of the produced code | Absent | Primary evidence |
| Cost of the next action | Absent or soft | Hard constraint |
| Risk of harming a correct answer | Absent | Explicit utility term + guard |

This table is the honest description of the differentiator. It is an
integration of known ideas, not a new algorithm.

### 3.5 Storage choice (MVP)

**JSONL episode log** (`artifacts/runs/<run_id>/episodes.jsonl`), one record per
episode, append-only, flushed per line.

Why: zero dependencies, crash-safe, trivially inspectable, easy to diff, and
sufficient for ~1,000 episodes. SQLite is an acceptable substitute if the UI
needs indexed queries; the schema is the same. Postgres is deferred (§8).

Every record includes: `episode_id`, `run_id`, `system`, `item_id`, `task_type`,
`model_base`, `model_strong`, `answer_initial`, `evidence[]`, `candidates[]`,
`action`, `action_probability` (1.0 for all MVP baselines — logged anyway),
`answer_final`, `initial_correct`, `final_correct`, `rescued`, `damaged`,
`cost_usd_estimated`, `cost_usd_actual`, `latency_ms`, `config_hash`, `git_sha`.

### 3.6 Model availability strategy (₹0)

No provider is assumed free. The plan is a decision tree resolved by a
pre-flight check **before** Phase 2 is accepted:

| Option | Condition | Consequence for claims |
| --- | --- | --- |
| **A. One free-tier OpenAI-compatible provider offering both a small and a large model** | Terms verified at implementation time; rate limits sufficient for ~600–1,000 short calls | Full two-tier claim |
| **B. Local Ollama, small model only** (≤3B quantized; 8 GB RAM) + same model for "strong" with higher compute (best-of-n / repair) | Ollama install approved | Must be described as "higher-compute escalation", **not** a stronger model; H2 partially supported |
| **C. Local small model + one approved low-cost hosted strong model** | Maintainer approves a small spend cap | Full two-tier claim, with cost in USD reported honestly |
| **D. No model access at all** | — | Build against `FakeProvider` scripted on a tiny fixture set; demo is explicitly a mechanism demo, not a performance claim |

**Hardware finding:** 8 GB RAM rules out running two local 7B+ models
concurrently. A single 3B-class model is the realistic local fallback. This is
a constraint on the plan, not a benchmark result.

**Rules:**

- Verify free-tier terms (rate limits, data usage, model availability) on the
  day; do not rely on a provider being free.
- One adapter (`openai_compatible.py`) covers Groq / Gemini-compatible /
  OpenRouter / Ollama / vLLM — fewer moving parts.
- If the strong tier is unavailable at run time, the controller must degrade to
  `repair-only`, and every affected result is labeled as such. No silent
  substitution.
- Demo uses cached, recorded responses if the network fails (§5.5).

---

## 4. Exact implementation sequence

Estimated total: **~38 focused hours**, leaving 6–10 h buffer inside a 48 h
window. Each phase has a hard exit gate; do not start the next phase until the
gate passes.

### Phase 1 — Core domain and data models (~4 h)

**Goal:** A typed, importable core with no network, no model, no UI.

**Files**

| File | Purpose |
| --- | --- |
| `pyproject.toml` | Package + deps (`pydantic`, `pytest`, `ruff`), pytest/ruff config |
| `.gitignore` | `.env`, data, artifacts, caches |
| `.env.example` | Env var names only |
| `src/neuroroute/__init__.py` | Version only |
| `src/neuroroute/config.py` | Load and validate YAML config; env overrides |
| `src/neuroroute/errors.py` | `ProviderError`, `BudgetExceeded`, `ChallengerError`, `PolicyError` |
| `src/neuroroute/domain/enums.py` | `TaskType`, `Action`, `EvidenceStatus`, `RateType` |
| `src/neuroroute/domain/models.py` | `Budget`, `Answer`, `EvidenceItem`, `CandidateEvaluation`, `Decision`, `Episode`, `Outcome` |
| `src/neuroroute/domain/scoring.py` | Utility function, normalization, feasibility check |
| `tests/unit/test_scoring.py` | Truth-table tests for utility ordering |
| `tests/unit/test_models.py` | Validation, frozen invariants, enum round-trip |

**Dependencies:** `pydantic>=2`, `pyyaml`, `pytest`, `ruff` (dev only).

**Expected output:** `python -c "import neuroroute"` works offline; a hand-built
`Episode` serializes to JSON and back.

**Acceptance criteria**

- No import of `httpx`, `fastapi`, `sympy`, or any provider SDK in `domain/`.
- `U(accept)` with a verified-correct answer exceeds `U(escalate)` given any
  positive escalation cost — the harm-avoidance invariant is a unit test.
- Invalid budget (negative, zero) is rejected at construction with a clear error.
- JSON round-trip preserves all fields, including `rate_type`.

**Tests required:** utility truth table (8–10 cases), feasibility filter,
budget invariants, model validation errors.

---

### Phase 2 — Model provider abstraction (~4 h)

> **Status (2026-12-01):** Phase 2.1 only is implemented — protocol per action
> (initial/repair/escalation), deterministic mocks, typed execution results and
> a minimal orchestrator. The real adapter, YAML config and pricing below are
> **not** built. See `docs/PHASE2_REPORT.md`.

**Goal:** One adapter, one fake, real token accounting, no decision logic.

**Files**

| File | Purpose |
| --- | --- |
| `src/neuroroute/providers/base.py` | `LLMProvider` protocol; `Completion` (text, tokens, latency, finish reason) |
| `src/neuroroute/providers/openai_compatible.py` | Async HTTP client for any OpenAI-compatible endpoint; timeout, 1 retry, usage parsing |
| `src/neuroroute/providers/fake.py` | Scripted responses from YAML; deterministic; no network |
| `src/neuroroute/providers/__init__.py` | Factory by name/role |
| `configs/models.yaml` | Model IDs, roles, base URLs (env-referenced), temperature |
| `configs/pricing.yaml` | Per-model input/output prices, `as_of`, source note |
| `tests/unit/test_provider_contract.py` | Fake and real adapter satisfy the same protocol |
| `tests/unit/test_usage_accounting.py` | Token→USD math; unknown model raises |
| `tests/fixtures/provider_scripts.yaml` | Canned responses for tests |

**Dependencies:** `httpx`, `pyyaml`, `pydantic-settings`.

**Expected output:** a scripted episode generates an answer through
`FakeProvider`; a manual smoke call (only if a provider is verified available
and free) succeeds once.

**Acceptance criteria**

- Missing base URL/key fails at startup with an actionable message — never
  silently falls back.
- Timeout maps to `ProviderError` with the model ID and elapsed time.
- Unknown model in `pricing.yaml` raises; it must not default to `$0`.
- `FakeProvider` is fully deterministic across runs.

**Tests required:** protocol conformance, token accounting, unknown model,
timeout path, retry-does-not-double-count.

---

### Phase 3 — Initial generation and challenge engines (~6 h)

**Goal:** Real answers, real evidence, honest failure states.

**Files**

| File | Purpose |
| --- | --- |
| `prompts/solve_math_v1.txt` | Math prompt: show work, final line `Answer: <value>` |
| `prompts/solve_code_v1.txt` | Code prompt: single fenced Python block |
| `prompts/repair_math_v1.txt` | Repair prompt including counterexample |
| `prompts/repair_code_v1.txt` | Repair prompt including failing test |
| `src/neuroroute/challengers/base.py` | `Challenger` protocol, `ChallengeResult` |
| `src/neuroroute/challengers/extraction.py` | Answer/code extraction with explicit failure |
| `src/neuroroute/challengers/math_checker.py` | SymPy parse + numeric comparison; PASS/FAIL/INCONCLUSIVE |
| `src/neuroroute/challengers/code_executor.py` | Subprocess jail: temp dir, rlimits, timeout, output cap |
| `tests/unit/test_extraction.py` | `\boxed{}`, "Answer:", last line, no answer, malformed code fence |
| `tests/unit/test_math_checker.py` | Correct, incorrect, unparseable, ambiguous |
| `tests/unit/test_code_executor.py` | Pass, fail, timeout, memory blow-up, truncation, syntax error |

**Dependencies:** `sympy`.

**Expected output:** for a given `(item, answer)`, the correct challenger
returns a structured result; unparseable answers return `INCONCLUSIVE`, never
PASS.

**Acceptance criteria**

- **No PASS on parse failure.** Explicit test.
- Executor never uses `shell=True`; code is passed via a file.
- Timeout kills the process group; memory limit enforced where the OS supports
  it.
- A failing test returns the failing assertion in `detail`.
- Extraction failures are counted and reported as `INCONCLUSIVE` coverage.

**Tests required:** the three test files above, plus a sandbox escape smoke test
(attempt `os.system`, assert the jail still terminates on timeout).

**Security note:** without Docker, isolation is **process-level, not
container-level**. Acceptable only for benchmark-generated code on a local
machine. Never expose this executor to public input. This is a documented
weakening of `AGENTS.md` §8 (see §9, C3).

---

### Phase 4 — Intervention controller (~6 h)

**Goal:** The brain. Pure functions, full trace, strict budgets.

**Files**

| File | Purpose |
| --- | --- |
| `src/neuroroute/controller/cost_model.py` | Estimate tokens/USD/latency per action from price table + measured latency |
| `src/neuroroute/controller/budget.py` | Reserve, reconcile, remaining; hard feasibility |
| `src/neuroroute/controller/features.py` | Fixed-order features: task, evidence statuses, answer length, model tier, budget fraction |
| `src/neuroroute/controller/evidence_prior.py` | Empirical success rates per (task, evidence state, action) from dev episodes; cached JSON |
| `src/neuroroute/controller/decision.py` | Candidate evaluation, harm guard, hysteresis, selection, trace |
| `configs/budget.yaml` | `V`, `W`, `λ_usd`, `λ_ms`, `τ_gain`, default budgets |
| `tests/unit/test_budget.py` | Zero budget, exhaustion mid-episode, reservation |
| `tests/unit/test_cost_model.py` | Token math, unknown model, estimate ≠ actual |
| `tests/unit/test_decision.py` | Accept/repair/escalate/abstain truth tables, harm guard, hysteresis, ties |
| `tests/unit/test_evidence_prior.py` | Sparse data → documented fallback, never a fabricated rate |

**Dependencies:** none new (stdlib `json`, `statistics`).

**Expected output:** `decide(episode, evidence, budget) -> Decision` with every
candidate's estimate recorded.

**Acceptance criteria**

- Zero budget → `accept` (or `abstain`), never a provider call.
- Verifier PASS + low verbalized confidence → `accept`, with
  `guard="verified_correct"` in the trace.
- Verifier FAIL + budget → `escalate` only if `U(escalate) > U(accept) + τ_gain`.
- `abstain` chosen when no action clears the threshold and the prior is very
  low; reason code recorded.
- No decision exceeds the declared budget — property test over random cases.
- Every decision stores `rate_type="empirical_group_rate"` and a candidate table.

**Tests required:** the four files above; add a property-style randomized test
(100 random budgets/evidence states) asserting budget adherence and determinism.

---

### Phase 5 — Independent evaluation and cost tracking (~5 h)

**Goal:** Trustworthy labels, rescue/damage accounting, reproducible runs.

**Files**

| File | Purpose |
| --- | --- |
| `src/neuroroute/evaluation/datasets.py` | Load GSM8K subset + HumanEval/MBPP subset; stable `item_id`; dev/eval split file |
| `src/neuroroute/evaluation/graders.py` | Math gold comparison (normalized numeric, tolerance); code canonical test runner (separate process) |
| `src/neuroroute/evaluation/metrics.py` | Accuracy, rescue, damage, cost/query, cost/correct, latency p50/p95, intervention rate, budget adherence, bootstrap CI |
| `src/neuroroute/storage/jsonl.py` | Append/read episodes; schema validation; run manifest |
| `scripts/download_data.py` | Fetch datasets into `data/raw/` (network only when run) |
| `scripts/run_experiment.py` | CLI: config → run → artifacts |
| `tests/unit/test_graders.py` | Numeric normalization, tolerance, code pass/fail, timeouts |
| `tests/unit/test_metrics.py` | Rescue/damage truth table, zero-correct edge case, CI width sanity |
| `tests/integration/test_event_log.py` | Write/read round-trip; crash-truncated last line tolerated |

**Dependencies:** none new; `datasets` library optional (prefer direct JSON
download to avoid a heavy dependency).

**Expected output:** one run directory containing `episodes.jsonl`,
`manifest.json`, `metrics.json`, and a human-readable `RESULTS.md`.

**Acceptance criteria**

- `rescued = (not initial_correct) and final_correct`; `damaged = initial_correct and (not final_correct)` — unit-tested truth table.
- Cost per correct answer returns `null`, not `0` or `inf`, when zero correct.
- Every metric function documents its definition and handles `N=0`.
- The grader never imports the challenger (checked by a test/import audit).
- Manifest includes config hash, git SHA, dataset hash, seed, timestamps.

**Tests required:** grader unit tests, metric truth tables, JSONL round-trip,
manifest completeness assertion.

**Known methodological caveat (must appear in `RESULTS.md`):** for code, the
challenger runs the *same* canonical tests the grader uses. Detection is
therefore near-perfect by construction. The report must say this and must not
present code-domain "detection AUROC" as an achievement. Mitigation options are
in §10 (D33).

---

### Phase 6 — Baseline experiments (~4 h)

**Goal:** Four systems, same items, paired results, no manual numbers.

**Files**

| File | Purpose |
| --- | --- |
| `src/neuroroute/evaluation/baselines.py` | `always_cheap`, `always_strong`, `confidence_threshold`, `neuroroute` |
| `configs/experiments/mvp.yaml` | Dataset paths, split, systems, budget, seeds, spend cap |
| `src/neuroroute/evaluation/runner.py` | Executes systems on identical item IDs; resumes from JSONL |
| `tests/unit/test_baselines.py` | Each baseline's action policy is deterministic and budget-respecting |
| `tests/integration/test_runner_resume.py` | Interrupted run resumes without duplicating episodes |

**Dependencies:** none new.

**Expected output:** `artifacts/runs/<run_id>/metrics.json` with four systems,
per domain and pooled, plus CIs.

**Acceptance criteria**

- All systems see identical item IDs (asserted by the runner).
- The confidence baseline's threshold is chosen on `dev` only; the chosen value
  is recorded.
- A `--max-spend` flag aborts cleanly; partial runs are labeled partial.
- Results are generated by script; no number is typed by hand.

**Tests required:** baseline policy tests, resume idempotency, spend-cap abort.

**Planning parameters (not results):** math ~120 items, code ~80 items,
dev/eval split 50/50. Final sizes are set after measuring actual latency on 10
items and extrapolating against the remaining time. If the pilot implies more
than ~4 h for one system, shrink the set; do not silently cut items mid-run.

---

### Phase 7 — API and frontend demonstration (~5 h)

**Goal:** A judge can use it without a terminal.

**Files**

| File | Purpose |
| --- | --- |
| `src/neuroroute/api/app.py` | FastAPI app, lifespan, error mapping, static mount |
| `src/neuroroute/api/schemas.py` | Request/response models; explicit `rate_type`, `calibration_status`, `degraded` |
| `src/neuroroute/api/routes.py` | `POST /infer`, `GET /episodes/{id}`, `GET /health` |
| `src/neuroroute/api/static/index.html` | Single page: query box, task selector, budget slider, verdict, trace, cost meter |
| `src/neuroroute/api/static/app.js` | Fetch + render trace; no build step |
| `tests/integration/test_api.py` | Happy path, invalid request, zero budget, degraded mode |

**Dependencies:** `fastapi`, `uvicorn`.

**Expected output:** `uvicorn` starts; a query returns an answer plus a trace
that matches the stored JSONL record.

**Acceptance criteria**

- Response contains no field named `confidence`.
- `rate_type` and `calibration_status` are visible in the API and the UI.
- Zero budget returns an answer with `action=accept` and `budget_exhausted=true`,
  not a 500.
- UI works with no build tooling; no external CDN required at demo time
  (offline-safe CSS/JS in the repo).
- Latency and cost are displayed per stage, not just in total.

**Tests required:** API happy path, schema validation, budget path, health,
trace/episode consistency.

**Frontend choice:** static HTML/JS rather than React (deviation from the
original preference, justified by time and offline safety — §10, D34).

---

### Phase 8 — Testing, presentation, demo preparation (~4 h)

**Goal:** Freeze, verify, record, rehearse.

**Files**

| File | Purpose |
| --- | --- |
| `tests/e2e/test_demo_scenarios.py` | The three demo scenarios run headlessly and assert the expected action class |
| `scripts/make_results.py` | Regenerate charts + `RESULTS.md` from `metrics.json` |
| `scripts/replay_episode.py` | Render a stored episode in the UI without a model call |
| `docs/DEMO_SCRIPT.md` | Minute-by-minute demo with exact clicks and fallback lines |
| `docs/RESULTS.md` (generated) | Results table with N, CIs, cost, caveats |
| `docs/SLIDES_OUTLINE.md` | 8-slide outline mapped to judging criteria |
| `artifacts/runs/<run_id>/` | Frozen evidence bundle |

**Dependencies:** none new.

**Expected output:** a rehearsed 5-minute demo, a recorded backup video, and a
results document whose every number is reproducible from a committed command.

**Acceptance criteria**

- Full `pytest` suite green in under 60 s (unit) and under 5 min (integration).
- Demo runs offline in replay mode.
- Every claim in slides maps to an artifact path (claim audit table).
- No secret, dataset, or model weight is committed.
- README status updated from "documentation only" only after results exist.

**Tests required:** E2E scenario assertions; a claim-audit checklist reviewed
manually.

---

### 4.1 Cross-phase rules

- Commit at the end of each phase with a working test suite.
- Tag the commit (`phase-1`, `phase-2`, …) so a regression is attributable.
- Freeze scope at the end of Phase 6. Phase 7–8 are polish, not features.
- If a phase overruns by >50%, cut from §8's optional list, not from mandatory
  quality.

---

## 5. Live demonstration plan

### 5.0 Demo shape (5 minutes)

| Time | Segment | Content |
| --- | --- | --- |
| 0:00–0:40 | Problem | Cheap answers are fluent but sometimes wrong; escalation is blind and costly |
| 0:40–1:20 | Mechanism | One slide: evidence → expected utility → action, budget as hard constraint |
| 1:20–4:20 | Three scenarios | Live, with trace panel visible; fall back to replay if needed |
| 4:20–5:00 | Results + limits | One chart, three numbers, explicit caveats |

### 5.1 Scenario A — Correct answer accepted without escalation

**Setup:** A math item the cheap model solves correctly (selected from the dev
log, not hand-picked at demo time).

**What happens:** cheap model answers; `math_checker` returns PASS with the
computed value; controller computes `U(accept) > U(escalate)` and accepts.

**What to point at on screen:**

1. Evidence panel: `math_symbolic: PASS` (independent of the model's wording).
2. Candidate table: `accept` EU vs `escalate` EU, with the escalation price.
3. Action badge: `accept`, `guard=verified_correct`, cost = base call only.
4. Contrast: the confidence-threshold baseline would escalate here because the
   model's verbalized confidence was below threshold — show the recorded
   baseline decision for the same item (from the run log).

**Judge takeaway:** the controller does not spend money to confirm what is
already proven.

**Fallback:** if the selected item's live answer differs (non-determinism),
switch to the stored episode and label it "recorded replay".

---

### 5.2 Scenario B — Incorrect answer detected and repaired

**Setup:** A math item where the cheap model makes an arithmetic or
substitution error (found in the dev log where `math_checker=FAIL`).

**What happens:** checker returns FAIL with a counterexample (computed value vs
stated value); controller escalates/repairs within budget; the repair prompt
includes the counterexample; re-check passes; the independent grader confirms
the final answer matches gold.

**What to point at:**

1. Evidence FAIL and the specific counterexample — not a vague "low score".
2. Decision trace: EU comparison and the chosen action, with cost estimate.
3. Post-intervention evidence: PASS on the repaired answer.
4. Outcome cell: `rescued=true`, and the cost of the rescue (USD and ms).
5. The same item under `always_cheap` → wrong; under `always_strong` → cost.

**Judge takeaway:** verification produces an actionable artifact (the
counterexample), not just a label.

**Fallback:** if the live model happens to answer correctly, use the recorded
episode for that item and state that it is a replay of a measured failure.

---

### 5.3 Scenario C — Escalation avoided when it would be harmful or wasteful

This scenario carries the "avoid harmful escalation" claim, so it must be
**discovered from data, never scripted**.

**Primary version (harmful escalation):** find a dev/eval item where the cheap
model is correct and the strong model is wrong. On that item, the controller
sees checker PASS and accepts; the `always_strong` baseline returns a wrong
answer.

**What to point at:**

1. Cheap answer + PASS evidence.
2. The recorded strong-model answer for the same item, marked wrong by the
   grader.
3. The controller's decision (`accept`, no escalation) vs `always_strong`
   (`wrong`).
4. The aggregate `damaged` rate across the run — this is the measured version
   of the same phenomenon, not a single anecdote.

**Secondary version (wasteful escalation):** if no cheap-correct/strong-wrong
item exists in the sampled set, demo a cheap-correct item where the
confidence baseline escalates unnecessarily. Label it clearly as
**"unnecessary escalation avoided"**, and state that no harmful-escalation case
was observed in this sample. Do **not** present a wasteful case as a harmful
one.

**Tertiary version (budget):** set the budget slider to a value that cannot
fund escalation; the controller accepts with `budget_exhausted=true`. This
demonstrates hard budget semantics under adversarial input.

**Judge takeaway:** the system optimizes final answer quality, not "amount of
compute spent", and harm is measured rather than assumed.

---

### 5.4 Demo data discipline

- Scenario items are selected by a documented query over the run log (e.g.
  "first item in eval where checker=PASS and strong=wrong"), not by browsing
  answers and picking flattering ones.
- The selection query is committed in `docs/DEMO_SCRIPT.md`.
- Any hand-picked example is labeled "illustrative" and is not used as evidence
  in the results table.

### 5.5 Failure fallbacks

| Failure | Fallback |
| --- | --- |
| No network / provider down | Replay mode from `episodes.jsonl`; UI shows a "replay" badge |
| Provider rate limit | Pre-warm: cache responses for the three scenario items before the session |
| Live latency too high | Pre-recorded screen capture of the same scenario |
| Model outputs differ | Stored episode replay, disclosed aloud |
| UI bug | CLI trace renderer (`scripts/replay_episode.py`) prints the same decision table |
| Judge asks about a number not in results | Say "not measured" — never improvise |

---

## 6. Risk register

Likelihood/impact: H/M/L. Owner is the solo developer.

| ID | Risk | L | I | Mitigation | Trigger to act |
| --- | --- | --- | --- | --- | --- |
| **K1** | No usable free model access (₹0) | H | H | Pre-flight provider check before Phase 2; fallback ladder A→B→C→D (§3.6); request approval for a small cap only if needed | Provider returns 401/429 twice |
| **K2** | 8 GB RAM cannot run a useful local model alongside tooling | H | M | Use a ≤3B quantized model locally; close other apps; run experiments sequentially; prefer hosted free tier for the strong role | Swap/thrash or >60 s per answer |
| **K3** | Free-tier rate limits break a 600–1000 call experiment | H | H | Hard request cap; exponential backoff; resumable JSONL; split runs across days; shrink N if needed | 429 rate >5% of calls |
| **K4** | No Docker → weak code sandbox | M | H | Process jail with rlimits, no shell, temp dir, timeout; run only benchmark code; document limitation; never expose publicly | Any generated code touches the network or filesystem outside tmp |
| **K5** | Code challenger and grader use the same tests (circularity) | H | M | Disclose in `RESULTS.md`; do not compute "detection AUROC" for code; optional held-out test split (D33) | Results look implausibly good for code |
| **K6** | Math answer extraction fails often | M | M | Robust extractor + explicit `INCONCLUSIVE`; report coverage; do not impute | INCONCLUSIVE >30% on dev |
| **K7** | Time overrun | H | H | Hard phase gates; freeze scope after Phase 6; cut §8 optional items first | Any phase >1.5× estimate |
| **K8** | Threshold/hyperparameter overfitting | M | M | Tune on dev only; evaluate once on eval; record chosen values; report CIs | Threshold chosen after seeing eval |
| **K9** | Non-deterministic model outputs make demo flaky | H | M | Temperature 0 where supported; cached scenario responses; replay fallback; report variance | Same item gives different answer on retry |
| **K10** | Dataset licensing or download failure | L | M | Verify licenses; cache raw data locally; fall back to a smaller public subset; do not commit data | 404 or unclear license |
| **K11** | Benchmark contamination inflates results | M | M | Acknowledge in limitations; no generalization claim; report per-domain | Judge asks about training data |
| **K12** | Judges perceive the project as "just routing" | M | H | Lead with the harm metric, the verified-correct guard, and hard budgets; show the trace, not just outcomes | Pitch feels like a router comparison |
| **K13** | Cost accounting wrong or misleading (local = free) | M | M | Record tokens, estimated vs actual, and GPU/CPU seconds; state the cost basis on every chart | Estimate/actual gap >20% |
| **K14** | Demo machine fails or network dies | M | H | Offline replay mode; recorded video; CLI fallback; test the full demo the morning of | Any live step fails in rehearsal |
| **K15** | Scope creep (adding QA domain, React, Postgres) | H | H | §8 lists are binding; any addition requires dropping an equal-cost mandatory item | A "quick addition" is proposed |
| **K16** | Secret leak in repo | L | H | `.env` gitignored; `.env.example` names only; pre-commit grep for key patterns | Any key appears in `git diff` |

**Top three risks to watch daily:** K1 (model access), K3 (rate limits), K7
(time). They are correlated: a slow/failing provider consumes the time budget.

---

## 7. Final deliverables

### 7.1 Submission checklist

| # | Deliverable | Path / form | Done when |
| --- | --- | --- | --- |
| 1 | Working application | `src/neuroroute/`, `uvicorn` start command in README | A fresh clone + documented env vars runs one episode |
| 2 | Source code | Git repository, tagged `v1.0-hackathon` | Tests green; no secrets; license file present |
| 3 | Test suite | `tests/` | `pytest` green; decision-path coverage ≥90% |
| 4 | Evaluation results | `artifacts/runs/<run_id>/` + `docs/RESULTS.md` | Every number regenerable by `scripts/run_experiment.py` + `scripts/make_results.py` |
| 5 | Architecture documentation | `docs/TECHNICAL_ARCHITECTURE.md` + MVP profile in this blueprint | Diagram matches the code |
| 6 | README | `README.md` | Status, setup, usage, results table, limitations, cost basis |
| 7 | Demonstration | Live 5-min demo + recorded MP4 | Rehearsed twice; offline fallback tested |
| 8 | Presentation | `docs/SLIDES_OUTLINE.md` → PDF/PPT | 8 slides, each mapped to a judging criterion |
| 9 | Claim audit | Table in `docs/RESULTS.md` | Every claim → artifact path; unsupported claims removed |
| 10 | Model/pricing provenance | `configs/models.yaml`, `configs/pricing.yaml` | `as_of` date and source note present |
| 11 | Dataset provenance | `docs/RESULTS.md` | Dataset names, versions, licenses, hashes |
| 12 | Limitations statement | `README.md` + `RESULTS.md` | Includes code-circularity, contamination, small N, no self-learning |

### 7.2 Results document minimum contents

- Per-domain and pooled table: system, N, accuracy [95% CI], cost/query,
  cost per correct answer, latency p50/p95.
- Rescue/damage table per system.
- Intervention rate and intervention precision.
- Budget adherence (must be 100%).
- Calibration statement: "no calibrated probabilities in this MVP" unless a
  calibration artifact exists.
- What did not work.
- Threats to validity, explicitly including code test circularity and small N.

### 7.3 Presentation outline (8 slides)

1. Title + one-sentence pitch.
2. The failure mode: fluent, confident, sometimes wrong; escalation is blind.
3. Insight: challenge the *answer*, not the *question*.
4. Architecture (one diagram, three boxes).
5. Decision rule (one formula, one guard).
6. Results (one chart, three numbers with CIs).
7. Demo screenshots (three scenarios).
8. Limitations + what is next.

---

## 8. Scope protection

### 8.1 Mandatory MVP (cannot ship without these)

| Item | Why mandatory |
| --- | --- |
| Two configured model tiers (real escalation call) | Core premise |
| Math + code domains | Core premise; both have objective graders |
| Math symbolic challenge + sandboxed code execution | Challenge-first differentiator |
| Pure decision engine with evidence, cost, latency, harm, budget | Technical criterion |
| Verified-correct guard (no escalation of proven answers) | The "avoid harmful escalation" claim |
| Independent grader + rescue/damage accounting | Evidence for impact |
| Four baselines on identical items | Fair comparison |
| Metrics with N and CIs, generated by script | Research integrity |
| JSONL episode log + reproducible run manifest | Auditability |
| Minimal FastAPI + single-page UI | UX criterion |
| Unit tests on decision, budget, cost, extraction, challengers | Technical criterion |
| README, results doc, demo, slides, limitations | Presentation + honesty |

### 8.2 Optional stretch (only if mandatory is done and time remains)

Ordered by value per hour:

1. **Abstention policy demo** (action already exists; add one tuned rule and a
   UI state) — ~2 h.
2. **Self-consistency challenger** (k=3 agreement) as a second evidence signal
   — ~3 h, but multiplies API calls.
3. **Learned success model** (logistic regression on logged features) with
   cross-validated AUC — ~4 h, only if ≥300 episodes exist.
4. **Calibration** (Platt, cross-fitted) with reliability diagram — ~4 h, only
   with enough labels; otherwise explicitly skipped.
5. **Epsilon exploration + off-policy estimate** — ~6 h, only if the bandit
   story is needed; otherwise defer.
6. **Second provider swap demonstration** — ~1 h, good scalability evidence.
7. **React UI** — ~6 h, low value relative to a polished static page.
8. **Third domain (factual QA)** — ~8 h plus label auditing; high risk, low
   time.

### 8.3 Explicitly out of scope for the hackathon

- LinUCB / contextual bandits and any "self-learning" claim.
- PostgreSQL, Docker Compose, LangGraph, XGBoost, Redis, queues.
- Retrieval-augmented evidence, web search, multi-hop QA.
- Fine-tuning, model training, GPU optimization.
- Multi-step agentic episodes (>1 intervention).
- Auth, multi-tenancy, rate limiting beyond a local cap.
- Streaming responses.
- Production deployment, K8s, observability stack.

### 8.4 Future research (post-hackathon, not claimed now)

- Randomized exploration + doubly robust policy evaluation (the original RQ3).
- Calibrated success probabilities and selective prediction with conformal
  guarantees.
- Value-of-information probe selection (run a challenger only if it can change
  the decision).
- Harm-aware learned policy trained on validated outcomes.
- Generalization to open-ended domains with audited judges.

### 8.5 Change-control rule

Adding any item from §8.2 requires removing an equal-or-greater time cost from
the plan, in writing, in this document. Adding an item from §8.4 is forbidden
during the hackathon.

---

## 9. Contradictions between existing documentation and this brief

These are recorded, not silently resolved. No existing research document has
been modified. Each row proposes a resolution to apply **after approval**.

| ID | Existing statement (source) | Brief's requirement | Impact | Proposed resolution |
| --- | --- | --- | --- | --- |
| **C1** | LangGraph orchestrates every episode (`TECHNICAL_ARCHITECTURE.md` §4; `README.md` roadmap; `PROJECT_STRUCTURE.md`) | LangGraph not required for MVP | Architecture, file tree, phase plan | MVP uses a plain `evaluation/runner.py` + `api/routes.py` calling the engine directly. Add an "MVP profile" note to the architecture doc after approval. LangGraph remains the post-MVP orchestrator. No research claim changes. |
| **C2** | PostgreSQL with Alembic, JSONB, propensity columns (`TECHNICAL_ARCHITECTURE.md` §9; `OPEN_DECISIONS.md` D10) | SQLite or JSONL for initial storage | Storage layer, tests | MVP uses JSONL; SQLite optional. Keep the same field set so migration is mechanical. Update D10 to "JSONL now, Postgres post-MVP". |
| **C3** | Untrusted code must run in a container with no network (`AGENTS.md` §8; `TECHNICAL_ARCHITECTURE.md` §12) | No Docker required | Security posture of the code challenger | Documented weakening: process-level jail, benchmark code only, never public input. `AGENTS.md` §8 to be amended with an explicit MVP exception and its limits. This is a real reduction in isolation strength and must be stated in `RESULTS.md`. |
| **C4** | Three domains incl. factual QA (`RESEARCH_PROBLEM.md` §9; `EXPERIMENT_PLAN.md` §2) | Two domains: math + code | Datasets, metrics, claims | MVP evaluates two domains; factual QA becomes future work. No measured claim is retracted (none exist). Scope section to be updated after approval. |
| **C5** | Self-learning routing policy is "core innovation #3"; RQ3/H3 are central (`README.md` §2; `RESEARCH_PROBLEM.md` §3–4) | Self-learning optional, not mandatory | The headline claim set | MVP supports **RQ1 (challenge value) and RQ2 (predictive gating)**; RQ3/H3 are deferred and must not be claimed. H4 is evaluated descriptively (rescue/damage rates plus the harm guard), but no learned harm-aware policy is trained. Update README's three-innovation framing to "two implemented, one deferred" after approval. |
| **C6** | Local-first open-source models; hosted APIs opt-in with approval (`AGENTS.md` §7; `OPEN_DECISIONS.md` D1) | Hosted APIs acceptable, ₹0 budget | Model selection, cost model, demo reliability | Unresolved (D31). Blueprint defines a decision tree A–D and forbids assuming any provider is free. No claim may say "zero cost" — cost basis is stated per run. |
| **C7** | Experiment plan has E0–E8, baselines B0–B7, ORACLE, OPE (`EXPERIMENT_PLAN.md`) | Four baselines, simpler run | Effort, reportable claims | MVP executes a subset: harness sanity (E0-lite), four baselines, rescue/damage, frontier at one budget. No OPE, no ORACLE. The plan doc stays as the research roadmap; this blueprint governs the hackathon run. |
| **C8** | Full `src/` tree incl. `training/`, `orchestration/`, `validation/`, `storage/repositories.py` (`PROJECT_STRUCTURE.md`) | Minimal MVP | File count, time | MVP creates a subset (see §3.2/Phase 1 files). Deferred modules remain in the proposed tree as post-MVP work. |
| **C9** | Integration tests use Docker Postgres (`AGENTS.md` §5; D10) | No Postgres/Docker | Test strategy | Integration tests use JSONL/SQLite. `AGENTS.md` §5 to be amended for the MVP phase; the Postgres requirement returns post-MVP. |
| **C10** | Propensities non-nullable from the first schema (`AGENTS.md` §3.5; ADR 0002) | Self-learning optional; no bandit | Logging schema | Keep the field, set `action_probability=1.0` for deterministic policies. This satisfies the invariant but does **not** enable valid off-policy evaluation — and the report must not imply otherwise. |
| **C11** | React frontend preferred (`README.md` §6; D16) | Frontend introduced after core engine | UI scope | MVP uses a static HTML/JS page served by FastAPI. Deviation justified by time and offline safety. D16 to be updated. |
| **C12** | "Do not claim calibrated confidence" across docs (`AGENTS.md` §2.3) | No calibration in MVP | Decision math | Fully consistent. The blueprint renames the internal quantity to `empirical_group_rate` and adds `rate_type`, so the MVP cannot accidentally present it as a probability. No change needed; this is a strengthening. |

**Nothing above changes a reported result, because no results exist yet.** The
only substantive change is to the *claim set*: RQ3/"self-learning" moves from
core to deferred. That must be reflected in `README.md` and
`RESEARCH_PROBLEM.md` §5 after approval — not before.

---

## 10. Unresolved decisions

These extend `docs/OPEN_DECISIONS.md`. New IDs are D31–D36; they should be
appended to the register after approval.

| ID | Question | Options | Recommendation | Blocks |
| --- | --- | --- | --- | --- |
| **D31** | Which model provider supplies the two tiers at ₹0? | (A) free-tier hosted small+large; (B) local ≤3B only, same-model higher compute; (C) local + approved tiny spend; (D) scripted fake only | Resolve by pre-flight test on the day; prefer A if terms verified, else B, and downgrade the "stronger model" claim accordingly | Phase 2/3 |
| **D32** | What is the confidence signal for the baseline B3? | Verbalized confidence prompt; token logprobs where available; self-consistency agreement (k=3) | Verbalized confidence (cheapest, universally available), explicitly labeled uncalibrated. Logprob/agreement as stretch. | Phase 6 |
| **D33** | How to reduce code-challenger/grader circularity? | (a) disclose only; (b) split available tests into visible/hidden halves; (c) use MBPP where multiple assertions allow a split | (b) where the dataset permits, else (a) with explicit disclosure | Phase 5/6 |
| **D34** | Static page vs React? | Static HTML/JS; React via CDN; React build | Static page for the hackathon (offline-safe, no build step) | Phase 7 |
| **D35** | Demo fallback policy | Live only; live + replay; pre-recorded only | Live with replay fallback and a recorded video | Phase 8 |
| **D36** | Is abstention enabled in the MVP? | Always available as an action; tuned rule; UI-only state | Implement the action and a simple threshold rule; if time is short, restrict to "no feasible action + low prior" | Phase 4 |

**Still open from the existing register and now urgent:** D1 (models), D9
(sandbox), D12 (latency target), D16 (frontend), D18 (primary endpoint). D5
(exploration) is resolved for the hackathon by **not doing it**.

**Not resolved by design:** the official SNH-AI-02 rulebook contents. See §0.3.

---

## 11. Approval checklist

Before any code is written, confirm:

1. **D31** — model access path (this is the single highest-risk decision).
2. **D2/C4** — two domains (math + code) confirmed as final for the hackathon.
3. **C5** — acceptance that "self-learning" is deferred and will not be claimed.
4. **C3** — acceptance of the weaker (process-level) sandbox for benchmark code.
5. **C2/C11** — JSONL + static UI instead of Postgres + React for the MVP.
6. Whether the official SNH-AI-02 rulebook adds mandatory requirements not
   reflected in §1.

Once approved, the first action is Phase 1 (core domain), which requires no
model, no network, and no spend.
