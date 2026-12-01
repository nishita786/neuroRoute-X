# Proposed Project Structure

**Status:** Proposal, with an implemented Phase 1 plus Phase 2.1 subset marked
✅. The rest of the tree is a target, not a commitment to create every file on
day one. Files are created when a phase needs them (see §4 and §3.18).

---

## 1. Design rationale for the layout

- **`src/` layout** prevents accidental imports of the working directory and
  forces an installable package (`pip install -e .`), which keeps tests honest.
- **`domain/` and `controller/` are dependency-light.** They import only the
  standard library, Pydantic, and NumPy. This is what makes the decision logic
  testable without a database, a model, or a web server.
- **One package per concern.** `providers`, `challengers`, `validation`, and
  `storage` each have a `base`/protocol plus a registry, so new
  implementations are additive.
- **`training/` and `evaluation/` are offline.** They may import anything, but
  nothing in the serving path imports them. This prevents accidental leakage of
  experiment code into the API.
- **Config is data.** Model roles, prices, challenger settings, budgets, and
  experiment definitions live in YAML, validated at load time.
- **Artifacts are separate from code.** Runs, plots, and trained policy files
  are written to a gitignored directory; only manifests and reports are
  committed.

---

## 2. Target tree

```
neuroRoute-X/
├── AGENTS.md                          ✅ exists (Phase 0)
├── README.md                          ✅ exists (Phase 0)
├── LICENSE                            — TBD
├── .gitignore                         — Phase 1
├── .env.example                       — Phase 1
├── pyproject.toml                     — Phase 1
├── uv.lock                            — Phase 1 (generated)
├── Makefile                           — Phase 1
├── Dockerfile                         — Phase 1
├── docker-compose.yml                 — Phase 1
├── docs/
│   ├── RESEARCH_PROBLEM.md            ✅ exists
│   ├── TECHNICAL_ARCHITECTURE.md      ✅ exists
│   ├── EXPERIMENT_PLAN.md             ✅ exists
│   ├── PROJECT_STRUCTURE.md           ✅ exists (this file)
│   ├── OPEN_DECISIONS.md              ✅ exists
│   └── adr/
│       ├── 0001-controller-is-framework-agnostic.md
│       ├── 0002-log-propensities-from-day-one.md
│       └── 0003-postgres-over-sqlite.md
├── configs/
│   ├── models.yaml
│   ├── pricing.yaml
│   ├── challengers.yaml
│   ├── budgets.yaml
│   └── experiments/
│       ├── e1_signal_diagnostics.yaml
│       ├── e2_baselines.yaml
│       ├── e3_gating.yaml
│       └── e4_policy.yaml
├── src/neuroroute/
│   ├── __init__.py
│   ├── settings.py
│   ├── logging_setup.py
│   ├── errors.py                      — ✅ Phase 1/2.1
│   ├── domain/
│   │   ├── __init__.py                — ✅ Phase 1
│   │   ├── enums.py                   — ✅ Phase 1/2.1
│   │   ├── models.py                  — ✅ Phase 1
│   │   └── scoring.py                 — ✅ Phase 1
│   ├── providers/
│   │   ├── __init__.py                — ✅ Phase 2.1
│   │   ├── base.py                    — ✅ Phase 2.1
│   │   ├── registry.py
│   │   ├── openai_compatible.py
│   │   ├── ollama.py
│   │   └── fake.py                    — ✅ Phase 2.1
│   ├── challengers/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── registry.py
│   │   ├── math_checker.py
│   │   ├── code_executor.py
│   │   ├── retrieval_evidence.py
│   │   └── consistency.py
│   ├── controller/
│   │   ├── __init__.py                — ✅ Phase 1
│   │   ├── features.py
│   │   ├── cost_model.py
│   │   ├── budget.py                  — ✅ Phase 1
│   │   ├── success_model.py
│   │   ├── calibration.py
│   │   ├── policy.py
│   │   └── decision.py                — ✅ Phase 1
│   ├── execution/                     — ✅ Phase 2.1 (MVP subset)
│   │   ├── __init__.py                — ✅ Phase 2.1
│   │   ├── results.py                 — ✅ Phase 2.1
│   │   └── orchestrator.py            — ✅ Phase 2.1
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── state.py
│   │   ├── nodes.py
│   │   └── graph.py
│   ├── validation/
│   │   ├── __init__.py
│   │   ├── outcomes.py
│   │   ├── graders.py
│   │   └── judge.py
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── db.py
│   │   ├── schema.py
│   │   ├── repositories.py
│   │   └── migrations/
│   │       └── versions/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py
│   │   ├── deps.py
│   │   ├── schemas.py
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── infer.py
│   │       ├── episodes.py
│   │       ├── feedback.py
│   │       └── admin.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── datasets.py
│   │   ├── train_success_model.py
│   │   ├── fit_calibrator.py
│   │   ├── train_policy.py
│   │   └── ope.py
│   └── evaluation/
│       ├── __init__.py
│       ├── datasets.py
│       ├── baselines.py
│       ├── metrics.py
│       ├── runner.py
│       └── report.py
├── scripts/
│   ├── seed_db.py
│   ├── collect_exploration_data.py
│   ├── run_experiment.py
│   └── export_run_report.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   │   ├── episodes.json
│   │   ├── provider_scripts.yaml
│   │   └── calibration_cases.json
│   ├── unit/
│   │   ├── test_decision.py
│   │   ├── test_cost_model.py
│   │   ├── test_budget.py
│   │   ├── test_features.py
│   │   ├── test_calibration.py
│   │   ├── test_policy.py
│   │   ├── test_math_checker.py
│   │   └── test_code_executor.py
│   └── integration/
│       ├── test_api_infer.py
│       ├── test_graph_episode.py
│       └── test_storage_roundtrip.py
├── data/                              (gitignored contents)
│   ├── raw/.gitkeep
│   ├── processed/.gitkeep
│   └── artifacts/
│       ├── models/
│       ├── calibrators/
│       └── policies/
└── artifacts/
    └── runs/.gitkeep                  (run manifests, metrics, plots, reports)
```

---

## 3. Purpose of every proposed file

### 3.1 Root

| File | Purpose |
| --- | --- |
| `AGENTS.md` | Persistent rules: research integrity, security, testing, architecture invariants. Read first. |
| `README.md` | Project overview, scope, honest status, roadmap. |
| `LICENSE` | Open-source license decision (D17). Not chosen yet. |
| `.gitignore` | Excludes `.env`, data, model artifacts, run outputs, caches. |
| `.env.example` | **Names only** of environment variables (`NEUROROUTE_DB_URL`, `OLLAMA_BASE_URL`, optional provider keys). No values. |
| `pyproject.toml` | Package metadata, dependencies (core vs `dev` extra), ruff/mypy/pytest config, entry points. |
| `uv.lock` | Reproducible dependency resolution. Generated, committed. |
| `Makefile` | Short aliases: `make test`, `make lint`, `make dev`, `make up`. Reduces onboarding friction. |
| `Dockerfile` | API image. Non-root user, no secrets baked in. |
| `docker-compose.yml` | API + Postgres (+ optional model server, sandbox) for local dev and demo. |

### 3.2 `docs/`

| File | Purpose |
| --- | --- |
| `RESEARCH_PROBLEM.md` | RQs, hypotheses with falsification criteria, formal decision problem, related work, threats. |
| `TECHNICAL_ARCHITECTURE.md` | Components, LangGraph states, domain schemas, decision math, storage, API, security. |
| `EXPERIMENT_PLAN.md` | Datasets, splits, baselines, metrics, E0–E8, statistics, pre-registration, reporting rules. |
| `PROJECT_STRUCTURE.md` | This file: tree + per-file purpose + build order. |
| `OPEN_DECISIONS.md` | Decision register with options, recommendations, and blocking status. |
| `adr/0001-controller-is-framework-agnostic.md` | Why the decision core must not import LangGraph/FastAPI/DB. |
| `adr/0002-log-propensities-from-day-one.md` | Why propensities and policy versions are non-nullable from the first schema. |
| `adr/0003-postgres-over-sqlite.md` | Why Postgres even for a hackathon (JSONB, concurrent eval writes, migration realism). |

ADRs are short (half a page each): context, decision, consequences. Add one
whenever an architecture invariant in `AGENTS.md` §3 is bent.

### 3.3 `configs/`

| File | Purpose |
| --- | --- |
| `models.yaml` | Model registry: ID, provider, role (`base`/`strong`/`judge`/`embedder`), context limit, default temperature. No keys. |
| `pricing.yaml` | Per-model input/output token prices, tool costs, `as_of` date, source note. Loaded by `cost_model.py`. |
| `challengers.yaml` | Which challengers apply to which task type, timeouts, k for self-consistency, retrieval settings. |
| `budgets.yaml` | Default per-request USD/ms budgets, max interventions, `τ_gain`, utility weights (`V`, `W`, `λ`). |
| `experiments/*.yaml` | One file per experiment: dataset, split, variants, seeds, spend cap, primary metric. Hashed before running. |

### 3.4 `src/neuroroute/` — top level

| File | Purpose |
| --- | --- |
| `__init__.py` | Package version only. No side effects. |
| `settings.py` | Pydantic-settings: env vars, secrets, paths, feature flags. Single source of configuration truth. Fails fast on missing required values. |
| `logging_setup.py` | JSON structured logging, correlation IDs, redaction filter for keys. |
| `errors.py` | Exception hierarchy (`ProviderError`, `BudgetExceeded`, `ChallengerError`, `PolicyLoadError`, `ValidationError`) and reason codes. |

### 3.5 `domain/`

| File | Purpose |
| --- | --- |
| `enums.py` | `TaskType`, `Action`, `EpisodeStatus`, `EvidenceStatus`, `LabelStrength`, `LabelSource`, `ScoreType`, `CalibrationStatus`. Enums prevent string drift across modules and DB. |
| `models.py` | Frozen dataclasses/Pydantic models: `Episode`, `Answer`, `EvidenceItem`, `Decision`, `CandidateEvaluation`, `Outcome`, `CostRecord`, `Budget`, `ModelRef`, `FeatureVector`. |
| `scoring.py` | Utility function, cost/latency normalization, and score-type guards. Pure math, heavily unit-tested. |

### 3.6 `providers/`

| File | Purpose |
| --- | --- |
| `base.py` | `LLMProvider` protocol: async `generate(prompt, params) -> Completion`, token usage, finish reason; optional `embed`. Defines the contract every adapter must satisfy. |
| `registry.py` | Name → provider factory; validates config at startup. No silent fallback. |
| `openai_compatible.py` | One adapter for any OpenAI-compatible endpoint (vLLM, LM Studio, hosted). Handles retries, timeouts, usage parsing. |
| `ollama.py` | Local Ollama adapter (native API differences isolated here). |
| `fake.py` | Deterministic scripted provider for tests and E0 replay. No network. |

### 3.7 `challengers/`

| File | Purpose |
| --- | --- |
| `base.py` | `Challenger` protocol + `ChallengeResult` (status, verifier score, detail, cost). Documents that status `UNAVAILABLE ≠ PASS`. |
| `registry.py` | Registration and task-type applicability lookup; used by the graph to select probes. |
| `math_checker.py` | Extract final expression, compare numerically/symbolically (sympy), optionally solve-check. Never returns PASS on parse failure. |
| `code_executor.py` | Extract code, run tests in the sandbox, return failing test/output. Delegates execution to `sandbox` client; never `exec`s in-process. |
| `retrieval_evidence.py` | Retrieve passages, check claim support/attribution, return support ratio + spans. Treats retrieved text as untrusted data. |
| `consistency.py` | k-sample self-consistency; returns agreement rate and the modal answer. Unavailable when k < 2. |

### 3.8 `controller/` (the core)

| File | Purpose |
| --- | --- |
| `features.py` | Build the versioned, fixed-order feature vector from episode + evidence. Explicit availability masks. No model calls. |
| `cost_model.py` | Estimate USD and latency for an action from the price table + token estimates + historical latency (EWMA). Fails loudly on unknown model. |
| `budget.py` | Budget ledger: reserve, reconcile, remaining; hard-feasibility checks. |
| `success_model.py` | Load/infer the raw `P(correct | features, action)` model; schema-version compatibility check. |
| `calibration.py` | Platt/isotonic mapping, ECE/Brier computation, calibrator artifact loading. Distinguishes calibrated output from `None`. |
| `policy.py` | Action selection: greedy utility, epsilon-uniform, LinUCB. Returns action **and propensity**. |
| `decision.py` | Orchestrates features → candidates → EU → selection with hysteresis and budget filter; produces an auditable `Decision`. |

### 3.9 `orchestration/`

| File | Purpose |
| --- | --- |
| `state.py` | Typed `EpisodeState` (TypedDict/Pydantic) shared by graph nodes: request, answers, evidence, decision, costs, deadline. |
| `nodes.py` | Thin node functions: `generate`, `challenge`, `decide`, `intervene`, `validate`, `persist`. Each calls a service; no business math. |
| `graph.py` | Builds and compiles the LangGraph state machine, conditional edges, caps, and deadline handling. |

### 3.10 `validation/`

| File | Purpose |
| --- | --- |
| `outcomes.py` | Convert grader results into `Outcome` with source, strength, grader version; conflict handling. |
| `graders.py` | Objective graders: numeric match, symbolic equivalence, unit-test execution. `GOLD` labels. |
| `judge.py` | Independent LLM judge with rubric for open-ended items; `SILVER` labels only. Records judge model/version. |

### 3.11 `storage/`

| File | Purpose |
| --- | --- |
| `db.py` | Async engine/session factory, connection pooling, health check. |
| `schema.py` | SQLAlchemy models mirroring the architecture doc tables. |
| `repositories.py` | Narrow repository functions (`insert_episode`, `record_decision`, `attach_outcome`, `export_for_training`). |
| `migrations/` | Alembic environment and versioned migrations. Propensity column from migration 1. |

### 3.12 `api/`

| File | Purpose |
| --- | --- |
| `app.py` | App factory, lifespan (load config/models/policy), middleware (request ID, timing, error mapping), router mounting. |
| `deps.py` | Dependency injection: episode service, repositories, settings; overridable in tests. |
| `schemas.py` | Request/response models. Explicit `action`, `calibration_status`, `cost`, `degraded`; no `confidence` field. |
| `routes/infer.py` | `POST /v1/infer`: validate budget, run graph, return answer + decision summary. |
| `routes/episodes.py` | `GET /v1/episodes/{id}`: full audit trace. |
| `routes/feedback.py` | `POST /v1/episodes/{id}/feedback`: attach human/external label with provenance. |
| `routes/admin.py` | Health/stats/policy reload; local-only guard. |

### 3.13 `training/` (offline only)

| File | Purpose |
| --- | --- |
| `datasets.py` | Load episodes from Postgres into feature matrices; enforce label-strength filters and weights; group by item for CV. |
| `train_success_model.py` | Fit logistic regression (default) or XGBoost; grouped CV; save artifact + metrics JSON. |
| `fit_calibrator.py` | Cross-fitted Platt/isotonic calibration; save calibrator + reliability data. |
| `train_policy.py` | Fit LinUCB matrices / Thompson-sampling model from logged propensities; save policy artifact. |
| `ope.py` | IPS, DR, DM estimators; propensity validation; ESS and weight diagnostics. |

### 3.14 `evaluation/` (offline only)

| File | Purpose |
| --- | --- |
| `datasets.py` | Download/cache datasets, build/hash splits, deduplicate; no network in tests. |
| `baselines.py` | Implementations of B0–B7 and the ORACLE gate, matching the experiment plan. |
| `metrics.py` | One function per metric, each with a docstring definition, CI helper, and test. |
| `runner.py` | Executes an experiment config end-to-end; writes run manifest, metrics, plots; enforces spend cap. |
| `report.py` | Renders `REPORT.md` from the run artifacts using the template in `EXPERIMENT_PLAN.md` §10. |

### 3.15 `scripts/`

| File | Purpose |
| --- | --- |
| `seed_db.py` | Create schema and load synthetic/fixture episodes for local UI development. Clearly marked synthetic. |
| `collect_exploration_data.py` | Runs the randomized logging policy over the `exploration` split; the only source of unbiased counterfactual data. |
| `run_experiment.py` | Thin CLI wrapper around `evaluation.runner` with config path + `--dry-run`. |
| `export_run_report.py` | Packages manifest + metrics + plots into a shareable report directory. |

### 3.16 `tests/`

| File | Purpose |
| --- | --- |
| `conftest.py` | Fixtures: fake provider, in-memory/temp Postgres, sample episodes, fixed clock, seeded RNG. |
| `fixtures/*.json|yaml` | Golden data: provider response scripts, calibration cases, episode snapshots. |
| `unit/test_decision.py` | Utility ordering, hysteresis, abstain, budget filter, tie-break, degenerate budgets. |
| `unit/test_cost_model.py` | Token→USD, unknown model error, estimate vs actual separation. |
| `unit/test_budget.py` | Reservation/reconciliation invariants, mid-episode exhaustion. |
| `unit/test_features.py` | Feature order/hash stability, availability masks. |
| `unit/test_calibration.py` | Monotonicity, ECE on known fixture, insufficient-data behavior. |
| `unit/test_policy.py` | Propensities sum to 1, exploration bounds, determinism under seed. |
| `unit/test_math_checker.py` | Correct/incorrect/unparseable/ambiguous expressions. |
| `unit/test_code_executor.py` | Timeout, non-zero exit, output truncation (fake sandbox). |
| `integration/test_api_infer.py` | Happy path, degraded path, 4xx/5xx, budget rejection. |
| `integration/test_graph_episode.py` | Full episode against fake provider, cap enforcement, no infinite loops. |
| `integration/test_storage_roundtrip.py` | Migrations, insert/read, JSONB features, propensity non-null. |

### 3.17 `data/` and `artifacts/`

| Path | Purpose |
| --- | --- |
| `data/raw/` | Downloaded datasets (gitignored). |
| `data/processed/` | Split manifests, dedup map, cached features (gitignored except manifests if small). |
| `data/artifacts/{models,calibrators,policies}/` | Trained artifacts with versioned filenames (gitignored). |
| `artifacts/runs/` | One directory per run: resolved config, git SHA, metrics JSON, plots, `REPORT.md`. |

### 3.18 Implemented Phase 2.1 subset

The approved Phase 2.1 modules are intentionally narrower than the future
`orchestration/` package. They execute one already-chosen provider action and
do not implement the decision loop or LangGraph.

| File | Purpose |
| --- | --- |
| `providers/base.py` | `Completion`, three request DTOs, and the async `InitialAnswerProvider` / `RepairProvider` / `EscalationProvider` protocols. |
| `providers/fake.py` | `MockBehavior` plus deterministic initial, repair and escalation mocks. Names are forced to start with `mock-`; there is no network, clock or RNG. |
| `execution/results.py` | `ExecutionStatus`, stable failure codes, `ExecutionFailure`, and `ExecutionResult` with cross-field invariants. |
| `execution/orchestrator.py` | `ExecutionOrchestrator`: budget check, reservation, awaited provider call with wall-clock timeout, measured settlement, typed failure mapping. |

Real adapters (`openai_compatible.py`, `ollama.py`), `registry.py`,
configuration, pricing, retries, challengers and persistence remain future
work. See `docs/PHASE2_REPORT.md`.

---

## 4. Build order (phased, matching README roadmap)

| Phase | Create | Why now |
| --- | --- | --- |
| 1 | `pyproject.toml`, `.gitignore`, `errors.py`, `domain/`, `controller/`, unit tests | Vertical slice without any model spend; proves decision math |
| 2 | Phase 2.1: `providers/base.py` + `fake.py`, `execution/`, unit tests. Later: `providers/openai_compatible.py` or `ollama.py`, `challengers/math_checker.py` + `code_executor.py`, `orchestration/`, `storage/` | Mocked execution first; then real episodes, evidence and records |
| 3 | `evaluation/`, `scripts/run_experiment.py`, first configs, `validation/graders.py` | Baselines and E1/E2 |
| 4 | `training/`, `challengers/retrieval_evidence.py` + `consistency.py`, `scripts/collect_exploration_data.py` | E3/E4 |
| 5 | `api/routes/admin.py` stats, React demo | Presentation |

Nothing in Phase 1 or Phase 2.1 requires a network call, an API key, or a GPU.

---

## 5. Deliberately absent from the tree

- **No `utils/` grab bag.** Helpers live next to their domain or don't exist.
- **No `services/` layer.** Repositories + graph nodes + controller cover it;
  an extra layer would add indirection without tests.
- **No `models/` at package root.** Model *artifacts* live in `data/artifacts`;
  model *access* lives in `providers`.
- **No notebooks in `src/`.** Analysis notebooks, if any, go in `notebooks/`
  and must not be the source of any reported number.
- **No `migrations/` at repo root.** They belong to the storage package.
- **No React app yet.** A frontend directory before the controller is measured
  would be premature.

---

## 6. What the structure optimizes for

1. **Auditability** — a decision can be replayed from persisted features.
2. **Isolation** — the decision core cannot accidentally depend on infra.
3. **Replaceability** — providers, challengers, policies, and orchestrators are
   all behind protocols.
4. **Honest measurement** — offline training/eval code is physically separate
   from serving code.
5. **Small surface area** — each file has one job, stated in the table above.
