# Technical Architecture

**Status:** Proposed target architecture. Phase 1 (domain, budget, pure
controller) and Phase 2.1 (provider protocols, deterministic mocks, typed
execution results, minimal orchestrator) are implemented. The rest of this
document describes intended components that do not exist yet.

---

## 1. Design principles

1. **The decision core is pure.** `domain/` and `controller/` are plain Python
   over typed value objects. No FastAPI, LangGraph, SQL, or provider SDK
   imports. This makes the math testable in milliseconds and portable.
2. **Orchestration is replaceable.** LangGraph drives the episode state
   machine, but every node is a thin adapter over a pure function or a
   service interface. If LangGraph is removed, the controller still works.
3. **Providers are adapters.** Every model call goes through one interface, so
   local and hosted models are interchangeable and tests use a fake.
4. **Evidence is typed.** A verifier score, a calibrated probability, a bandit
   statistic, and a verbalized confidence are different types and never
   silently mixed.
5. **Every decision is reconstructible.** Given the persisted episode, one can
   replay the decision, recompute the utility, and see the propensity.
6. **Fail open to the initial answer, fail closed on safety.** Controller
   failure returns `y₀` with `degraded=true`; a safety rejection is never
   downgraded to an answer.
7. **Cost is a first-class input.** Every action carries an estimated cost and
   latency before it is taken, and an actual cost after.

---

## 2. System context

```
 Client / eval harness
        │  POST /v1/infer {query, task_type, budget}
        ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ FastAPI (api/)                                              │
 │  auth-less local dev · request validation · rate limit      │
 └───────────────┬─────────────────────────────────────────────┘
                 ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ Episode service (orchestration/)                            │
 │  LangGraph: ingest → generate → challenge → decide →        │
 │             intervene → validate → persist                  │
 └───┬───────────────┬──────────────────────┬──────────────────┘
     ▼               ▼                      ▼
 ┌─────────┐  ┌──────────────┐      ┌──────────────────┐
 │Controller│  │ Challengers  │      │ Validation       │
 │ (pure)  │  │ (registry)   │      │ (graders/judge)  │
 └────┬────┘  └──────┬───────┘      └────────┬─────────┘
      │              │                       │
      ▼              ▼                       ▼
 ┌─────────┐  ┌──────────────┐      ┌──────────────────┐
 │ Models  │  │ Sandbox /    │      │ PostgreSQL       │
 │(provider│  │ retrieval    │      │ episodes, costs, │
 │ adapter)│  │ (isolated)   │      │ outcomes, policy │
 └─────────┘  └──────────────┘      └──────────────────┘
```

---

## 3. Components and responsibilities

| Component | Responsibility | Inputs → Outputs | Must not |
| --- | --- | --- | --- |
| `api/` | HTTP boundary, validation, auth-less local dev, error mapping | JSON request → JSON response | Contain decision logic |
| `orchestration/` | Episode lifecycle, LangGraph wiring, timeouts, caps, persistence calls | Episode state → final answer + trace | Compute utilities itself |
| `domain/` | Typed entities, enums, invariants | — | Import infra |
| `providers/` | LLM/embedding access, token accounting, retries, timeouts | Prompt + params → text + usage | Decide anything |
| `challengers/` | Produce evidence for one verification method | Answer + context → `ChallengeResult` | Mutate the answer |
| `controller/features.py` | Build the fixed-order feature vector from evidence | Episode + evidence → `FeatureVector` | Call models |
| `controller/cost_model.py` | Estimate USD and latency for an action | Action + model + token estimate → `CostEstimate` | Use hardcoded prices |
| `controller/budget.py` | Track and enforce budgets | Budget + spend → allow/deny | Be bypassed by nodes |
| `controller/success_model.py` | Predict `P(correct \| context, action)` | Features → raw score | Be treated as calibrated |
| `controller/calibration.py` | Map raw score → calibrated probability | Raw score + calibrator → `p̂` | Fit on eval data |
| `controller/policy.py` | Choose action (greedy utility or bandit exploration) | Candidate utilities + context → action + propensity | Hide exploration |
| `controller/decision.py` | Compose the above into a `Decision` | Episode + evidence + budget → decision + candidates | Perform I/O |
| `validation/` | Independent outcome grading with provenance | Episode + final answer → `Outcome` | Use the generator as sole judge |
| `storage/` | Persistence, migrations, repositories | Domain objects → rows | Contain business rules |
| `training/` | Offline fitting of success model, calibrator, policy; OPE | Logged episodes → artifacts | Touch the serving path |
| `evaluation/` | Dataset loading, baselines, metrics, run manifests | Config → metrics + report | Be used by the API |

**Phase 2.1 implementation note.** The MVP currently splits the provider
contract by action (`InitialAnswerProvider`, `RepairProvider`,
`EscalationProvider`) and adds `execution/` as a thin per-action executor.
This is narrower than the generic `LLMProvider` described above and does not
use LangGraph. The broader interfaces and `orchestration/` remain post-MVP
targets; see `docs/PHASE2_REPORT.md`.

---

## 4. Episode state machine (LangGraph)

### 4.1 States

```
INGESTED
  → GENERATED            (y₀ produced, cost recorded)
  → CHALLENGED           (evidence z collected or skipped)
  → DECIDED              (action a and propensity chosen)
     ├─ accept   → VALIDATED
     ├─ repair   → REPAIRED → CHALLENGED (bounded re-entry)
     ├─ escalate → ESCALATED → CHALLENGED (bounded re-entry)
     └─ abstain  → VALIDATED
  → VALIDATED            (outcome label + strength)
  → PERSISTED
  → RESPONDED
```

### 4.2 Nodes

| Node | Behavior | Failure behavior |
| --- | --- | --- |
| `ingest` | Normalize request, resolve task type, load budget, start timer | 422 on invalid request |
| `generate` | Call base model, record usage | Provider error → 502 with reason, no silent fallback |
| `challenge` | Select and run challengers (parallel, per-challenger timeout) | Failed challenger → `UNAVAILABLE` signal; episode continues |
| `decide` | Build features, price candidates, choose action | Any error → accept `y₀`, `degraded=true` |
| `intervene` | Execute repair or escalation with a strict new budget check | Budget exceeded → fall back to prior answer, log violation |
| `validate` | Grade outcome independently; attach strength | Grader failure → outcome `UNVERIFIED`; episode still persisted |
| `persist` | Write episode, costs, decision, outcome | DB failure → log to fallback sink; response still returned |

### 4.3 Edges and termination

- **Conditional edge after `challenge`:** if `len(interventions) >= max_interventions`
  or remaining budget < cheapest useful action, go straight to `decide` with the
  action set filtered to `{accept, abstain}`.
- **Re-entry cap:** `max_interventions = 1` for the hackathon default, max 2 in
  config. Re-entry must produce new evidence; otherwise it is a loop and the
  graph aborts to `accept`.
- **Hysteresis:** an intervention is taken only if
  `EU(best intervention) − EU(accept) > τ_gain` (config, default to be
  calibrated, not guessed).
- **Deadline:** a global wall-clock deadline (per request) is enforced by the
  orchestrator, not by relying on individual timeouts.

### 4.4 Why LangGraph

Episodes are genuinely stateful, branch on runtime evidence, and benefit from
checkpointing for debugging and resumption. LangGraph gives explicit edges and
a visible trace. If during implementation it proves to add more ceremony than
value, the graph layer can be replaced by a small explicit state machine
without touching `controller/`. This is a reversible decision (D11).

---

## 5. Domain model

Typed entities (Pydantic v2 at boundaries, frozen dataclasses internally):

### 5.1 Episode

```
Episode
  id: UUID
  created_at: datetime
  request: RequestContext      # query hash, task_type, redacted text ref
  budget: Budget               # max_usd, max_ms
  generator_model: ModelRef
  prompt_template_id: str
  prompt_hash: str
  experiment_id: str | None    # ties episodes to a run
  status: EpisodeStatus
  degraded: bool
  degradation_reason: str | None
```

### 5.2 Answer

```
Answer
  id: UUID
  episode_id: UUID
  text: str
  model: ModelRef
  stage: INITIAL | REPAIR | ESCALATION
  tokens_in: int
  tokens_out: int
  latency_ms: int
  finish_reason: str
```

### 5.3 Evidence

```
EvidenceItem
  id: UUID
  episode_id: UUID
  challenger: str              # "math_symbolic_v1"
  challenger_version: str
  applies_to: UUID             # answer id
  status: PASS | FAIL | INCONCLUSIVE | UNAVAILABLE | ERROR
  score: float | None          # [0,1] verifier score, NOT a probability
  score_type: "verifier_score"
  detail: dict                 # counterexample, failing test, cited spans
  cost_usd: float
  latency_ms: int
```

### 5.4 Decision

```
Decision
  id: UUID
  episode_id: UUID
  features: FeatureVector      # fixed-order dict + schema version
  candidates: list[CandidateEvaluation]
  chosen_action: Action
  propensity: float            # P(action chosen) under logging policy
  policy_id: str               # "greedy_v1" | "linucb_v1"
  policy_version: str
  tau_gain: float
  budget_before: Budget
  created_at: datetime

CandidateEvaluation
  action: Action
  p_success_raw: float
  p_success_calibrated: float | None   # None if no calibrator
  estimated_cost_usd: float
  estimated_latency_ms: int
  expected_utility: float
  feasible: bool               # within budget
```

### 5.5 Outcome

```
Outcome
  id: UUID
  episode_id: UUID
  final_answer_id: UUID
  correct: bool | None         # None = unverified
  label_source: EXACT_MATCH | SYMBOLIC_CHECK | TEST_EXECUTION |
                HUMAN | RETRIEVAL_SUPPORT | MODEL_JUDGE | NONE
  label_strength: GOLD | SILVER | UNVERIFIED
  grader_id: str | None
  grader_version: str | None
  verified_at: datetime
  notes: str | None
```

### 5.6 Cost record

```
CostRecord
  episode_id, stage, provider, model,
  tokens_in, tokens_out, tool_seconds,
  api_cost_usd, gpu_seconds,
  estimated_usd_before, latency_ms, created_at
```

---

## 6. Decision engine

### 6.1 Candidate evaluation

For each feasible action `a`:

```
p̂(a)   = calibrator_raw(success_model(features, a))     # calibrated or None
EU(a)  = p̂(a)·V − (1 − p̂(a))·W − λ_usd·Ĉ(a) − λ_ms·L̂(a)
```

- `V`, `W`, `λ_usd`, `λ_ms` come from config and are logged with the decision.
- `W > V` encodes that a wrong returned answer is worse than an abstention.
- `abstain` has `EU = −A_penalty` (small, configurable) and zero marginal cost.
- If `p̂` is unavailable (no calibrator yet), the decision falls back to a
  **documented heuristic** and the decision record marks
  `calibration_status = NONE`. The heuristic is never relabeled as a
  probability.

**Safety rejection is not a candidate action.** Malformed, unsafe, or
disallowed requests are rejected by a deterministic pre-gate *before* the
utility ranking, with a reason code. It must never be traded off against
accuracy or cost, and it never appears in `CandidateEvaluation`. This keeps the
utility model free of hard constraints it could "optimize" away.

### 6.2 Selection

```
feasible = { a : Ĉ(a) + spent_usd ≤ B_usd AND L̂(a) + elapsed_ms ≤ B_ms }
best     = argmax_{a ∈ feasible} EU(a)
accept_eu = EU(accept)
if best is an intervention and (EU(best) − accept_eu) ≤ τ_gain:
    choose accept
choose best
```

Tie-breaking is deterministic (fixed action order) and seeded for any
randomized exploration.

### 6.3 Probe selection (value of information)

Before running challengers, estimate whether each is worth its cost:

```
run(c)  iff  max_a EU(a | z) − max_a EU(a | z ∪ c)  >  cost(c)
```

This is a **one-step lookahead heuristic**, not optimal experiment design. It
is acknowledged as approximate; the first implementation may use a fixed probe
set per task type and only later gate probes, and the difference is an
ablation (E6).

### 6.4 Budget semantics

- Budget is `(usd, ms)` per request, with an optional experiment-level cap.
- Reservation before a call (estimate), reconciliation after (actual).
- Hard filter at candidate level and a second check immediately before any
  provider call; a violation is a bug, logged as `BUDGET_VIOLATION`.
- When the budget cannot fund any informative action, the controller accepts
  `y₀` or abstains — never silently overspends.

### 6.5 Exploration

Serving policy must support stochastic action selection so that propensities
are non-degenerate:

- `greedy_v1` — argmax utility, propensity 1.0 (used for demo; not usable for
  off-policy learning).
- `epsilon_uniform` — with probability ε choose uniformly among feasible
  actions; propensity recorded in `Decision`.
- `linucb_v1` — UCB score per action; exploration is intrinsic but
  *deterministic given context*, so propensities must be computed from a
  smoothed/softmax policy or the policy must be evaluated with a different
  estimator. This distinction is an open decision (D6).

---

## 7. Models and calibration

| Model | Type | Purpose | Fallback |
| --- | --- | --- | --- |
| Success model | Logistic regression (default) | `P(correct \| features, action)` | Rule-based prior |
| Success model (alt) | XGBoost | Non-linear interactions, if N ≥ ~2k usable episodes | Logistic |
| Calibrator | Platt scaling (small N) / isotonic (large N) | Raw score → calibrated `p̂` | None; mark `NONE` |
| Policy | LinUCB per action, or logistic Thompson sampling | Action selection under uncertainty | Best fixed heuristic |
| Judge | Independent LLM + rubric | Outcome labels for open-ended items | `UNVERIFIED` |

### 7.1 Feature groups

1. **Request:** task type, input length, presence of numbers/code blocks,
   retrieval-required flag.
2. **Generation:** model tier, output length, finish reason, self-reported
   confidence (labeled `uncalibrated_heuristic`), token logprob summary if the
   provider exposes it.
3. **Evidence:** per-challenger status and score (with an explicit
   `is_available` mask — missing evidence is not zero evidence), agreement
   between independent samples, number of failing tests, retrieval support
   ratio.
4. **History:** per-task, per-model rolling accuracy and intervention success
   rate from validated outcomes (time-decayed), sample count.
5. **Budget context:** remaining budget fraction, deadline pressure.

Feature order is fixed and versioned. Any change to the feature set bumps
`feature_schema_version` and requires retraining.

### 7.2 Calibration rules

- Fit only on `dev`/`exploration` data, never on `eval`.
- Use cross-fitting (out-of-fold predictions) when fitting the calibrator to
  avoid optimistic calibration.
- Report Brier score, ECE, and a reliability diagram with CIs.
- If a calibrator is fit on fewer than a documented minimum number of episodes,
  do not ship it; report the heuristic prominently.

---

## 8. Validation and label strength

Validation is deliberately outside the generation path.

| Tier | Source | Examples | Use |
| --- | --- | --- | --- |
| `GOLD` | Objective check | numeric match, symbolic equivalence, unit tests pass | Training + primary metrics |
| `SILVER` | Strong heuristic | retrieval-supported answer, independent judge with rubric | Training with lower weight; secondary metrics |
| `UNVERIFIED` | No reliable check | open-ended generation | Not used for training or headline metrics |

- The model that generated the answer is never the only grader.
- Judge prompts and versions are recorded.
- A human spot-check of ~30–50 sampled `SILVER` labels is required before they
  are used in training; agreement rate is reported.
- Conflicting labels (gold vs judge) are retained, not overwritten.

---

## 9. Persistence

PostgreSQL 15+ in Docker for development and demo. Schema (migrations via
Alembic):

| Table | Key columns | Purpose |
| --- | --- | --- |
| `episodes` | id, created_at, task_type, budget, status, degraded, experiment_id | Episode root |
| `answers` | id, episode_id, stage, model, text_ref, tokens, latency | All candidate answers |
| `evidence` | id, episode_id, challenger, status, score, detail, cost | Challenge results |
| `decisions` | id, episode_id, features (JSONB), chosen_action, propensity, policy_id, policy_version | Audit + OPE |
| `candidate_evals` | decision_id, action, p̂, cost_est, latency_est, EU, feasible | Per-action estimates |
| `outcomes` | id, episode_id, correct, label_source, label_strength, grader | Validated labels |
| `costs` | id, episode_id, stage, tokens, usd, gpu_seconds, latency | Accounting |
| `policy_versions` | id, kind, artifact_path, trained_at, metrics (JSONB) | Reproducibility |
| `experiment_runs` | id, config_hash, git_sha, started_at, metrics | Run manifests |

Design notes:

- `features` and `candidate_evals` are stored so decisions can be audited
  offline without re-calling models.
- Prompt text is stored by reference (hash + optional redacted copy) to limit
  PII retention (D20).
- Indexes on `(experiment_id, task_type)`, `(created_at)`, and
  `(policy_version)`.
- No destructive migrations; append-only outcome corrections via new rows or
  an audit column.

---

## 10. API surface (proposed)

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/infer` | Run an episode and return answer + decision summary |
| `GET` | `/v1/episodes/{id}` | Full trace: evidence, candidates, costs, outcome |
| `POST` | `/v1/episodes/{id}/feedback` | Attach external/human label with provenance |
| `GET` | `/v1/health` | Liveness + dependency checks |
| `GET` | `/v1/admin/stats` | Rolling accuracy, spend, intervention rates |
| `POST` | `/v1/admin/policy/reload` | Load a new policy artifact (local admin only) |

`POST /v1/infer` response (shape, not final):

```json
{
  "episode_id": "...",
  "answer": "...",
  "action": "escalate",
  "degraded": false,
  "calibration_status": "CALIBRATED",
  "cost": {"estimated_usd": 0.0, "actual_usd": 0.0},
  "latency_ms": 0,
  "evidence": [{"challenger": "...", "status": "PASS", "score_type": "verifier_score"}]
}
```

No response field may be named `confidence` unless it is a calibrated
probability with an attached method; use `p_success` plus
`calibration_status`.

---

## 11. Challengers

| Challenger | Task | Mechanism | Failure mode |
| --- | --- | --- | --- |
| `math_symbolic` | math | Parse final expression; numeric/symbolic comparison; optional solve-check | Unparseable → `INCONCLUSIVE`, never `PASS` |
| `code_executor` | code | Run candidate + provided tests in sandbox | Timeout/OOM → `ERROR` with detail |
| `retrieval_evidence` | factual QA | Retrieve passages; check entailment/attribution of claims | No corpus / no passages → `UNAVAILABLE` |
| `self_consistency` | all | k samples at temperature > 0; agreement rate | k=1 → `UNAVAILABLE` |

Contract:

```
Challenger.applies_to(task_type) -> bool
Challenger.run(answer, context, budget_hint) -> ChallengeResult
ChallengeResult.status ∈ {PASS, FAIL, INCONCLUSIVE, UNAVAILABLE, ERROR}
ChallengeResult.score: float | None   # verifier score, not probability
ChallengeResult.detail: dict          # counterexample, failing test, spans
ChallengeResult.cost: CostEstimate
```

Challengers never modify the answer and never decide the action.

---

## 12. Sandbox for code execution

Non-negotiable security boundary:

- Container per execution (or a pre-warmed pool), **no network**,
  read-only root, tmpfs workdir, non-root user.
- Limits: 5 s CPU, 256 MB RAM, 64 KB output cap, process count cap.
- Untrusted code is passed via a file, not shell interpolation.
- The API process never imports or `exec`s generated code.
- Executor has a hard timeout enforced from outside the sandbox.
- Test harness runs first; candidate code cannot alter the test file.
- All executions are logged (hash of code, exit status, duration) without
  storing secrets.

For local development, a subprocess jail with `resource.setrlimit` is an
acceptable *fallback only* if Docker is unavailable, and must be documented as
weaker (D9).

---

## 13. Observability

- Structured JSON logs with `episode_id`, `stage`, `action`, `latency_ms`,
  `cost_usd`, `error_code`. Prompts are not logged verbatim by default.
- Per-stage timers; end-to-end p50/p95.
- Metrics suitable for a `/metrics` endpoint later: requests, actions by type,
  budget violations, degraded responses, challenger failure rate, provider
  error rate.
- Decision audit: any episode can be replayed from persisted features without
  calling a model.

---

## 14. Failure modes and degradation

| Failure | Response | User-visible |
| --- | --- | --- |
| Base model timeout | Retry bounded; then 504 | Error, not a fake answer |
| Challenger timeout | Mark `UNAVAILABLE`, continue | Answer with `degraded` evidence flag |
| Success model artifact missing | Heuristic gate, `calibration_status=NONE` | Answer, flagged internally |
| Budget exhausted mid-episode | Return best available answer, no further calls | Answer + `budget_exhausted=true` |
| DB write failure | Buffer to local fallback log, return answer | Answer; episode recovered later |
| Policy artifact incompatible with feature schema | Refuse to load, serve previous version | Startup/health error |
| Judge unavailable | `UNVERIFIED` outcome | Answer unaffected |

Rule: a failure in the *controller* must never turn into a confident wrong
answer. It degrades to the initial answer, explicitly labeled.

---

## 15. Deployment (hackathon)

`docker-compose.yml` services:

- `api` — FastAPI (uvicorn), depends on `db` and `ollama`/`vllm`
- `db` — PostgreSQL 15 with a named volume
- `model` — optional local model server (Ollama or vLLM), profile-gated
- `sandbox` — optional isolated executor service

Configuration via `.env` (gitignored) and `configs/*.yaml`. No secrets baked
into images. Health checks gate startup ordering.

---

## 16. Extensibility points

- New challenger: implement the protocol, register, add config entry. No graph
  changes.
- New provider: implement `LLMProvider`, register, add to `models.yaml`.
- New action (e.g. `re_retrieve`): add to the `Action` enum, price function,
  and success-model action feature; update tests. Actions are not free to add —
  the decision model must see them in training data.
- New task type: challenger applicability + grader + dataset adapter.

---

## 17. Deliberately deferred

- Cross-encoder rerankers and heavy retrieval infrastructure.
- Conformal prediction sets (interesting, but a second research project).
- Fine-tuned verifiers.
- Streaming responses (intervention decisions need the full answer).
- Multi-tenant auth and rate limiting beyond a simple in-process limiter.
- Frontend beyond a single-page trace viewer.

---

## 18. Architecture risks

1. **LangGraph lock-in creep.** Mitigation: controller pure; graph nodes thin;
   ADR required for any graph-level business logic.
2. **Feature/schema drift.** Mitigation: versioned feature schema, policy
   compatibility check at load, retraining required on change.
3. **Propensity logging omitted.** Mitigation: `propensity` is non-nullable in
   the decisions table; a migration cannot backfill it, so it must exist from
   the first write.
4. **Cost model optimism.** Mitigation: estimate vs actual comparison in every
   run report; alert if error exceeds a threshold.
5. **Sandbox escape.** Mitigation: container isolation, no network, limits;
   never run generated code in-process.
6. **Judge contamination.** Mitigation: separate judge model, rubric prompts,
   human spot-check, label tiers.
