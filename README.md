# NeuroRoute-X

**Challenge-first, budget-constrained inference control for language models.**

NeuroRoute-X is a research prototype that sits in front of one or more language
models and decides, per request, whether an answer should be **accepted**,
**challenged**, **repaired**, **escalated**, or **abstained from** — under an
explicit cost and latency budget.

> **Status: Phase 2.1 — execution layer skeleton (approved scope).**
> The repository contains a stdlib-only domain model, budget ledger, pure
> intervention controller, provider protocols, deterministic mocks, typed
> execution results and a minimal orchestrator with unit tests. There is **no
> real model integration, no UI, and no experimental result** yet. Nothing here
> is a performance claim.

---

## 1. The problem

A single model call is cheap but unreliable. The usual fixes are blunt:

- **Always escalate** to the strongest model → reliable-ish, expensive, slow.
- **Always self-check** (sample multiple times, ask the model to critique
  itself) → moderate cost, and self-critique is itself unreliable.
- **Threshold on model confidence** → the confidence signal is usually
  uncalibrated, and the threshold is tuned on the wrong objective.

What is missing is a controller that asks: *given what we already know about
this answer, is spending more compute actually likely to change the answer from
wrong to right — and is that improvement worth its cost and latency?*

NeuroRoute-X treats inference as a **sequential decision problem under a
budget**, not as a fixed pipeline.

---

## 2. What the system does

For each request the controller runs an episode:

```
request + budget
      │
      ▼
 generate initial answer (cheap/base model)
      │
      ▼
 run task-specific challenges        ← maths check, code execution,
 (only when worth their cost)           retrieval evidence, consistency
      │
      ▼
 estimate outcome of each available action
 (accept / repair / escalate / abstain)
      │
      ▼
 choose the action with the best expected utility
 subject to the remaining budget
      │
      ▼
 independently validate the final answer  →  store episode + outcome
      │
      ▼
 learn: update success model, calibration, routing policy
```

Three ideas carry the project:

1. **Adversarial challenge intelligence** — verification is chosen per task
   type, because a maths answer, a code answer, and a factual claim fail in
   different ways and are checkable by different mechanisms.
2. **Predictive intervention control** — before spending, estimate whether an
   intervention will help, using evidence from the challenges plus historical
   outcomes. Only intervene when expected gain exceeds cost and latency.
3. **Self-learning routing policy** — a contextual bandit learns which action
   works for which kind of request, from outcomes that were validated
   independently of the generator.

The system is explicitly allowed to say **"I don't know"**. Abstention is a
first-class action, not a failure. Unsafe or malformed requests are rejected by
a separate deterministic safety gate before any utility comparison — safety is
never traded against cost.

---

## 3. Why this is a research problem, not just plumbing

Three things make it hard, and they define the research contribution:

- **Counterfactuals.** We only observe the outcome of the action we took. To
  claim "escalation would have helped here", we need either randomized
  exploration data or a defensible off-policy estimator. Most "LLM router"
  demos skip this; we will not.
- **Calibration.** A verifier score and a probability are different objects.
  Gating decisions on uncalibrated scores produces confident nonsense.
- **Harmful intervention.** Escalation can make a correct answer wrong. A
  controller that only maximizes accuracy ignores this; we measure it
  explicitly as *harmful escalation rate*.

See [`docs/RESEARCH_PROBLEM.md`](docs/RESEARCH_PROBLEM.md) for the formal
problem, hypotheses, and falsification criteria.

---

## 4. Proposed architecture at a glance

```
                 ┌──────────────────────────────────────────────┐
   HTTP request  │  FastAPI  /v1/infer                          │
                 └───────────────┬──────────────────────────────┘
                                 ▼
                 ┌──────────────────────────────────────────────┐
                 │  Orchestration (LangGraph state machine)     │
                 │  generate → challenge → decide → intervene   │
                 │           → validate → persist               │
                 └───────┬───────────────────┬──────────────────┘
                         ▼                   ▼
        ┌────────────────────────┐   ┌──────────────────────────┐
        │ Controller (pure Python)│   │ Challengers              │
        │ features, cost model,   │   │ symbolic math, code exec,│
        │ success model, calibr., │   │ retrieval evidence,      │
        │ budget, utility, policy │   │ self-consistency         │
        └───────────┬────────────┘   └────────────┬─────────────┘
                    ▼                             ▼
        ┌────────────────────────┐   ┌──────────────────────────┐
        │ Provider adapters      │   │ Sandbox + retrieval      │
        │ local vLLM/Ollama,     │   │ (isolated, no network)   │
        │ hosted APIs (optional) │   └──────────────────────────┘
        └───────────┬────────────┘
                    ▼
        ┌──────────────────────────────────────────────────────┐
        │ PostgreSQL: episodes, decisions, outcomes, costs,    │
        │ policy versions, experiment runs                     │
        └──────────────────────────────────────────────────────┘
```

The controller core has **no dependency** on FastAPI, LangGraph, or any
provider SDK. That is deliberate: the decision logic must be unit-testable and
swappable. Details in
[`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md).

---

## 5. Repository map

| Path | Purpose |
| --- | --- |
| `AGENTS.md` | Persistent development rules for humans and AI agents |
| `README.md` | This overview |
| `docs/RESEARCH_PROBLEM.md` | Research question, hypotheses, contribution, threats |
| `docs/TECHNICAL_ARCHITECTURE.md` | Components, data flow, decision math, storage, API |
| `docs/EXPERIMENT_PLAN.md` | Baselines, metrics, experiments, statistics |
| `docs/PROJECT_STRUCTURE.md` | Proposed directory tree with per-file purpose |
| `docs/OPEN_DECISIONS.md` | Unresolved research/engineering decisions |
| `docs/HACKATHON_IMPLEMENTATION_BLUEPRINT.md` | Approved MVP plan for SNH-AI-02 |
| `docs/PHASE1_REPORT.md` | Phase 1 scope, decisions, test results, deviations |
| `docs/PHASE2_REPORT.md` | Phase 2.1 execution-layer scope, tests, limitations |

Phase 1 and 2.1 source lives in `src/neuroroute/` (`domain/`, `controller/`,
`providers/`, `execution/`). The larger tree in `docs/PROJECT_STRUCTURE.md`
remains a proposal; only the approved subset exists. Providers are mocks only:
no real model is configured or called.

---

## 6. Technology choices (and why)

| Choice | Role | Rationale |
| --- | --- | --- |
| Python 3.11+ | Everything | Ecosystem fit; team familiarity |
| FastAPI | Inference API | Typed schemas, async, minimal ceremony |
| LangGraph | Episode orchestration | Explicit state machine, checkpoints, conditional edges |
| scikit-learn | Success model, calibration | Reliable, fast, small-data friendly |
| XGBoost | Optional tabular model | Only if data volume justifies it |
| LinUCB (NumPy) | Contextual bandit policy | Small, inspectable, testable; no heavy bandit framework |
| PostgreSQL | Episode/outcome store | Relational integrity for decisions and counterfactuals |
| React | Demo UI (later) | After the controller is measured |

The bar for adding a dependency is that it removes more complexity than it
adds. LangGraph is used only where a state machine genuinely helps; the
decision math is plain Python.

---

## 7. What we will measure

Only after implementation, on held-out data, with confidence intervals:

- **Reliability** — correctness rate of returned answers (per task).
- **Cost per correct answer** — total spend ÷ correct answers, not just
  average spend.
- **Reliability at fixed budget** — accuracy at matched total cost across
  systems.
- **Harmful escalation rate** — interventions that turn a correct answer wrong.
- **Abstention behaviour** — risk/coverage curve.
- **Calibration** — Brier score and ECE of predicted success probabilities.
- **Latency** — p50/p95 end-to-end, including verification.
- **Policy value** — mean utility versus baselines, with off-policy estimates
  and their uncertainty.

Definitions and the full protocol are in
[`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md).

---

## 8. Honest scope statement

NeuroRoute-X does **not** claim to invent LLM cascades, verifier-guided
decoding, self-consistency, contextual bandits, or value-of-information
gating. Those are established ideas. The intended contribution is an
*integration* that (a) makes verification task-adaptive, (b) gates
interventions on predicted benefit versus cost, and (c) learns from outcomes
with explicit accounting for harmful interventions — evaluated on a
cost–reliability frontier rather than a single accuracy number.

Whether that integration actually beats simpler baselines is an open empirical
question. The experiment plan is designed so that a negative answer is still a
useful result.

---

## 9. Roadmap

| Phase | Scope | Gate |
| --- | --- | --- |
| **0. Documentation** (done) | This document set; no code | Maintainer approval |
| **1. Core engine** (done) | Domain models, budget ledger, pure controller, unit tests | Phase 1 tests green (see `docs/PHASE1_REPORT.md`) |
| **2. Execution + challenges** (current) | Provider protocols, deterministic mocks, typed results, minimal orchestrator (2.1 done); real adapter, math/code challengers and logging next | Real-model episodes reproducible; Phase 2.1 tests green (see `docs/PHASE2_REPORT.md`) |
| **3. Measurement** | Baselines, exploration data, success model, calibration | First cost–reliability curves, with CIs |
| **4. Policy learning** | LinUCB router, off-policy evaluation | Policy value vs best fixed baseline |
| **5. Demo** | Minimal UI, report | Claims traceable to artifacts |

---

## 10. Development

Phase 1 and 2.1 require Python 3.11+ and `pytest`; no model, network call, API
key or package installation.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -p no:cacheprovider
```

Only deterministic mocks are configured, so there is nothing to run beyond the
tests and no provider spend is possible.

Local-first by default: the development provider is a local open-source model
served over an OpenAI-compatible endpoint. Hosted providers are optional
adapters. No API keys are required to run the test suite.

---

## 11. License

To be decided before any public release (see `docs/OPEN_DECISIONS.md`, D17).
Third-party datasets and model weights keep their own licenses.
