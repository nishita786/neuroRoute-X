# NeuroRoute-X

**Challenge-First, Budget-Constrained AI Inference Controller**

NeuroRoute-X is a research prototype that decides, per request, whether to
**accept** an initial language-model answer, **challenge** it with an independent
checker, or **abstain** — while respecting an explicit cost and latency budget.

> **Status: hackathon research prototype (December 2026).** The implemented path
> is one initial answer, one adaptive decision, and at most one independent
> challenge. The demo defaults to deterministic scripted mock inference. Gemini
> is opt-in per run (Phase 9) and, when selected, makes at most one initial call
> to the pinned `gemini-3.1-flash-lite` BASE model under a zero-USD free-tier
> policy with billing disabled; there is no retry and no fallback to mock.
> Phase 10 adds an opt-in trusted-exact verification profile and a reproducible
> evaluation framework; Phase 10.1 wires that profile into the live demo path
> behind `--verification-profile` (default `untrusted`). Those paths are
> verified offline with fake clients in this change, and **no real Gemini
> benchmark results are claimed**. Nothing
> here is a production-deployment, real-model superiority, or statistically
> significant benchmark claim.

## Table of contents

- [Problem](#problem)
- [Solution](#solution)
- [Architecture](#architecture)
- [Control-room dashboard](#control-room-dashboard)
- [Technical implementation](#technical-implementation)
- [Demo: install and run](#demo-install-and-run)
- [Demo scenarios](#demo-scenarios)
- [Orchestration modes](#orchestration-modes)
- [Evaluation methodology](#evaluation-methodology)
- [Verification](#verification)
- [Screenshots](#screenshots)
- [Limitations and honest disclosures](#limitations-and-honest-disclosures)
- [Future work](#future-work)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Further reading](#further-reading)
- [License](#license)

## Problem

A fluent initial answer can still be wrong, and verbalized model confidence is
usually an uncalibrated heuristic rather than a probability. The common
alternatives are blunt:

- always trust the cheap model;
- always call the strongest model;
- always run the same verification pipeline.

Each ignores a basic question: **is the next unit of compute likely to change a
wrong answer into a correct one, and is that gain worth its cost and latency?**
Verification is not free, and verification can be unavailable, inconclusive, or
even contradict a correct answer. A reliable system needs an explicit decision
about when to spend more, not an unconditional pipeline.

NeuroRoute-X treats inference as a budgeted decision problem. The controller uses
the initial answer and the available verification options to choose an action,
while the budget ledger makes the cost of every paid action explicit.

## Solution

For each episode, NeuroRoute-X supports three adaptive actions:

| Action | Meaning |
| --- | --- |
| **Accept** | Return the initial answer without spending on verification. |
| **Challenge** | Run one independent checker when its expected value is positive and its estimate fits the remaining budget. |
| **Abstain** | Return no answer when the expected utility is too low. |

After a challenge, a separate post-challenge policy interprets the verdict:

- **PASS** → accept. By default this is labelled a *non-authoritative checker
  pass*; only evidence projected by the Phase 10 trusted-exact projector is
  labelled authoritative, and only within the checker's supported domain. It is
  never formal proof or a calibrated probability;
- **FAIL** → abstain; a contradicted answer is not silently returned;
- **INCONCLUSIVE / UNAVAILABLE** → fall back to the baseline accept-versus-abstain comparison.

The current adaptive controller does **not** wire repair, escalation, retries,
multi-challenge loops, calibration, or policy learning into the episode. Provider
interfaces for repair and escalation exist in the execution layer, but they are
not part of the current adaptive decision path.

## Architecture

### Episode flow

```mermaid
flowchart TD
    INPUT["Input<br/>query + task type"] --> INITIAL["Initial inference<br/>ExecutionOrchestrator + provider"]
    INITIAL --> OK{"Generation<br/>succeeded?"}
    OK -- "no" --> DEGRADED["Degraded abstain<br/>no answer"]
    OK -- "yes" --> CTRL["Adaptive controller<br/>decide_adaptive once"]
    CTRL -- "accept" --> ACCEPT["Final outcome<br/>accept"]
    CTRL -- "abstain" --> ABSTAIN["Final outcome<br/>abstain"]
    CTRL -- "challenge" --> REG["Static challenger registry<br/>math available; code unavailable"]
    REG --> CHAL["ChallengeExecutor<br/>independent math checker"]
    CHAL --> POST["Post-challenge policy"]
    POST -- "PASS" --> ACCEPT
    POST -- "FAIL" --> ABSTAIN
    POST -- "INCONCLUSIVE / UNAVAILABLE" --> FALLBACK["Baseline fallback"]
    FALLBACK --> ACCEPT
    FALLBACK --> ABSTAIN
    BUDGET["Hard budget ledger<br/>reserve → reconcile"] -. "every budgeted action" .-> INITIAL
    BUDGET -. "every budgeted action" .-> CHAL
```

The diagram reflects the shipped single-challenge path. A challenge is selected
only when the controller estimates positive value of information and the
challenge estimate fits the budget. A challenge-layer failure is treated as
`UNAVAILABLE`, never as a passing signal.

### Real LangGraph `StateGraph`

The optional workflow package compiles the same four stages into a LangGraph
`StateGraph` in `src/neuroroute/workflow/graph.py`:

```mermaid
stateDiagram-v2
    [*] --> initial
    initial --> decision: initial succeeded
    initial --> finalize: initial failed
    decision --> challenge: chosen_action = challenge
    decision --> finalize: accept / abstain
    challenge --> finalize: always
    finalize --> [*]
```

The compiled graph uses `EpisodeGraphState`, `START`, `END`, and two conditional
edges. There is **no checkpointer, database, retry policy, loop, repair,
escalation, or second challenge**. A single `ainvoke` runs one episode and
returns the same `AdaptiveEpisodeResult` the coordinator would have returned,
plus a trace emitted by the nodes that actually ran. The graph is an
orchestration adapter, not the decision brain: the controller, budget ledger,
challengers, and providers stay framework-agnostic.

### Two orchestration modes

| Mode | Behavior |
| --- | --- |
| `coordinator` | Runs `AdaptiveEpisodeCoordinator` directly. The API returns the same episode payload with `trace: []` because no graph nodes ran. |
| `langgraph` | Runs the compiled four-node graph. The API returns `trace` events and `node_sequence` from the actual nodes. If the optional `graph` extra is unavailable, the service falls back to `coordinator` and reports `orchestration_fallback=true` with a reason; it never fabricates a graph trace. |

The default is `langgraph`, with explicit coordinator fallback. The mode can be
selected with `--orchestration`, the `NEUROROUTE_ORCHESTRATION` (or
`NEUROROUTE_ORCHESTRATOR`) environment variable, or per run in the dashboard /
`POST /api/run` body.

## Control-room dashboard

The frontend is a local React + TypeScript + Vite dashboard using Recharts for
evaluation charts and a hand-built SVG execution graph. It is served same-origin
by the existing stdlib Python server, so production needs no Node runtime.

| View | What it shows |
| --- | --- |
| **Overview** | Session run count, current scenario, chosen/final action distribution, latest budget ledger, adaptive evaluation summary, recent runs. |
| **Execution Graph** | Initial → Decision → Challenge → Finalize from actual trace events; completed/degraded/not-executed states; node routes and wall-clock durations; event table and detail JSON. |
| **Scenario Lab** | All four fixed scenarios with per-run `coordinator` / `langgraph` selection; loading, error, final decision, and post-challenge output. |
| **Decision Inspector** | Final and adaptive actions, reasons, candidate utilities, degraded priors, post-challenge policy, evidence. |
| **Budget Monitor** | Configured cap, reconciled spend, reserved and remaining budget, overspend flags, estimate-vs-actual settlement, latency ledger. |
| **Evaluation** | Existing Phase 4 artifact summaries; Recharts accuracy, coverage, cost, and latency views; strategy table and caveats. |
| **Evidence Trace** | Challenger invocation, verdict, evidence item, score type/authority, checker registry, decision provenance. |

The dashboard renders actual API values only:

- Coordinator runs show an empty trace state and offer a LangGraph rerun; no
  nodes are synthesized.
- A non-authoritative checker PASS gets a prominent critical banner; an
  authoritative PASS (trusted-exact profile only) is labelled as such, still
  with `proof=false`.
- Evaluation panels are labelled deterministic fixtures unless the artifact
  itself records a real-provider evidence source; no confidence interval is
  invented when the artifact has none.
- Execution-graph durations are labelled as node wall-clock, not inference
  latency.
- Configured estimates and measured mock settlement are separate; real billing
  is shown as disabled.
- Code execution is shown as unavailable with
  `code_execution_not_enabled`.

Navigation is a small hash router (`#/overview`, `#/graph`, `#/lab`,
`#/decision`, `#/budget`, `#/evaluation`, `#/evidence`). Dashboard run history is
in memory and resets on reload.

## Technical implementation

### Core components

| Layer | What is implemented |
| --- | --- |
| **Domain** | Immutable dataclasses and enums for budgets, costs, answers, rates, evidence, scores, and task types under `src/neuroroute/domain/`. |
| **Budget ledger** | Reserve → act → reconcile accounting in `controller/budget.py`. Unknown actual cost stays `None` (unmeasured), never zero; overspend and open reservations are surfaced. |
| **Execution** | `ExecutionOrchestrator` in `execution/orchestrator.py` runs an injected provider with typed success, failure, timeout, budget-rejection, and overspend results. |
| **Adaptive controller** | `controller/adaptive.py` chooses `accept`, `challenge`, or `abstain` once per episode using expected utility, value-of-information gating, and budget feasibility. |
| **Challenge execution** | `execution/challenge.py` reserves budget, invokes one checker under a cooperative deadline, reconciles measured cost, and records evidence or failure. |
| **Post-challenge policy** | `controller/post_challenge.py` maps a verdict to a final action without converting a checker score into a correctness probability. |
| **Episode coordinator** | `execution/episode.py` wires initial generation, one adaptive decision, at most one challenge, and the final auditable result. |
| **Workflow** | `workflow/` contains the optional four-node LangGraph adapter, state schema, node callables, and trace events. Only this package imports LangGraph. |
| **Challengers** | `challengers/` contains the offline exact-arithmetic math checker, the unavailable code checker, versioned benchmark registries, explicit trust levels, and registry-owned evidence projection (trusted-exact is opt-in). |
| **Providers** | Deterministic mocks in `providers/fake.py`; an optional lazily imported Gemini adapter in `providers/gemini.py`. The demo defaults to mock and selects Gemini per run through `demo/providers.py`; the offline tests do not require Gemini. |
| **Evaluation** | Offline harness in `evaluation/` with versioned fixtures, independent graders, mock baselines and Phase 10 provider strategies, verification/token/cost metrics, reports, and run manifests. Mock and provider aggregates are kept separate. |
| **Demo backend** | Stdlib HTTP server in `demo/app.py`, service wiring in `demo/service.py`, and a read-only evaluation artifact store in `demo/evaluation.py`. |
| **Dashboard** | React/TypeScript/Vite application in `frontend/`, built to `frontend/dist` and served by the demo backend. |

### Budget accounting

Every budgeted action follows the same lifecycle:

1. check that the estimate fits the remaining budget;
2. reserve the estimated USD and latency;
3. perform the call;
4. reconcile the reservation with measured actuals.

A refused reconciliation leaves the reservation open and records the overage.
The system does not clamp an overspend or pretend an unmeasured failure was
free. Estimated and actual costs remain separate fields.

### Math challenger

The shipped `MathChallenger` is deterministic, local, and offline. It:

1. looks up the normalized query in a small versioned math benchmark registry;
2. extracts a candidate answer expression from the model text using strict
   extraction rules;
3. parses the expression with an AST allowlist;
4. evaluates it exactly with `fractions.Fraction`;
5. compares the exact value with the benchmark's expected rational value.

It supports basic arithmetic expressions, not general symbolic mathematics. A
query outside the six-case registry, an unparseable answer, an ambiguous answer,
or an oversized expression produces `INCONCLUSIVE`, not a guess.
The default `TRUSTED_CHECKERS` projector set ships empty, so the demo path's
`PASS` is non-authoritative evidence unless the trusted-exact profile is
explicitly selected (Phase 10.1: `DemoService` wires
`trusted_evidence_projector()` + `default_registry(trusted_exact_math=True)`
into both the mock and Gemini coordinator builders only when the profile is
`trusted_exact`). Only then can an exact PASS/FAIL verdict be authoritative,
only within the supported arithmetic domain, and the episode still records
`proof=false` and `correctness_claim=null`.

### Code checker availability

The `code_benchmark` challenger is registered for audit but is **unavailable**:

- availability reason: `code_execution_not_enabled`;
- the only shipped runner is `UnavailableRunner`;
- it never executes, imports, or evaluates candidate code;
- it is not offered as a selectable challenge option.

The demo therefore shows a code request without a challenge and without code
execution.

### Evaluation harness

The evaluation package compares strategies on identical cases in identical
order. It uses independent graders rather than challenger verdicts as ground
truth, records per-case evidence sources, and writes a manifest with dataset
version/split/checksum, strategy configuration, seed, and timestamp.

Implemented strategies:

| Strategy | Behavior |
| --- | --- |
| `always_cheap` | One initial provider call; no challenge or escalation. |
| `confidence_threshold` | Accept when fixture self-reported confidence ≥ 0.7; otherwise abstain. The confidence signal is an explicitly uncalibrated heuristic. |
| `neuroroute_adaptive_challenge_v1` | The real single-challenge adaptive coordinator: one initial answer, one adaptive decision, at most one challenge. |
| `provider_initial_no_challenge_v1` | Phase 10: one injected-provider (for example Gemini) initial call, no verification. Tokens, measured latency/cost, estimates, and provider failures are recorded separately from configured estimates. |
| `provider_fixed_trusted_verification_v1` | Phase 10: one initial provider answer plus fixed trusted-exact verification against the benchmark case's independent expected answer (PASS accepts; FAIL/INCONCLUSIVE/UNAVAILABLE abstains). |
| `provider_adaptive_challenge_v1` | Phase 10: the adaptive coordinator over an injected provider, with the executor projector configurable to the trusted-exact profile. |

Phase 10 adds a 24-case versioned arithmetic benchmark fixture
(`tests/fixtures/evaluation/math_eval_v2_dev.json`, split `dev`) covering
fractions, decimals, negatives, parentheses/precedence, exponents, large
integers, ambiguous unknowns, undefined division, and unsupported expressions.
Gold answers are independent grading targets held outside provider prompts.
Metrics include accuracy over graded answers only, coverage, abstention,
verification outcome/authoritative counts, intervention precision and harmful
intervention rate, p50/p95 latency, and cost per query/per correct answer with
sample sizes and confidence intervals where the graded sample supports them.
**No live Gemini evaluation has been run for Phase 10**; provider strategies are
verified offline with fake clients, and any future live run needs separate
approval. Mock and provider results are summarized per strategy/evidence
source and must never be combined into one aggregate.

## Demo: install and run

### Requirements

- Python 3.11 or newer.
- The Python core has **no third-party runtime dependencies**.
- Node.js 20+ and npm for building the dashboard (optional if you only want the
  legacy static UI).
- No API key, model download, database, or external service is required.

### 1. Install Python

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
```

The `dev` extra declares `pytest` only. Install `ruff` and `mypy` separately if
you want to reproduce the lint and type checks.

For the LangGraph mode, install the optional graph extra:

```bash
python3 -m pip install -e ".[graph]"
```

The core project remains importable without LangGraph. If the extra is missing,
the demo reports `langgraph_unavailable` and falls back to the coordinator.

Optional live Gemini inference (Phase 9) requires the `gemini` extra:

```bash
python3 -m pip install -e ".[gemini]"
```

Then set `GEMINI_API_KEY` in the process environment or in a local gitignored
`.env` file at the repository root. The process environment wins. The key is
never logged, serialized, or returned by the API. Without the SDK or key, Gemini
is shown as unavailable and mock remains the default; nothing fails silently.

### 2. Build the dashboard (optional but recommended)

```bash
cd frontend
npm ci
npm run typecheck
npm run build
cd ..
```

`npm ci` uses the committed `package-lock.json`. If you prefer, `npm install`
works too. The production build is written to `frontend/dist/`, which is
gitignored.

### 3. Start the server

```bash
PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration langgraph
```

Open <http://127.0.0.1:8000/>.

The server auto-detects `frontend/dist/index.html` and serves the React build.
If no build exists, `/` serves the Phase 5 static UI and `/static/*` remains
available. To point at another build explicitly:

```bash
PYTHONPATH=src python3 -m neuroroute.demo.app --web-dir frontend/dist
```

Host/port, orchestration, and default-provider overrides:

```bash
PYTHONPATH=src python3 -m neuroroute.demo.app \
  --host 127.0.0.1 --port 8765 --orchestration coordinator --provider mock
```

`--provider` accepts `mock` (default) or `gemini`. It sets the *default* only;
the dashboard can still choose a provider per run. The equivalent environment
variable is `NEUROROUTE_PROVIDER`.

Verification authority is configured the same explicit way (Phase 10.1):

```bash
PYTHONPATH=src python3 -m neuroroute.demo.app \
  --orchestration langgraph --provider mock --verification-profile trusted_exact
```

`--verification-profile` accepts `untrusted` (default; Phase 9 behavior
unchanged) or `trusted_exact`. The equivalent environment variable is
`NEUROROUTE_VERIFICATION_PROFILE`. Trusted-exact mode wires
`trusted_evidence_projector()` into the live challenge executor and records
the math checker at `trusted_exact` trust level; unsupported, ambiguous,
malformed, or undefined cases remain `INCONCLUSIVE`, code remains
`UNAVAILABLE`, and `proof` remains `false`. The active profile is exposed as
`verification_profile` on `/api/health`, `/api/scenarios`, and every
`/api/run` payload (and in the dashboard shell/Scenario Lab).

If the package is installed in the active environment, `PYTHONPATH=src` is not
required.

### Selecting Gemini in the dashboard

Open the **Scenario Lab** and use the **Inference provider** control. Gemini is
enabled only when the SDK is installed and a key is present. A Gemini run:

- makes at most one initial Gemini call; repair and escalation are not wired;
- reports measured token usage and latency from the provider response;
- prices that usage with the configured free-tier zero-price table, so USD cost
  is `0.0`; challenge cost and latency remain local checker fixtures;
- has a zero-USD hard budget (`max_usd=0.0`, `max_ms=30_000`) and records any
  measured nonzero provider cost as an overspend instead of clamping it;
- never retries and never falls back to mock. A failure is surfaced as an
  abstain with the provider failure code, and the initial answer is not shown;
- labels the four scripted scenario expectations as **mock-only**; Gemini output
  is displayed as produced and is never graded against those expectations.

Mock stays the default for the service, API, CLI, and dashboard.

### Development mode (hot reload)

```bash
# terminal 1 — backend
PYTHONPATH=src python3 -m neuroroute.demo.app --port 8000

# terminal 2 — Vite dev server
cd frontend
npm run dev   # http://127.0.0.1:5173, proxies /api to 127.0.0.1:8000
```

### Local API

| Endpoint | Purpose |
| --- | --- |
| `GET /` | React production build when present, otherwise the legacy static UI. |
| `GET /api/health` | Process health, provider availability, orchestration status, and frontend serving mode. |
| `GET /api/scenarios` | Deterministic scenario catalog, provider availability, and checker availability. |
| `GET /api/evaluation` | Read-only view over existing Phase 4 evaluation summaries. Optional `?run=<run-id>`. |
| `POST /api/run` | Run one episode with `{"scenario_id": "math_correct"}`, optional `"orchestration": "coordinator" | "langgraph"` and `"provider": "mock" | "gemini"`, or `{"query": "...", "task_type": "math" | "code"}`. |
| `GET /assets/*` | Hashed Vite build assets. Missing assets return a real 404. |
| `GET /static/*` | Legacy Phase 5 static UI assets. |

The mock provider maps only the query text to a predefined answer. It has no
dataset or gold-answer handle, and the server never executes submitted code.

### Offline tests

The unit and integration suites make no network, API-key, or model calls. With
the development extra installed:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q
```

Frontend checks:

```bash
cd frontend
npm run typecheck
npm run build
```

## Demo scenarios

The demo is designed to make the decision logic visible rather than to simulate a
real model benchmark.

| Scenario | Input | Challenge result | Final outcome | LangGraph nodes |
| --- | --- | --- | --- | --- |
| **Correct math** | `What is 2 + 2?` → mock answer `4` | `PASS` | **Accept** (`accept_non_authoritative_checker_pass`) | 4 (`initial → decision → challenge → finalize`) |
| **Incorrect math** | `What is 6 * 7?` → mock answer `41` | `FAIL` | **Abstain** (`abstain_contradicted_by_challenge`) | 4 |
| **Inconclusive math** | `What is x + 2 when x is unknown?` → mock answer `x + 2` | `INCONCLUSIVE` | **Abstain** (`abstain_baseline_fallback`) | 4 |
| **Code checker unavailable** | `Write a function that adds two numbers.` → mock code text | No challenge; `code_execution_not_enabled` is shown | **Abstain** (`abstain_no_challenge`) | 3 (`initial → decision → finalize`) |

These outcomes describe the deterministic mock path. In Gemini mode the same
four inputs are still selectable, but the expected-outcome column is labelled
**mock-only**: a Gemini answer is shown as produced and is never graded against
the scripted answer. A Gemini failure yields an abstain rather than a scripted
answer.

In `coordinator` mode the final actions are the same, but `trace` is empty
because no graph nodes ran. The dashboard explicitly distinguishes the two
cases.

The UI also shows the execution timeline, decision candidates, registered
checkers, evidence details, budget ledger, cost/latency provenance, and
degraded-decision status.

## Orchestration modes

The service accepts one explicit mode per run:

```json
{"scenario_id": "math_correct", "orchestration": "langgraph"}
```

or:

```json
{"scenario_id": "math_correct", "orchestration": "coordinator"}
```

Fallback behavior is explicit and auditable:

- requested `langgraph` with the extra installed → `orchestration_effective:
  "langgraph"`, real trace;
- requested `langgraph` without the extra → `orchestration_effective:
  "coordinator"`, `orchestration_fallback: true`, reason
  `langgraph_unavailable`, empty trace;
- requested `coordinator` → coordinator directly, empty trace.

The coordinator and graph share the same `AdaptiveEpisodeCoordinator` stages, so
final actions and budget accounting are expected to match. Parity tests cover
this.

## Evaluation methodology

The offline evaluation harness is real code with deterministic fixtures. It is
not a real-model benchmark.

### Data and splits

The checked-in fixture dataset is `math_eval_fixture` v1, with separate `dev`
and `eval` splits. Each split contains **three math cases**. Dataset identity,
split, and a SHA-256 checksum are recorded in every run manifest. The runner
rejects eval-split tuning and requires an explicit `purpose="evaluation"` or
`purpose="tuning"`.

### Baselines

Only the three strategies listed above are implemented. The broader baseline set
in `docs/EXPERIMENT_PLAN.md` is a research plan, not current functionality.

### Metrics

The harness computes:

- accuracy over graded answers only, with `n_graded`, `n_correct`, and graded
  coverage;
- abstention rate;
- degraded-decision rate when reported;
- total cost, cost per query, and cost per correct answer when coverage is
  complete;
- cost and latency coverage, with unknown values kept as `null`;
- latency p50 and p95;
- intervention rate, intervention precision, and harmful-intervention
  count/rate when paired counterfactuals exist;
- budget adherence;
- bootstrap confidence intervals with a fixed seed. CIs are suppressed when
  fewer than 10 answers are graded, and small samples are marked exploratory.

### Stored offline runs

The Phase 4 harness can write deterministic mock fixture runs under:

```text
artifacts/phase4_offline_eval/
├── dev_mock_v3_ci_fixed/
└── eval_mock_v3_ci_fixed/
```

Each run contains `summary.json`, `report.md`, and `case_results.jsonl`. These
runs use the real local math checker with scripted initial answers, not Gemini.

**`artifacts/` is gitignored and intentionally not committed.** A fresh clone
will show the dashboard's explicit “No evaluation artifact available” state
until a local run is generated. The `GET /api/evaluation` endpoint only reads
existing files; it never runs an evaluation or invents values.

The local fixture runs have **N=3 per split**. Accuracy point estimates are
computed over very few graded answers, and confidence intervals are suppressed
because fewer than 10 answers were graded. They validate the harness,
provenance, and accounting — **they do not establish that NeuroRoute-X
outperforms any baseline or real model.**

No statistically significant improvement, real-model superiority, or
cost-saving claim is made.

## Verification

Last verified for the Phase 8 release audit:

```text
Python:       1367 passed
TypeScript:   tsc --noEmit passed
Build:        Vite production build passed
Lint/format:  ruff check and ruff format --check passed on changed Python files
Types:        mypy passed on the demo backend modules
```

Manual checks:

- `/` and deep links return the React build when `frontend/dist` exists.
- Hashed assets return JavaScript/CSS; missing assets return 404.
- `/static/index.html` still serves the legacy UI.
- `/api/health` reports `frontend: {built: true, serving: "react"}`.
- `/api/evaluation` returns the selected artifact verbatim, or
  `available: false` when none exists.
- All four scenarios return HTTP 200 in both orchestration modes with the final
  actions listed above.
- Browser console shows no errors on the seven dashboard views.

The release gate above covers the changed demo files. A repo-wide
`ruff check src tests` / `ruff format --check src tests` / `mypy src/neuroroute`
currently reports pre-existing findings (mostly line length, import ordering,
and optional-value typing) outside this phase's scope. They are release debt,
not a passing CI claim.

A quick scenario smoke check:

```bash
curl -s http://127.0.0.1:8000/api/health
curl -s -X POST http://127.0.0.1:8000/api/run \
  -H 'Content-Type: application/json' \
  -d '{"scenario_id":"math_correct","orchestration":"langgraph"}'
```

## Screenshots

No screenshots are committed, because a screenshot is evidence of a specific
local run and must not be fabricated. To capture real screenshots for a
submission:

1. Build and start the dashboard with the production build:

   ```bash
   cd frontend && npm ci && npm run build && cd ..
   PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration langgraph
   ```

2. Open <http://127.0.0.1:8000/> and run each scenario from **Scenario Lab** so
   the views contain real API payloads.
3. Use a desktop viewport at least 1280 px wide (1440×900 recommended) so the
   execution graph and tables are readable.
4. Capture each view and save it under `docs/screenshots/`:

   ```text
   docs/screenshots/overview.png
   docs/screenshots/execution-graph.png
   docs/screenshots/scenario-lab.png
   docs/screenshots/decision-inspector.png
   docs/screenshots/budget-monitor.png
   docs/screenshots/evaluation.png
   docs/screenshots/evidence-trace.png
   ```

   On macOS, a full-window capture is:

   ```bash
   mkdir -p docs/screenshots
   screencapture -x docs/screenshots/overview.png
   ```

5. Keep the visible “deterministic mock” badge and the fixture caveats in the
   frame. Do not edit values, remove caveats, or present a screenshot as a
   real-model result.
6. If you add images, reference them from this section with relative links.
   Until then, the list above is an instruction, not a claim that files exist.

## Limitations and honest disclosures

- **Mock is the default; Gemini is opt-in.** The demo defaults to deterministic
  scripted mock inference. A Gemini run is possible only after an operator
  installs the `gemini` extra and supplies `GEMINI_API_KEY`; the dashboard
  disables the Gemini control otherwise.
- **Gemini coverage is limited.** Gemini runs pin the BASE
  `gemini-3.1-flash-lite` model and make at most one initial call per episode.
  Repair, escalation, retries, and fallback to mock are not wired. STRONG Gemini
  remains unverified and is not used.
- **Gemini cost is an application-level zero-price policy.** The configured
  free-tier table has zero input/output prices and the budget is `max_usd=0.0`.
  This is not a guarantee that Google will not bill the project; billing is
  disabled on the project, and any measured nonzero cost is recorded as an
  overspend. Gemini token usage and latency are measured from the response;
  challenge cost and latency remain local fixtures.
- **Adaptive priors are uncalibrated heuristics.** The controller reports
  `controller_degraded=true` when its accept rate or challenge priors are
  uncalibrated. They are not calibrated probabilities.
- **Cost and latency are provisional or mock values.** Demo token counts,
  provider cost, and provider latency are configured fixtures. Checker planning
  latency is also a configured estimate; recorded checker wall-clock is local.
  None of these is a real-provider performance measurement. Local checker USD
  cost is structurally zero, not a benchmark result.
- **A math PASS is not proof.** The default demo projector (`TRUSTED_CHECKERS`
  empty) makes checker evidence audit-only and non-authoritative. Phase 10's
  opt-in trusted-exact profile can mark an exact PASS/FAIL authoritative only
  within the supported arithmetic domain; the episode still explicitly records
  `proof=false` and `correctness_claim=null`, and inconclusive/unavailable
  outcomes are never promoted.
- **No real Gemini benchmark results exist yet.** Phase 10 provider evaluation
  strategies are implemented and tested offline with fake clients. Accuracy,
  cost, or latency superiority must not be claimed until a separately approved
  live evaluation on identical cases has been run and reported with sample
  sizes and intervals.
- **Code execution is unavailable by default.** No sandbox, subprocess, import,
  `exec`, or `eval` path for candidate code is implemented. Submitted code is
  never executed.
- **Only one challenge is supported.** There is no repair, escalation, second
  challenge, retry loop, calibration artifact, bandit update, or learned policy
  in the current episode path.
- **The fixture evaluation is small.** The original Phase 4 Dev/Eval fixtures
  contain three cases each; Phase 10 adds a 24-case dev benchmark. These runs
  validate framework behavior, not statistical significance or superiority.
- **Evaluation artifacts are local and gitignored.** The dashboard shows an
  explicit empty state on a fresh clone; it never invents results.
- **No production claims.** The HTTP server is a local demo transport. There is
  no authentication, TLS, rate limiting, persistence layer, or production
  security hardening.
- **Dashboard state is in memory.** Run history resets on reload; there is no
  database.
- **The frontend bundle is not code-split.** Recharts makes the production
  JavaScript roughly 606 kB before gzip; Vite emits a chunk-size warning.
- **No browser automation tests are committed.** Verification is manual plus
  TypeScript, production build, and backend unit tests.
- **The execution graph scrolls horizontally on narrow screens.** Labels are not
  compressed below readability.

## Future work

The following are planned directions, not implemented features:

- **Real-model comparisons.** Run reproducible BASE/STRONG evaluations after
  provider verification, with explicit spend controls and complete
  model/provenance records.
- **Larger evaluation sets.** Build larger, deduplicated Dev/Eval splits with
  independent graders and pre-registered metrics.
- **Calibrated confidence.** Fit and validate probability calibration with
  reliability diagrams, Brier score, and ECE before calling any score
  `p_success`.
- **Secure code execution.** Add an isolated, no-network runner with CPU,
  memory, wall-clock, and output limits — and treat its safety claims as
  separately reviewable.
- **Repair, escalation, and multi-challenge episodes.** Wire the existing
  provider interfaces into a measured decision loop with harmful-intervention
  accounting.
- **Broader task support.** Add task-specific challengers beyond arithmetic and
  keep checker availability explicit.
- **Persistence and observability.** Add decision/outcome storage, policy
  versions, propensities, and reproducible experiment artifacts.
- **Dashboard hardening.** Add code splitting, browser automation tests, and
  optional persisted run history.

## Technology stack

| Area | Current choice |
| --- | --- |
| Language | Python 3.11+ |
| Python runtime dependencies | None (`dependencies = []`) |
| Testing | `pytest>=8` |
| Math verification | Standard-library `ast` and `fractions.Fraction` |
| Demo transport | `http.server.ThreadingHTTPServer` |
| Dashboard | React 18, TypeScript 5.7, Vite 6, Recharts 2.15 |
| Dashboard navigation | Small custom hash router; no routing library |
| Optional provider extra | `google-genai>=1.67,<2` for the Gemini adapter |
| Optional orchestration extra | `langgraph>=1.0.10,<2` for `neuroroute.workflow` |
| Not used | FastAPI, LangChain, PostgreSQL, Docker, NumPy, scikit-learn |

The Python core (`domain/`, `controller/`, `execution/`, `providers/`) remains
stdlib-only and does not import LangGraph or the Gemini SDK. The dashboard has
no CDN, external font, or runtime network dependency; it talks only to the
same-origin demo API.

## Repository structure

```text
neuroroute-x/
├── src/neuroroute/
│   ├── domain/          # Dataclasses, enums, scoring, serialization
│   ├── controller/      # Adaptive policy, budget ledger, post-challenge policy
│   ├── execution/       # Orchestrator, challenge executor, episode coordinator
│   ├── workflow/        # Optional four-node LangGraph StateGraph adapter
│   ├── challengers/     # Math checker, code checker foundation, registry
│   ├── providers/       # Provider protocols, deterministic mocks, Gemini adapter
│   ├── evaluation/      # Cases, baselines, metrics, reports, manifests
│   └── demo/            # Stdlib HTTP server, service, static UI fallback
├── frontend/            # React + TypeScript + Vite + Recharts dashboard
│   ├── src/             # API client, state, components, seven views
│   └── dist/            # Production build (gitignored)
├── tests/
│   ├── unit/            # Offline component and contract tests
│   ├── integration/     # End-to-end fixture and episode tests
│   └── fixtures/        # Versioned evaluation fixtures
├── examples/            # Manual smoke scripts and execution demo
├── docs/                # Research notes, phase reports, demo script
├── artifacts/           # Local evaluation runs (gitignored)
├── AGENTS.md            # Repository development rules
├── pyproject.toml       # Package metadata, extras, and test configuration
└── README.md
```

## Further reading

- [`docs/RESEARCH_PROBLEM.md`](docs/RESEARCH_PROBLEM.md) — problem framing, hypotheses, and falsification criteria.
- [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md) — component design and data flow.
- [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — planned baselines, metrics, and experiments.
- [`docs/PHASE3_2_REPORT.md`](docs/PHASE3_2_REPORT.md) — adaptive episode, challenge executor, and post-challenge policy.
- [`docs/PHASE4_REPORT.md`](docs/PHASE4_REPORT.md) — evaluation framework, metrics, and offline fixture runs.
- [`docs/PHASE6_REPORT.md`](docs/PHASE6_REPORT.md) — LangGraph workflow and parity tests.
- [`docs/PHASE6_1_REPORT.md`](docs/PHASE6_1_REPORT.md) — demo integration and orchestration selection.
- [`docs/PHASE7_REPORT.md`](docs/PHASE7_REPORT.md) — React control-room dashboard.
- [`docs/PHASE8_REPORT.md`](docs/PHASE8_REPORT.md) — release audit, verification, and submission preparation.
- [`docs/PHASE9_REPORT.md`](docs/PHASE9_REPORT.md) — optional per-request Gemini provider selection.
- [`docs/PHASE10_REPORT.md`](docs/PHASE10_REPORT.md) — trusted-exact verification and offline Gemini evaluation framework (no live benchmark results).
- [`docs/PHASE10_1_REPORT.md`](docs/PHASE10_1_REPORT.md) — wiring the trusted-exact profile into the live demo path (`--verification-profile`).
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — 3–5 minute demo script.
- [`docs/PHASE2_2_REPORT.md`](docs/PHASE2_2_REPORT.md) — optional Gemini adapter and its limits.
- [`docs/OPEN_DECISIONS.md`](docs/OPEN_DECISIONS.md) — unresolved decisions and open questions.

## License

License is not yet selected (`TBD` in `pyproject.toml`). Third-party datasets and
model weights retain their own licenses.
