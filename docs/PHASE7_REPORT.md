# Phase 7 report — React control-room dashboard

**Status:** implemented, type-checked, production-built, served by the existing
stdlib demo server, and manually verified against the running backend. No Git
commit, push, reset, or checkout was performed. `README.md` was not modified.

## 1. What was built

A React + TypeScript + Vite dashboard under `frontend/` with Recharts charts and
a hand-built SVG execution graph. It is served same-origin by
`neuroroute.demo.app`; there is no separate Node runtime in production.

Views:

| View | Content |
| --- | --- |
| Overview | Session run count, current scenario, chosen/final action distribution, latest budget ledger, adaptive evaluation summary, recent runs |
| Execution Graph | Initial → Decision → Challenge → Finalize from actual trace events; completed/degraded/skipped states; node durations and routes; event table and detail JSON |
| Scenario Lab | All four fixed scenarios; per-run `coordinator` / `langgraph` selection; loading, error, final decision and post-challenge output |
| Decision Inspector | Final action and reason, adaptive action and reason, candidate utilities, degraded priors, post-challenge policy, evidence |
| Budget Monitor | Configured cap, reconciled spend, reserved, remaining, overspend flags, estimate-vs-actual table, latency ledger |
| Evaluation | Existing Phase 4 artifact summaries; Recharts accuracy, coverage, cost and latency; strategy table; caveats |
| Evidence Trace | Challenger invocation, verdict, evidence item, score type/authority, checker registry, decision provenance |

Honesty rules enforced in the UI:

- A non-authoritative checker PASS is called out in a critical banner on both
  the Decision Inspector and Evidence Trace.
- Evaluation panels are labelled “Mock fixtures” and read artifact values
  verbatim. No confidence interval is drawn when the artifact has none.
- Execution-graph durations are labelled as node wall-clock, not inference
  latency.
- Coordinator runs show an empty trace state and offer a LangGraph rerun; no
  nodes are synthesized.
- Cost panels distinguish configured estimates from measured mock-fixture
  settlement; real billing is shown as disabled.
- Code execution is shown as unavailable with the registry reason
  `code_execution_not_enabled`.

## 2. Backend additions (additive only)

| File | Change |
| --- | --- |
| `src/neuroroute/demo/evaluation.py` | New read-only `EvaluationArtifactStore`: discovers existing `artifacts/phase4_offline_eval/*/summary.json`, validates run names, returns summaries verbatim, reports `available: false` when absent |
| `src/neuroroute/demo/app.py` | Added `GET /api/evaluation`; optional production `web_dir`; SPA fallback for extension-less routes; real 404 for missing assets; `/static/*` legacy UI retained; `--web-dir` CLI option; health reports frontend mode |
| `.gitignore` | Ignores `frontend/node_modules/` and `frontend/dist/` |

No controller, budget, challenger, provider, or workflow semantics changed. The
server still has no third-party runtime dependency; `dependencies = []` is
unchanged.

## 3. Files added

**Frontend**

```text
frontend/package.json
frontend/package-lock.json
frontend/tsconfig.json
frontend/vite.config.ts
frontend/index.html
frontend/src/main.tsx
frontend/src/App.tsx
frontend/src/styles.css
frontend/src/api/types.ts
frontend/src/api/client.ts
frontend/src/lib/format.ts
frontend/src/lib/routes.ts
frontend/src/lib/evaluation.ts
frontend/src/state/DashboardContext.tsx
frontend/src/components/icons.tsx
frontend/src/components/ui.tsx
frontend/src/components/AppShell.tsx
frontend/src/components/ExecutionGraph.tsx
frontend/src/pages/Overview.tsx
frontend/src/pages/ExecutionGraphPage.tsx
frontend/src/pages/ScenarioLab.tsx
frontend/src/pages/DecisionInspector.tsx
frontend/src/pages/BudgetMonitor.tsx
frontend/src/pages/Evaluation.tsx
frontend/src/pages/EvidenceTrace.tsx
```

**Backend and tests**

```text
src/neuroroute/demo/evaluation.py
tests/unit/test_demo_web.py
docs/PHASE7_REPORT.md
```

**Modified**

```text
src/neuroroute/demo/app.py
.gitignore
AGENTS.md
```

`README.md` was not modified.

## 4. Install and run

```bash
# Install frontend dependencies (creates package-lock.json)
cd frontend
npm install

# Type-check
npm run typecheck

# Production build -> frontend/dist
npm run build

# Serve the built dashboard through the existing Python server
cd ..
PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration langgraph
# open http://127.0.0.1:8000/
```

The server auto-detects `frontend/dist/index.html`. To point at another build:

```bash
PYTHONPATH=src python3 -m neuroroute.demo.app --web-dir frontend/dist
```

If the build is absent, `/` serves the Phase 5 static UI and `/static/*`
continues to work.

Development with hot reload:

```bash
# terminal 1
PYTHONPATH=src python3 -m neuroroute.demo.app --port 8000

# terminal 2
cd frontend
npm run dev   # http://127.0.0.1:5173, proxies /api to :8000
```

## 5. Validation

```text
npm run typecheck   -> passed
npm run build       -> passed (Vite 6.4.6, 459 modules)
python pytest       -> 1367 passed in 4.67s
mypy                -> passed for demo app and evaluation module
ruff check/format   -> passed for changed Python files
```

Phase 6.1 baseline was 1355 tests; **12 new backend tests** were added in
`tests/unit/test_demo_web.py`.

Production output:

```text
dist/index.html                  0.79 kB
dist/assets/index-*.css         20.85 kB
dist/assets/index-*.js         606.51 kB  (gzip 172.59 kB)
```

Manual browser verification against `http://127.0.0.1:8011` with the production
build:

- `/` and deep links such as `/decision` return the React index.
- `/assets/<hashed>.js` returns JavaScript; a missing asset returns 404.
- `/static/index.html` still returns the legacy Phase 5 UI.
- `/api/health` reports `frontend: {built: true, serving: "react"}`.
- `/api/evaluation` returns `eval_mock_v3_ci_fixed` with 4 runs and 3 strategies.
- All four scenarios in both modes returned HTTP 200 with identical final
  actions to the coordinator reference:
  - `math_correct` → `accept` / `accept_non_authoritative_checker_pass`
  - `math_incorrect` → `abstain` / `abstain_contradicted_by_challenge`
  - `math_inconclusive` → `abstain` / `abstain_baseline_fallback`
  - `code_unavailable` → `abstain` / `abstain_no_challenge`
- LangGraph traces: math scenarios 4 nodes
  (`initial → decision → challenge → finalize`); `code_unavailable` 3 nodes
  (`initial → decision → finalize`); coordinator runs return `trace: []`.
- Browser console had no errors on Overview, Execution Graph, Scenario Lab,
  Decision Inspector, Budget Monitor, Evaluation, or Evidence Trace.
- The execution graph visibly marked Challenge as `not executed` for
  `code_unavailable` and highlighted only the three real nodes.

## 6. Known limitations

- Run history is in-memory and resets on reload; there is no database or
  persistence layer.
- The dashboard is a local research demo: no authentication, TLS, multi-user
  state, or production hardening.
- Evaluation charts read local artifact files; if
  `artifacts/phase4_offline_eval/` is absent, the page shows an explicit empty
  state rather than data.
- The Vite bundle is ~606 kB before gzip because Recharts is included; Vite
  emits a chunk-size warning. No code splitting was added in this phase.
- There are no browser automation tests in the repo; verification was manual
  plus TypeScript, production build, and backend unit tests.
- Under 560 px viewport width the SVG graph scrolls horizontally rather than
  compressing labels below readability.
- All inference, cost, and latency values remain deterministic mock fixtures.
  No live Gemini/API call was made, billing is disabled, and STRONG inference
  remains unverified.
- `TRUSTED_CHECKERS` remains empty; checker PASS remains non-authoritative.
- `README.md` intentionally remains unchanged until review.
