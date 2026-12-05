# Phase 8 report — final documentation and release-readiness audit

**Status:** documentation and audit complete. No Git commit, push, reset, or
checkout was performed. No controller, budget, challenge, workflow, provider, or
API semantics were changed. No new framework or runtime dependency was added.

**Scope:** README rewrite, a 3–5 minute demo script, a release audit, full
verification, and a submission checklist. The deadline is **December 5, 2026**;
the priority was a reliable submission over additional features.

## 1. Changed files

| File | Change |
| --- | --- |
| `README.md` | Rewritten to document the implemented project: research problem, challenge-first controller, real LangGraph `StateGraph`, React dashboard, backend/workflow architecture, all four scenarios, both orchestration modes, install/startup, evaluation methodology and fixture limits, verification, screenshot instructions, limitations, future work, stack, and repository layout. |
| `docs/DEMO_SCRIPT.md` | New 3–5 minute demo script with timing, exact scenarios, honesty cues, fallback path, and recording checklist. |
| `docs/PHASE8_REPORT.md` | This report. |
| `AGENTS.md` | Phase gate moved to Phase 8; Phase 7 scope remains in force. |

No Python or frontend source file was modified in Phase 8. The only tracked
documentation changes are `README.md` and `AGENTS.md`; the other two files are
new.

## 2. Release audit

### 2.1 `.gitignore`

Checked and adequate:

- `.env` and `.env.*` ignored, with `!.env.example` intentionally allowed.
- Python bytecode, caches, virtual environments, coverage, and build metadata
  ignored.
- `data/raw/`, `data/processed/`, `data/artifacts/`, and `artifacts/` ignored.
- `frontend/node_modules/` and `frontend/dist/` ignored.
- `.DS_Store` ignored.

`git check-ignore` confirmed `.env`, `frontend/dist/index.html`,
`frontend/node_modules/.package-lock.json`, and the local evaluation summaries
are ignored. `.env.example` is intentionally not ignored.

### 2.2 Secrets and environment handling

- `.env` exists locally and is ignored; it is **not tracked**.
- `git ls-files` contains no `.env` file.
- `.env.example` declares only the `GEMINI_API_KEY` name; no value was printed
  during the audit.
- A scan of tracked and untracked source for common key/private-key patterns
  found no matches. No credential, token, password, or authorization header was
  printed.
- The Gemini adapter is lazily imported and is not exercised by the demo or
  tests. The demo payload explicitly reports `gemini_called: false`.

### 2.3 Frontend build artifacts

- `frontend/dist/` and `frontend/node_modules/` are ignored and must not be
  committed.
- `frontend/package-lock.json` is present and used by `npm ci`.
- The production build is self-contained: no CDN, external font, or remote
  runtime URL. The only source URL is the Vite dev proxy target
  `http://127.0.0.1:8000`; the browser client fetches same-origin `/api/*`.
- Production output: `dist/index.html` 0.79 kB, CSS 20.85 kB, JavaScript
  606.51 kB (gzip 172.59 kB). Vite emits a chunk-size warning because Recharts is
  included; this is documented, not hidden.
- The server serves `/assets/*` with real 404s for missing files, SPA fallback
  for extension-less routes, and keeps `/static/*` available.

### 2.4 Python dependency extras

`pyproject.toml` declares:

| Extra | Contents |
| --- | --- |
| core | `dependencies = []` — no third-party Python runtime dependency |
| `dev` | `pytest>=8.0` |
| `gemini` | `google-genai>=1.67,<2` |
| `graph` | `langgraph>=1.0.10,<2` |

`pip install --dry-run -e ".[dev]"` and `-e ".[graph]"` both resolved
successfully. Note that `dev` does **not** include `ruff` or `mypy`; they must be
installed separately. The README now says so.

### 2.5 README commands

Verified against the working tree:

- `npm ci --dry-run` succeeds (with npm install-script warnings for `esbuild`
  and `fsevents`, which do not block the build).
- `npm run typecheck` succeeds.
- `npm run build` succeeds.
- `PYTHONPATH=src python3 -m neuroroute.demo.app --help` shows the documented
  `--host`, `--port`, `--orchestration`, and `--web-dir` options.
- The documented LangGraph startup command serves the React build and reports
  `frontend: {built: true, serving: "react"}`.
- Coordinator startup, the `NEUROROUTE_ORCHESTRATION` variable, and the
  `NEUROROUTE_ORCHESTRATOR` alias all select `coordinator`.
- With no build, `/` serves the legacy static UI and health reports
  `frontend: {built: false, serving: "static"}`.

### 2.6 API and frontend integration

Verified on a live server:

| Check | Result |
| --- | --- |
| `GET /api/health` | 200, `orchestration.effective = langgraph`, React frontend reported |
| `GET /` | 200 HTML with the React root |
| `GET /decision` | 200 HTML, SPA fallback |
| `GET /assets/<hashed>.js` | 200 JavaScript |
| `GET /assets/missing-file.js` | 404 JSON `not_found`, not HTML |
| `GET /static/index.html` | 200 legacy UI |
| `GET /api/nope` | 404 JSON `not_found`, not SPA HTML |
| `GET /api/evaluation` | 200, artifact available, 4 runs, 3 strategies |
| `GET /api/evaluation?run=does-not-exist` | 400 `invalid_evaluation_run` |
| Missing evaluation root | 200 with `available: false`, empty runs, `summary: null` |

The missing-artifact path was also checked in the browser: the Evaluation page
showed “No evaluation artifact available”, rendered no charts, and produced no
console errors.

### 2.7 Git status and uncommitted work

The working tree is intentionally dirty and uncommitted. Before this report was
added it contained **66** `git status --short` entries; including this report it
is **67**. Only **37 files are currently tracked**, so most of the implementation
is still untracked. This is the largest release-process risk: a commit that
stages only tracked modifications would omit the frontend, workflow, demo,
challengers, evaluation package, and most tests.

No destructive Git operation was run. `.env` is not tracked. `frontend/dist`
and `frontend/node_modules` are ignored.

## 3. Verification results

### 3.1 Automated checks

```text
Python full suite:
  PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    python3 -m pytest -p no:cacheprovider -o addopts="" -q
  -> 1367 passed in 5.75s

Frontend:
  npm run typecheck  -> passed
  npm run build      -> passed (Vite 6.4.6, 459 modules)

Targeted Python checks on changed demo files:
  ruff check          -> passed
  ruff format --check -> passed
  mypy                -> passed
```

Phase 6.1 baseline was 1355 tests; Phase 7 added 12 tests, for 1367 total.

### 3.2 Repo-wide lint and type debt

These are **not** clean and are reported honestly:

- `ruff check src tests` -> **144 findings** (92 `E501`, 18 `I001`, 11 `F401`,
  plus a few `UP`/other findings).
- `ruff format --check src tests` -> **45 files would be reformatted**.
- `mypy --ignore-missing-imports src/neuroroute` -> findings in domain,
  challengers, evaluation, providers, and execution modules.

These are pre-existing across earlier phases, not introduced by Phase 8. There is
no `.github/` CI workflow in the repository. The targeted release gate for the
changed demo files passes; a repo-wide CI claim would not. This is release debt
and should be fixed before claiming a clean lint/type gate.

### 3.3 Scenario matrix

Both modes returned HTTP 200. Final actions matched the coordinator reference.

| Scenario | Coordinator | LangGraph | Nodes (LangGraph) | Verdict |
| --- | --- | --- | --- | --- |
| `math_correct` | accept | accept | `initial → decision → challenge → finalize` (4) | `verified` |
| `math_incorrect` | abstain | abstain | 4 | `contradicted` |
| `math_inconclusive` | abstain | abstain | 4 | `inconclusive` |
| `code_unavailable` | abstain | abstain | `initial → decision → finalize` (3) | no challenge |

Reasons matched: `accept_non_authoritative_checker_pass`,
`abstain_contradicted_by_challenge`, `abstain_baseline_fallback`, and
`abstain_no_challenge`. Coordinator runs returned `trace: []` and `node_sequence:
[]`; the dashboard showed “This run has no graph trace” and offered a LangGraph
rerun instead of synthesizing nodes.

### 3.4 Honesty checks

Live payload for `math_correct`:

```text
mode                         deterministic_scripted_mock
mock_inference               true
real_model_inference         false
gemini_called                false
candidate_code_executed      false
billing_enabled              false
final.proof                  false
final.verification_authoritative false
final.correctness_claim      null
evidence.authoritative       false
evidence.score_type          verifier_score
cost.provenance              configured mock fixture; not real provider billing
latency.provenance           configured mock fixture; not measured network latency
budget.provenance            mock fixture accounting; not real billing
TRUSTED_CHECKERS size        0
```

The browser showed the non-authoritative checker banner, the fixture caveat, the
node-wall-clock note, and the mock-billing note. No model accuracy, billing,
latency, or checker authority is claimed as real.

### 3.5 Browser verification

All seven views were opened against the production build:

- Overview
- Execution Graph
- Scenario Lab
- Decision Inspector
- Budget Monitor
- Evaluation
- Evidence Trace

No console errors were reported. The Execution Graph rendered four real nodes for
a math run and three for `code_unavailable`; the coordinator run showed an empty
trace state. The Evaluation page showed deterministic-fixture caveats and no
fabricated confidence interval.

## 4. Remaining blockers and release risks

1. **No license selected.** `pyproject.toml` and `README.md` still say `TBD`.
   Choose a license before a public submission.
2. **Most work is uncommitted and untracked.** A submission commit must stage the
   full implementation, not only the 13 modified tracked files.
3. **Repo-wide ruff/mypy are not clean.** There is no CI workflow enforcing them.
   Either fix the debt or state clearly that the gate is targeted.
4. **Evaluation artifacts are gitignored.** A fresh clone shows the explicit
   empty state until a Phase 4 run is generated locally. This is honest and
   handled, but the submission should not imply the charts are always present.
5. **No screenshots are committed.** The README gives capture instructions; it
   does not fabricate images.
6. **No browser automation tests.** Verification is manual plus TypeScript,
   production build, and backend tests.
7. **Frontend bundle is not code-split.** The ~606 kB JavaScript chunk triggers a
   Vite warning.
8. **Local demo only.** No auth, TLS, rate limiting, persistence, or production
   hardening.
9. **All inference/cost/latency remain deterministic mock fixtures.** No live
   Gemini/API call was made, billing is disabled, STRONG inference remains
   unverified, and code execution remains unavailable.

## 5. Recommended submission checklist

### Must do before submitting

- [ ] Choose and add a license; update `pyproject.toml` and `README.md`.
- [ ] Review `git status` and stage the **entire** implementation:
      `frontend/`, `src/neuroroute/{workflow,demo,evaluation,challengers}/`,
      new controller/execution/provider files, `tests/`, `docs/`, `examples/`,
      `.env.example`, `pyproject.toml`, `AGENTS.md`, and `README.md`.
- [ ] Confirm `.env`, `frontend/node_modules/`, `frontend/dist/`, and
      `artifacts/` are not staged.
- [ ] Run the full Python suite and frontend typecheck/build from a clean
      checkout or worktree.
- [ ] Start from the documented commands and run all four scenarios in both
      modes.
- [ ] Verify `/api/health`, `/api/evaluation`, SPA routing, asset 404s, and the
      legacy static fallback.
- [ ] Re-read the README for any claim that sounds like a real-model benchmark,
      billing result, latency measurement, or authoritative checker.
- [ ] Capture real screenshots if the submission requires them; do not edit
      values or remove caveats.
- [ ] Commit with an imperative message and push only after review.
- [ ] Prepare the 3–5 minute demo and the offline backup path in
      `docs/DEMO_SCRIPT.md`.

### Recommended, not blocking

- [ ] Fix repo-wide `ruff`/`mypy` debt and add a CI workflow.
- [ ] Add code splitting or a manual chunk for Recharts.
- [ ] Add browser automation for the seven views.
- [ ] Add a small, documented script to regenerate the Phase 4 fixture artifacts.
- [ ] Persist dashboard run history if a longer demo is planned.

## 6. Final state

- README accurately describes the implemented project and no longer says
  LangGraph/React are unused.
- The demo script is ready for a 3–5 minute presentation.
- The full Python suite passes: **1367 passed**.
- Frontend typecheck and production build pass.
- All four scenarios pass in both orchestration modes.
- React production hosting, SPA fallback, API health, evaluation artifacts, and
  the missing-artifact empty state are verified.
- No secrets were printed, and no live provider call, billing, or candidate-code
  execution occurred.
- The work remains uncommitted for maintainer review, as required.
