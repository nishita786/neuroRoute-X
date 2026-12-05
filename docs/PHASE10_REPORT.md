# Phase 10 report — authoritative verification and Gemini evaluation

**Status:** implemented and verified **offline only**. **No live Gemini API
request was made**, no billing was enabled, no paid request was initiated, and
**no real Gemini benchmark results are claimed**. No new dependencies were
added. No Git commit/push/destructive operation was performed.

**Scope:** (A) trusted exact-arithmetic verification with explicit trust levels
and provenance, integrated only through explicit projector configuration;
(B) real-provider evaluation strategies over identical benchmark cases;
(C) a wider versioned arithmetic benchmark; (D) dashboard labels separating
real-provider artifacts from mock fixtures and authoritative from
non-authoritative evidence; (E) Phase 9 constraints preserved (mock default,
pinned BASE Gemini, zero-USD policy, no retries/fallback/code execution).

## 1. Audit summary

Already present and reused:

- `challengers/arithmetic.py`: AST-allowlisted exact `Fraction` evaluation
  (no `eval`/`exec`, bounded size/depth/exponent).
- `challengers/extraction.py`: strict candidate extraction (last `Answer:`
  label, `\\boxed{...}`, or a single bare expression; distinct candidates are
  ambiguous).
- `challengers/math.py` + `benchmarks.py`: registry lookup by normalized query
  with exact expected `Fraction`s; unsupported query/answer ⇒ `INCONCLUSIVE`.
- `challengers/registry.py`: registry-owned `EvidenceProjector`.
- Phase 4 evaluation: versioned `EvalCase` datasets with independent gold
  answers, independent graders, paired runner, bootstrap metrics, manifests.

Gaps closed in Phase 10:

- `TRUSTED_CHECKERS` was empty everywhere and `post_challenge`/`episode`
  contracts hard-rejected authoritative evidence, so no PASS could ever be
  authoritative.
- Evaluation strategy results lacked tokens, provider-failure detail,
  estimate-vs-measured separation, verification outcome/provenance, and
  budget-reconciliation fields; `provider_id` was always `None`.
- The benchmark fixtures had 3 cases per split.
- The dashboard Evaluation page always described artifacts as fixtures.

## 2. Part A — authoritative verification (genuinely implemented, opt-in)

Authoritative verification **is genuinely implemented for the exact arithmetic
domain**, with an explicit opt-in profile so Phase 9 demo semantics are
preserved:

- `CheckerTrustLevel` (`untrusted` | `trusted_exact`) is recorded on
  `ChallengeOffer`/`ChallengeOfferStatus` and in projected evidence detail
  (`checker_trust_level`, `verification_authoritative`).
- `TRUSTED_CHECKERS` (default projector set) remains empty. The new
  `TRUSTED_EXACT_CHECKERS` set (`math_benchmark`, `exact_expected_benchmark`)
  is used only via `trusted_evidence_projector()` / `project_trusted_evidence()`.
- Authority is still decided **only** by the projector. `ChallengeResult` has
  no authority field a checker could claim for itself.
- Only a PASS/FAIL verdict from a trusted-exact checker is authoritative.
  `INCONCLUSIVE` (unsupported query/answer, ambiguous, malformed, undefined
  expected) and `UNAVAILABLE` (checker/runner did not run, code execution not
  enabled) are never promoted.
- `controller/post_challenge.py` now distinguishes
  `accept_authoritative_checker_pass` / `abstain_authoritatively_contradicted`
  from the non-authoritative reasons, sets
  `verification_authoritative=True` only for authoritative PASS/FAIL, and
  keeps `proof=False` and `correctness_claim=None` unconditionally.
  `execution/episode.py` mirrors the new reasons and provenance. Actions are
  unchanged: PASS accepts, FAIL abstains, no-verdict falls back to baseline.
- `default_registry(trusted_exact_math=True)` records the math offer at
  `trusted_exact` trust level; it takes effect only together with a trusted
  projector on the `ChallengeExecutor`. The demo construction
  (`default_registry()` + default projector) is byte-for-byte the Phase 9
  behavior: `math_correct` still accepts as
  `accept_non_authoritative_checker_pass`.
- Code verification remains `UNAVAILABLE` (`code_execution_not_enabled`); no
  untrusted candidate code is executed anywhere.
- Agreement between two LLMs is never a trusted checker, and heuristic scores
  remain explicitly uncalibrated (never labelled probabilities).

Supported domain: single exact arithmetic expressions over integers/decimals
with `+ - * / // % **`, parentheses and unary signs, compared exactly as
`Fraction`s. General symbolic mathematics is out of domain ⇒ `INCONCLUSIVE`.

## 3. Part B — Gemini evaluation framework (offline-verified)

`evaluation/strategies.py` now records, per case: provider/model identity,
dataset version (via manifest) and case id, input/output tokens, configured
estimate vs measured cost/latency (never fabricated; unknown stays `None`),
verification status/authoritative flag/trust level/checker provenance,
challenge count, budget reconciliation/open reservations, provider failure
code/kind, and an `incomplete` flag.

New/reinforced strategies (all take injected orchestrators/coordinators, so
they run unchanged with a fake Gemini client offline or a real adapter in a
separately approved live run):

1. `provider_initial_no_challenge_v1` — one initial provider call, no challenge.
2. `provider_fixed_trusted_verification_v1` — initial answer + fixed trusted
   exact verification against the case's independent expected answer
   (PASS accepts; FAIL/INCONCLUSIVE/UNAVAILABLE abstains).
3. `provider_adaptive_challenge_v1` — adaptive coordinator over an injected
   provider; executor projector configurable to trusted-exact.
4. Existing mock baselines (`always_cheap`, `confidence_threshold`,
   `neuroroute_adaptive_challenge_v1`) remain unchanged in behavior.

`build_provider_evaluation_strategies()` wires 1–3 around injected components;
it imports no provider SDK and makes no call. The runner grades independently
(never from verifier verdicts), pairs each strategy against a named
counterfactual, and summarizes **per strategy** — mock and provider aggregates
are never combined. Reports state this explicitly.

## 4. Part C — benchmark

New fixture `tests/fixtures/evaluation/math_eval_v2_dev.json`
(`math_eval_phase10` v2, split `dev`, 24 cases): supported fractions (incl.
reduction/addition), decimals, negatives, parentheses/precedence, exponents,
floor-division/modulo, large integers; plus ambiguous unknown, undefined
division by zero, and unsupported function/non-integer-exponent/reasoning
cases. Gold answers are independent expected values stored in the dataset and
never included in provider prompts (verified by test). Metrics already include
accuracy over graded answers only, graded/cost/latency coverage, abstention,
intervention precision and harmful-intervention rate (paired counterfactual),
p50/p95 latency, cost per query and per correct answer, bootstrap CIs where
the graded sample supports them (suppressed below 10 graded), plus new
verification counts/coverage/authoritative rates. No superiority claim is made.

## 5. Part D — dashboard

- Evaluation page: labelled “real provider artifact” only when the artifact's
  own evidence sources include a Gemini provider source; otherwise it keeps
  the deterministic-fixture labelling. Cost chart distinguishes measured
  provider cost (real artifacts) from configured fixture cost; the strategy
  table gained a verification (authoritative pass/fail) column.
- Evidence/Decision pages: authoritative PASS is banner-labelled as a trusted
  exact verdict within its supported domain, still with `proof=false`;
  non-authoritative PASS retains its critical banner. Checker trust level is
  exposed by the API (`trust_level` on checker status).
- Scenario Lab/Budget views from Phase 9 already separate mock vs Gemini
  inference and measured vs configured amounts; unchanged here.

The dashboard still only reads existing artifacts; it invents no evaluation
data. There are no real Gemini evaluation artifacts yet.

## 6. Files changed

- `AGENTS.md` (Phase 10 gate)
- `README.md`
- `docs/PHASE10_REPORT.md` (new)
- `src/neuroroute/challengers/registry.py`
- `src/neuroroute/challengers/__init__.py`
- `src/neuroroute/controller/post_challenge.py`
- `src/neuroroute/execution/episode.py`
- `src/neuroroute/demo/service.py` (checker `trust_level` serialization)
- `src/neuroroute/evaluation/strategies.py`
- `src/neuroroute/evaluation/metrics.py`
- `src/neuroroute/evaluation/runner.py`
- `src/neuroroute/evaluation/report.py`
- `tests/fixtures/evaluation/math_eval_v2_dev.json` (new)
- `tests/unit/test_phase10_trusted_verification.py` (new)
- `tests/unit/test_phase10_evaluation.py` (new)
- `tests/unit/test_post_challenge.py` (authoritative-evidence expectations updated)
- `frontend/src/api/types.ts`
- `frontend/src/lib/evaluation.ts`
- `frontend/src/pages/Evaluation.tsx`
- `frontend/src/pages/EvidenceTrace.tsx`
- `frontend/src/pages/DecisionInspector.tsx`

`frontend/dist/` was rebuilt locally (gitignored build output).

Unchanged by design: adaptive controller utilities, budget ledger, LangGraph
workflow semantics, Gemini adapter/demo provider selection, mock scenarios.

## 7. Verification performed (offline only)

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q tests
# 1422 passed

python3 -m ruff check <core changed files + new tests>   # pass (autofixed imports)
python3 -m ruff format <changed files>                   # clean
python3 -m mypy src/neuroroute/demo src/neuroroute/providers/gemini.py \
  src/neuroroute/controller/post_challenge.py \
  src/neuroroute/execution/episode.py \
  src/neuroroute/challengers/registry.py                 # pass (9 files)

cd frontend && npm run typecheck && npm run build        # pass (chunk-size warning only)
```

Notes on pre-existing debt, not introduced here: repo-wide
`ruff check src tests` still reports many pre-existing `E501` long lines in
the older evaluation/report/runner code, and a broad `mypy` over
`evaluation/`+`challengers/` still reports pre-existing errors in untouched
modules. The changed core/demo scope above is clean.

Mock-preservation and Gemini-selection checks (offline):

- Mock default: `math_correct` → `deterministic_scripted_mock`, accept,
  `accept_non_authoritative_checker_pass`, `verification_authoritative=false`.
- Gemini selection with an injected fake client: `gemini_live`,
  `gemini-3.1-flash-lite`, `call_attempted=true`, `real_model_inference=true`.
- The local demo server was restarted on the Phase 10 code at
  <http://127.0.0.1:8000/> (mock default; `/api/health` OK; checker
  `trust_level` present). No Gemini run was executed against it.

## 8. Remaining limitations / unverified

- **No live Gemini evaluation has been performed.** Provider strategies are
  verified with fake clients only; token/latency/cost behavior against the
  real adapter in evaluation runs is unmeasured until a separately approved
  live run writes real artifacts.
- `MathChallenger`'s registry lookup still covers its original six cases;
  wider benchmark cases are verified by the fixed expected-answer checker in
  evaluation, not by demo-registry lookup.
- Authoritative scope is exact arithmetic only — no symbolic algebra, word
  problems beyond the stated expression, code execution, or LLM-judge proof.
- The fixed-verification strategy trusts the dataset's gold answer as the
  independent expected value (correct for benchmark evaluation; a deployment
  verifier must source expected values independently of the model *and* the
  prompt).
- Calibration, repair, escalation, multi-challenge episodes, and learned
  policies remain unwired. Adaptive priors remain uncalibrated heuristics and
  the controller reports `controller_degraded=true` accordingly.

**Bottom line:** authoritative verification is genuinely implemented for
deterministic exact arithmetic (opt-in trusted-exact projector; default demo
unchanged), and the evaluation framework can now run Gemini strategies
reproducibly — but every provider result so far comes from fake clients. Do
not report real Gemini accuracy/cost/latency until a separately approved live
evaluation has produced artifacts.
