# Phase 10.1 report — wire trusted-exact verification into the live demo

**Status:** implemented and verified offline. **No live Gemini API request was
made** during implementation or testing (Gemini-path tests use an injected
fake client; live-server verification used the mock scenario only). No billing,
no new dependencies, no `.env` changes, no Git operations.

## Problem

Phase 10 implemented the trusted-exact projector and used it from evaluation
strategies (`project_trusted_evidence()`), but the live demo execution path
always constructed `ChallengeExecutor()` with no projector argument, i.e. the
default empty `EvidenceProjector()`. Live dashboard runs therefore always
showed `checker_trust_level: untrusted` and `verification_authoritative: false`
for the math checker.

## Runtime path traced

```
main() CLI (--verification-profile / NEUROROUTE_VERIFICATION_PROFILE)
  -> DemoService(verification_profile=...)
     -> build_default_coordinator(verification_profile)
        -> ChallengeExecutor(projector=_projector_for_profile(profile))
        -> registry=_registry_for_profile(profile)
     -> (Gemini runs) _build_gemini_coordinator()
        -> ChallengeExecutor(projector=_projector_for_profile(profile))
        -> registry=_registry_for_profile(profile)
  -> AdaptiveEpisodeCoordinator -> ChallengeExecutor -> EvidenceProjector.project()
```

## Changes

Configuration (explicit, never hardcoded globally):

- New `VerificationProfile` (`untrusted` | `trusted_exact`) in
  `src/neuroroute/demo/service.py`, with `parse_verification_profile()`.
- Resolution order: constructor argument → injected/OS environment
  `NEUROROUTE_VERIFICATION_PROFILE` → default `untrusted`. CLI equivalent:
  `--verification-profile {untrusted,trusted_exact}` in
  `src/neuroroute/demo/app.py` (startup banner prints the active profile).
- `untrusted` (default) is byte-for-byte Phase 9 behavior: default
  `EvidenceProjector()`, `default_registry()`, non-authoritative evidence.
- `trusted_exact` wires `trusted_evidence_projector()` and
  `default_registry(trusted_exact_math=True)` into **both** the mock
  coordinator builder and the per-run Gemini coordinator builder.
- For an injected custom coordinator with no explicit profile, the reported
  profile is derived from its executor projector (trusted-exact set ⇒
  `trusted_exact`), so the API cannot mislabel it.

Exposure:

- `DemoService.verification_profile` property.
- `verification_profile` on `GET /api/health`, `GET /api/scenarios`, every
  `POST /api/run` payload (top-level and inside the `provider` block), and
  per-checker `trust_level` already present on checker status objects.
- Dashboard: shell badge (`trusted exact verification` vs
  `untrusted verification (default)`) and a Scenario Lab
  “Verification profile” session row; frontend types updated
  (`HealthResponse`, `CatalogResponse`, `RunPayload`, `ProviderSummary`).
- Limitations copy is profile-aware in trusted mode (authoritative exact
  verdict wording); the default untrusted copy is unchanged.

Invariants preserved (tested): unsupported/ambiguous/malformed/undefined
remain `INCONCLUSIVE` and are never promoted (`verification_authoritative`
stays false on inconclusive evidence even under `trusted_exact`); code checker
remains unavailable with nothing executed (`candidate_code_executed=false`);
`proof=false` and `correctness_claim=null` in all profiles; authority only for
`TRUSTED_EXACT_CHECKERS` identifiers (`math_benchmark`,
`exact_expected_benchmark`) inside the exact-arithmetic domain; no Gemini→mock
fallback (unchanged Phase 9 path).

## Files changed

- `src/neuroroute/demo/service.py`
- `src/neuroroute/demo/app.py`
- `frontend/src/api/types.ts`
- `frontend/src/components/AppShell.tsx`
- `frontend/src/pages/ScenarioLab.tsx`
- `tests/unit/test_phase10_1_demo_verification.py` (new, 13 tests)
- `README.md`
- `docs/PHASE10_1_REPORT.md` (new)

(`frontend/dist/` rebuilt locally; gitignored build output.)

## Tests

New `test_phase10_1_demo_verification.py` exercises both profiles through the
actual `DemoService` execution path (and HTTP layer), not only projector units:

- default profile: `math_correct` accepts as
  `accept_non_authoritative_checker_pass`, evidence `authoritative=false`,
  `checker_trust_level=untrusted`.
- `trusted_exact`: `math_correct` → `accept_authoritative_checker_pass`,
  evidence authoritative with `checker_trust_level=trusted_exact`,
  `verification_authoritative=true`, `proof=false`,
  `correctness_claim=null`; `math_incorrect` →
  `abstain_authoritatively_contradicted`; `math_inconclusive` stays
  inconclusive/non-authoritative; `code_unavailable` executes nothing.
- configuration via constructor, injected env mapping, and process env;
  invalid values fail loudly.
- fake-Gemini runs under both profiles keep Phase 9 provider semantics
  (one fake call, measured usage, no fallback).
- `/api/health`, `/api/scenarios`, and `/api/run` expose the active profile;
  catalog math checker is `trusted_exact`, code checker stays `untrusted`.

Results:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q tests
# 1435 passed

python3 -m ruff check src/neuroroute/demo/service.py src/neuroroute/demo/app.py \
  tests/unit/test_phase10_1_demo_verification.py   # pass
python3 -m mypy src/neuroroute/demo src/neuroroute/providers/gemini.py \
  src/neuroroute/controller/post_challenge.py \
  src/neuroroute/execution/episode.py \
  src/neuroroute/challengers/registry.py           # pass (9 files)

cd frontend && npm run typecheck && npm run build  # pass (chunk-size warning only)
```

Live-server smoke (mock scenario only, no Gemini run): the demo was restarted
explicitly with `--verification-profile trusted_exact` (provider still mock
default). `GET /api/health` reports `"verification_profile": "trusted_exact"`,
and `POST /api/run {"scenario_id":"math_correct"}` returns evidence
`authoritative=true`, `checker_trust_level="trusted_exact"`,
`final.reason="accept_authoritative_checker_pass"`,
`final.verification_authoritative=true`, `final.proof=false`,
`gemini_called=false`.

## How to run

```bash
# default (unchanged Phase 9 behavior)
PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration langgraph

# trusted-exact live demo path (mock provider unless Gemini is selected per run)
PYTHONPATH=src python3 -m neuroroute.demo.app \
  --orchestration langgraph --provider mock --verification-profile trusted_exact
# or: NEUROROUTE_VERIFICATION_PROFILE=trusted_exact ... (CLI wins by being explicit)
```

Then open <http://127.0.0.1:8000/>, run **Correct math** in Scenario Lab, and
inspect Evidence Trace / Decision Inspector: the math evidence now shows
`checker_trust_level: trusted_exact` and `verification_authoritative: true`,
with `proof: false` retained.

## Remaining limitations

- The profile is service-level configuration (env/CLI/constructor), not a
  per-request dashboard toggle; changing it requires restarting the demo
  process. This matches the existing provider/orchestration configuration
  mechanisms (provider selection *is* per-request).
- Trusted authority remains exact-arithmetic only (demo `MathChallenger`
  registry cases). Queries outside the registry stay `INCONCLUSIVE` even in
  trusted mode; code remains `UNAVAILABLE`.
- The static scenario catalog text (“non-authoritative evidence” in the
  `math_correct` expected-outcome string) describes the default profile; the
  authoritative facts are the per-run `verification_profile`, evidence
  `detail`, and final reason fields.
- No live Gemini evaluation was run; Gemini + trusted-exact was verified with
  a fake client only.
