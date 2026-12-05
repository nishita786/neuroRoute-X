# NeuroRoute-X — 3–5 minute demo script

**Goal:** show a working challenge-first, budget-constrained inference controller
with a real four-node LangGraph workflow and a React control room, without
overclaiming what the deterministic fixtures prove.

**Before you start**

```bash
# terminal 1 — production build + backend
cd frontend && npm ci && npm run build && cd ..
PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration langgraph
```

Open <http://127.0.0.1:8000/> at a desktop width (1440×900 recommended). Keep the
“deterministic mock” badge visible. Do not edit values or hide caveats.

The script below uses mock inference. An optional Gemini segment appears after
the live scenarios; enable it only if the `gemini` extra is installed and
`GEMINI_API_KEY` is present in the environment or a local `.env`. The default
run needs neither.

---

## 0:00–0:30 — Problem

**Say:**

> A fluent answer can still be wrong, and “I’m 90% sure” is usually an
> uncalibrated heuristic, not a probability. The usual choices are always trust
> the cheap model, always call the strongest model, or always run verification.
> All three ignore whether the next unit of compute is worth its cost and
> latency. NeuroRoute-X makes that a per-request budgeted decision.

**Show:** Overview page. Point at the session posture, the latest ledger, and the
mock-fixture label.

---

## 0:30–1:15 — Innovation

**Say:**

> The controller chooses one of three actions: accept, challenge once, or
> abstain. A challenge only runs when its expected value is positive and its
> estimate fits the remaining budget. After a challenge, a separate policy maps
> PASS, FAIL, or INCONCLUSIVE to a final action. A checker PASS is evidence, not
> proof: the trusted-checker registry is empty, so it is explicitly
> non-authoritative.

**Show:** Decision Inspector after a run. Point at:

- chosen action and terminal reason;
- candidate utilities and feasibility;
- `controller_degraded` / uncalibrated priors;
- the non-authoritative checker banner.

---

## 1:15–2:00 — Architecture

**Say:**

> The core is a stdlib-only Python decision engine: budget ledger, execution
> orchestrator, adaptive controller, challenge executor, and post-challenge
> policy. LangGraph is an optional orchestrator, not the brain. It compiles four
> nodes — initial, decision, challenge, finalize — with conditional routing and
> no loop, checkpointer, retry, or second challenge. The graph calls the same
> coordinator stages, so the result is auditable and parity-tested. The React
> dashboard is served by the same Python process.

**Show:** Execution Graph page. Trace the highlighted path and note that node
durations are wall-clock around graph nodes, not inference latency.

---

## 2:00–3:30 — Live scenarios

Run these from **Scenario Lab**, keeping the orchestration selector on
`langgraph`.

1. **Correct math** — `math_correct`
   - Expected: 4 nodes, challenge PASS, final **accept**, reason
     `accept_non_authoritative_checker_pass`.
   - Say: “The checker agrees, but this is still non-authoritative evidence.”

2. **Incorrect math** — `math_incorrect`
   - Expected: 4 nodes, challenge FAIL, final **abstain**, reason
     `abstain_contradicted_by_challenge`.
   - Say: “A contradicted answer is withheld instead of returned.”

3. **Inconclusive math** — `math_inconclusive`
   - Expected: 4 nodes, challenge INCONCLUSIVE, baseline fallback **abstain**.
   - Say: “No verdict is not a pass; the system falls back to its baseline.”

4. **Code checker unavailable** — `code_unavailable`
   - Expected: 3 nodes (`initial → decision → finalize`), no challenge,
     `code_execution_not_enabled`.
   - Say: “The code challenger is registered for audit but cannot execute code.
     Nothing is run, imported, or evaluated.”

Then show **coordinator mode** for one scenario:

- Select `coordinator`, rerun `math_correct`.
- Expected: same final action, but `trace: []` because no graph nodes ran.
- Say: “The dashboard does not synthesize a graph for coordinator runs. Switch
  back to LangGraph to see the real trace.”

If time is tight, run only `math_correct` and `code_unavailable`, then mention
the other two outcomes.

### Optional 60-second Gemini run (Phase 9)

Only do this if the **Inference provider** control shows Gemini as enabled.

1. In Scenario Lab, select **Gemini** under **Inference provider**.
2. Run `math_correct`.
3. Point out that the scenario expected-outcome column now reads
   **mock-only**, and that the initial stage reports the provider as `gemini`
   with `gemini-3.1-flash-lite`, measured tokens, and a `0.0` USD cost under the
   configured free-tier zero-price policy.
4. Say: “One initial Gemini call, no retry, no fallback to mock. A failure would
   abstain with the provider failure code rather than show scripted text. Repair
   and escalation are still unwired, billing is disabled, and the challenge
   stage remains a local checker fixture.”
5. Switch back to **Mock** before continuing.

Do not present Gemini output as a benchmark result, and do not grade it against
the scripted answers.

---

## 3:30–4:15 — Evaluation

**Show:** Evaluation page.

**Say:**

> These charts read existing Phase 4 artifact summaries verbatim. They are
> deterministic fixtures, not real-model measurements. Each split has three
> cases, so confidence intervals are suppressed and no superiority claim is
> made. Accuracy is over graded answers only, and coverage is shown next to it.
> If the artifact directory is missing, the page shows an explicit empty state
> rather than inventing numbers.

Point at the fixture badge, the N/graded counts, and the caveats panel. Do not
present the fixture accuracy as a benchmark win.

---

## 4:15–5:00 — Limitations and future work

**Say:**

> This is a hackathon research prototype. The default inference, cost, and
> latency are deterministic mock fixtures. Gemini is opt-in: at most one initial
> call to a pinned BASE model under a zero-USD free-tier policy, with billing
> disabled, no retry, and no fallback. Code execution is unavailable. The
> controller uses uncalibrated heuristic priors. Only one challenge is supported;
> there is no repair, escalation, second challenge, or learned policy yet. The
> evaluation is tiny and the server is a local demo, not a production service.

> Next: real-model BASE/STRONG comparisons with spend caps, larger deduplicated
> splits with independent graders, calibrated probabilities validated with
> reliability diagrams and ECE, and an isolated no-network code runner. Then
> repair, escalation, and multi-challenge episodes with harmful-intervention
> accounting.

**Close:**

> The contribution is the integration: a budget-aware challenge decision, an
> auditable single-challenge episode, and the same semantics exposed through
> both a reference coordinator and a real LangGraph workflow. The numbers shown
> today validate the harness and the accounting — not model superiority.

---

## Optional 30-second backup path

If the live server fails during the demo:

1. Show the committed phase reports and this script.
2. State clearly that the live demo is unavailable rather than showing stale or
   edited output.
3. Run the offline verification commands:

   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
     python3 -m pytest -p no:cacheprovider -o addopts="" -q
   cd frontend && npm run typecheck && npm run build
   ```

## Recording checklist

- [ ] Production build present and server started with `--orchestration langgraph`.
- [ ] `/api/health` shows `frontend.serving: "react"` and the intended mode.
- [ ] “deterministic mock” badge and fixture caveats visible.
- [ ] At least one LangGraph trace and one coordinator empty-trace comparison.
- [ ] `code_unavailable` shows three nodes and `code_execution_not_enabled`.
- [ ] If Gemini is shown, the provider control was enabled, one initial call was
      made, scenario expectations read “mock-only”, and mock was restored after.
- [ ] No claim of real-model accuracy, billing, latency, or checker authority.
- [ ] No fabricated screenshots or edited values.
