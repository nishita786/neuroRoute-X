# Experiment Plan

**Status:** Proposal. No experiment has been executed. No numbers in this
document are results.

The plan is written to be **pre-registered**: primary metrics, baselines, and
falsification margins are fixed here before evaluation data is inspected. Any
post-hoc change is recorded as such in the run report.

---

## 1. Principles

1. **One primary endpoint per experiment.** Everything else is secondary and
   reported with the same CIs, but cannot be used to rescue a failed primary.
2. **Held-out evaluation only.** `eval` items are touched once per experiment
   configuration. Model selection and threshold tuning use `dev`/`exploration`.
3. **Paired comparisons.** Every system runs on the *same items* so differences
   are measured item-by-item, not across different samples.
4. **Report uncertainty.** Bootstrap CIs for all headline metrics; McNemar for
   paired binary outcomes; effective sample size for off-policy estimates.
5. **Cost is part of the result.** A system that is 2 points more accurate for
   10× the cost is reported as such, not as a win.
6. **Negative results are results.** The report template has a mandatory
   "what did not work" section.

---

## 2. Task domains and datasets

Three domains, chosen because they have *objective or auditable* graders.
Scope is deliberately narrow; generalization is not claimed.

| Domain | Candidate dataset | Size used | Grader (label strength) |
| --- | --- | --- | --- |
| Math word problems | GSM8K (test split) | 300–500 items | Numeric match + symbolic equivalence — `GOLD` |
| Code generation | HumanEval (164) + MBPP subset | ~250 items | Unit tests in sandbox — `GOLD` |
| Factual QA | Natural Questions / TriviaQA (short answers) | 300–500 items | Normalized exact match / alias set — `GOLD` for EM, `SILVER` for judge-only cases |

Notes:

- Dataset sizes listed are targets, not measured facts; availability and
  licensing must be checked (D2, D17).
- MATH (harder, symbolic) is an optional stretch domain if GSM8K saturates.
- Every item gets a stable `item_id`; splits are computed once and stored as a
  hashed JSON manifest in `data/processed/splits/`.
- Deduplication: normalized-text equality plus embedding cosine similarity
  above a documented threshold; near-duplicates are removed before splitting.

### 2.1 Splits

| Split | Purpose | Target share |
| --- | --- | --- |
| `dev` | Prompt development, challenger debugging, threshold exploration | 25% |
| `exploration` | Randomized intervention data for training success model / policy | 45% |
| `eval` | Final comparison, touched once per configuration | 30% |

Splits are stratified by domain and by base-model correctness (where known from
`dev` runs), so `eval` is not accidentally all-easy or all-hard items.

---

## 3. System variants (baselines and ablations)

All variants share the same base model, prompts, datasets, and cost accounting.

| ID | Variant | Description | What it tests |
| --- | --- | --- | --- |
| **B0** | Single cheap call | Return `y₀` from the base model | Floor |
| **B1** | Always strong | Always call the strong model | Cost/latency ceiling, accuracy ceiling |
| **B2** | Fixed self-consistency | k samples from base, majority/plurality vote | Standard cheap ensemble baseline |
| **B3** | Confidence threshold | Escalate when verbalized confidence or token logprob below a threshold tuned on `dev` | The most common practical heuristic |
| **B4** | Always-run verifier | Run all applicable challengers, escalate on any FAIL | Fixed pipeline, cost-blind |
| **B5** | Static task rule | Task type → fixed action (e.g. code → execute tests, math → symbolic check) | Domain knowledge without prediction |
| **B6** | Random intervention | Randomly intervene with probability matched to the controller's intervention rate | Controls for "any intervention helps" |
| **B7** | Cost-blind gating | Best verifier signal, ignore cost/latency/harm | Isolates the value of the controller's utility model |
| **NRX-G** | Controller, greedy | Expected-utility gating, calibrated `p̂`, no exploration at serve time | Main system, deterministic |
| **NRX-B** | Controller, bandit | LinUCB/Thompson policy trained on exploration data | RQ3 |
| **ORACLE** | Ground-truth gate | Intervene only when it would actually fix a wrong answer; never harm | Upper bound on intervention benefit |

`B6` matters: if random intervention performs as well as the controller, the
controller is not adding decision value. `B7` matters: if cost-blind gating
matches NRX-G, the utility model is decorative.

---

## 4. Metrics

### 4.1 Primary

**Reliability at matched cost**: accuracy of returned answers as a function of
total spend, compared across systems at the same budget levels. Reported as a
curve, with the headline comparison at a pre-registered budget
`B*` (proposed: the spend of `B3` at its `dev`-tuned operating point, so the
comparison is "same money, better answers").

### 4.2 Secondary

| Metric | Definition | Why |
| --- | --- | --- |
| Accuracy | Fraction of returned answers that are correct | Raw quality |
| Coverage | Fraction of requests answered (not abstained) | Abstention trade-off |
| Risk @ coverage | Error rate among answered items at a fixed coverage | Selective prediction view |
| Cost per query | Mean total USD per request (all stages) | Efficiency |
| **Cost per correct answer** | Total spend ÷ number of correct answers | Penalizes spending on hard failures |
| Latency p50 / p95 | End-to-end wall clock including challenges | User experience |
| Intervention rate | Fraction of episodes where action ≠ accept | How often the system spends |
| **Intervention precision** | P(answer improved \| intervened) | Is intervention targeted? |
| **Harmful escalation rate** | P(`y₀` correct ∧ final wrong \| intervened) | The hidden cost of escalation |
| Net intervention gain | P(improved) − P(harmed) | Single-number intervention value |
| Abstention precision | P(abstained ∧ `y₀` would have been wrong) | Is abstention justified? |
| Budget adherence | Fraction of requests within declared budget (target 100%) | Engineering correctness |
| Calibration | Brier score, ECE, reliability diagram of `p̂` | Are probabilities real? |
| Policy value | Mean utility on `eval` | Single decision-theoretic number |
| Regret vs ORACLE | Utility(ORACLE) − Utility(system) | How far from ideal gating |

### 4.3 Signal diagnostics (per challenger)

| Metric | Definition |
| --- | --- |
| Detection AUROC | Ability to separate correct from incorrect `y₀` |
| Detection AUPRC | Same, under class imbalance |
| Conditional accuracy lift | Accuracy of items the challenger marks PASS vs FAIL |
| False-pass rate | Fraction of incorrect answers marked PASS (dangerous) |
| False-fail rate | Fraction of correct answers marked FAIL (wasteful) |
| Availability | Fraction of items where the challenger can run at all |
| Marginal cost | Mean USD + ms per invocation |
| Incremental value | AUROC gain over confidence-only, and over other challengers |

### 4.4 Utility definition used in reporting

```
U = V·1[correct] − W·1[wrong ∧ returned] − λ_usd·cost_usd − λ_ms·latency_ms
```

Two settings are always reported:

- **Accuracy-seeking:** `W/V = 1`, `λ` normalized so cost is a small tie-breaker.
- **Risk-averse:** `W/V = 3` (wrong answers penalized 3× a correct answer is
  rewarded).

Exact `λ` values live in `configs/experiments/*.yaml` and are logged per run.
Utility is a *design choice*; the accuracy and cost numbers are reported
independently so readers can re-weight.

---

## 5. Experiments

### E0 — Harness and accounting validation (no research claim)

**Purpose:** Prove the measurement apparatus works before trusting any result.

- Replay a fixed set of recorded provider responses; assert identical answers,
  costs, and decisions across two runs.
- Assert `estimated_usd` vs `actual_usd` reconciliation within tolerance on
  scripted token counts.
- Assert budget adherence = 100% on adversarial cases (zero budget, budget
  smaller than one call, budget exhausted mid-escalation).
- Assert `UNAVAILABLE` evidence is never encoded as a passing signal.
- Assert every decision row has a non-null propensity and policy version.

**Pass criteria:** all checks green. If E0 fails, no other experiment is
interpretable.

### E1 — Which challenges actually carry signal?

**Purpose:** RQ1. Cheap, high-information, run first.

**Design:** For each domain, take `dev` items. Generate `y₀` with the base
model. Run every applicable challenger. Compute detection AUROC/AUPRC for:
confidence-only, each challenger alone, each challenger incremental over
confidence, and all combined.

**Primary:** AUROC of the best challenge-augmented detector minus
confidence-only AUROC, with paired bootstrap CI.

**Minimum detectable effect:** +0.05 AUROC. If the CI upper bound is below
+0.05, H1 is not supported for that domain.

**Also report:** false-pass rate (the dangerous direction), availability,
marginal cost, and inter-challenger agreement.

**Known confound:** a symbolic math checker is nearly tautological on GSM8K.
That is expected; the result to report is *how much* it adds over confidence
and at what cost, not whether maths can be checked.

### E2 — Static baseline frontier

**Purpose:** Establish the comparison surface.

**Design:** Run B0, B1, B2, B3, B4, B5, B6 on `eval`. For B2 sweep k ∈ {1, 3, 5};
for B3 sweep the threshold on `dev` and report the tuned point plus the full
curve. Compute cost and latency per variant.

**Output:** cost–reliability curves per domain and pooled; per-domain tables.

**Primary:** the curve itself — no hypothesis test in E2. It defines `B*` for
later comparisons (fixed after this experiment, before E3's eval run).

### E3 — Predictive intervention model vs heuristics

**Purpose:** RQ2. Does estimating the effect of an intervention beat gating on
a raw signal?

**Design:**

1. Train the success model on `exploration` data (randomized actions) with
   grouped cross-validation by item.
2. Compare feature sets: confidence-only, + evidence, + cost/history.
3. Fit calibration with cross-fitting; report Brier/ECE.
4. Evaluate NRX-G on `eval` at `B*` against B3 (tuned), B5, B7.

**Primary:** accuracy difference at matched cost `B*`, paired by item, McNemar
+ bootstrap CI.

**Secondary:** intervention precision, harmful escalation rate, cost per
correct answer, calibration metrics.

**Ablations inside E3:** no calibration, `W/V` sweep, `τ_gain` sweep (reported
as a curve; the chosen τ must be selected on `dev`).

### E4 — Learning to route (policy)

**Purpose:** RQ3.

**Design:**

1. **Exploration collection:** on `exploration` items, run the
   `epsilon_uniform` logging policy (proposed ε = 0.25, see D5), recording
   propensities for every action. This is the only unbiased source of
   counterfactual outcomes.
2. **Train** LinUCB (per-action linear models with UCB exploration) and a
   logistic Thompson-sampling alternative on the logged data.
3. **Evaluate offline** on `eval` with:
   - Direct method (model-based value estimate),
   - Inverse propensity scoring (IPS),
   - Doubly robust (DR) — primary estimator.
4. **Report** effective sample size, propensity distribution, and estimator
   disagreement. If ESS is below a documented threshold (e.g. < 100 effective
   samples), report "underpowered" and stop.

**Primary:** DR estimate of mean utility difference vs the best fixed baseline
from E2, with CI.

**Guardrail:** a positive DR estimate with low ESS is not evidence. Estimator
disagreement is reported, not averaged away.

**Interpretation limit:** offline policy evaluation assumes the logging policy
has support over the actions the new policy takes. Actions never explored
cannot be evaluated. This is stated explicitly in the report.

### E5 — Online confirmation (optional, budget-permitting)

**Purpose:** Check that offline estimates are not an artifact of the estimator.

**Design:** Small randomized A/B on a held-out slice: NRX-G vs best baseline,
matched budget, pre-registered N. Or, if API spend is unavailable, an
interleaved replay on newly generated items with the same protocol.

**Primary:** same as E3, with a smaller N and correspondingly wider CI.

**Rule:** if E5 contradicts E3, report both and investigate; do not drop E5.

### E6 — Ablations

| Ablation | Question |
| --- | --- |
| Remove each challenger | Which evidence is load-bearing? |
| Fixed probe set vs VOI-gated probes | Is probe selection worth its complexity? |
| No calibration | How much does calibration change decisions/utility? |
| Cost-blind gating (= B7) | Is the utility model doing work? |
| No hysteresis (`τ_gain = 0`) | Does churn hurt? |
| Repair vs escalate only | Which intervention type carries the gain? |
| `max_interventions` 1 vs 2 | Diminishing returns / compounding harm? |
| Remove history features | Does learned routing depend on accumulated stats? |

Each ablation is reported even if it shows no difference — that is evidence the
complexity is unnecessary.

### E7 — Robustness and sensitivity

- **Price perturbation:** ±50% on escalation price; does the policy flip?
- **Latency inflation:** +2× on verifier latency; does the frontier change?
- **Prompt paraphrase:** 3 paraphrases of the base prompt; report variance.
- **Provider swap:** run the same eval with a second model family (if
  available) to test whether conclusions are model-specific.
- **Seed variance:** 3 seeds for stochastic components; report spread.

**Purpose:** distinguish robust findings from artifacts of one configuration.
No primary hypothesis; results are reported as sensitivity bands.

### E8 — Error analysis

**Design:** Sample 50 intervened episodes (stratified by action and outcome).
Manually code: was the initial answer wrong? did the intervention fix it? did it
harm a correct answer? what failure mode (misparse, retrieval miss, judge
error, test harness gap, model regression)? Two coders if available; report
agreement.

**Output:** a taxonomy with counts, used to explain *why* the aggregate numbers
look the way they do. Not a substitute for the quantitative results.

**Rule:** examples shown in the demo/report must be labeled as illustrative and
accompanied by the sampling procedure.

---

## 6. Statistical analysis

- **Paired bootstrap** (10,000 resamples over items) for differences in
  accuracy, cost per correct answer, and utility. Report 95% percentile CIs.
- **McNemar's test** for paired binary correctness differences on the same
  items.
- **Multiplicity:** the primary comparison per experiment is a single test.
  Secondary comparisons use Holm–Bonferroni within each family; adjusted
  p-values are reported alongside raw ones.
- **Effect sizes with CIs** are reported before p-values. A p-value without an
  effect size is not reported as a finding.
- **Power:** before running E3/E4, simulate power using `dev` variance
  estimates. If the planned N cannot detect the pre-registered margin, either
  increase N (if budget allows) or downgrade the claim to "exploratory".
- **No peeking:** `eval` is run once per configuration. Configurations are
  fixed in `configs/experiments/` and hashed before the run.

### 6.1 Off-policy evaluation details

- Logging policy must randomize over *all feasible actions* with non-zero
  probability; otherwise IPS/DR are invalid.
- Propensities are stored per decision and validated to sum to 1 over the
  feasible set.
- Clipping: report both clipped and unclipped DR estimates; clipping threshold
  is pre-registered.
- Report the distribution of importance weights and ESS.
- Compare DM, IPS, and DR; if they disagree materially, the honest conclusion
  is "estimate unstable", not "pick the best-looking one".

---

## 7. Cost and compute plan

| Item | Approach |
| --- | --- |
| Price source | `configs/pricing.yaml`, captured `as_of`, cited source |
| Local model | Zero marginal USD; GPU-seconds recorded |
| API models | Opt-in, explicit spend cap per experiment, approval required |
| Sandbox | Local Docker; CPU-seconds recorded |
| Retrieval | Local index; embedding cost recorded |
| Run manifests | Config hash, git SHA, package versions, dataset hash, total spend |

**Rule:** every experiment config declares `max_spend_usd`. The runner aborts
when the cap is reached, and the partial run is reported as partial.

---

## 8. Execution order and dependencies

```
E0 harness
  └→ E1 signal diagnostics        (cheap; may kill the project early)
       └→ E2 baseline frontier    (defines B*)
            └→ E3 gating vs heuristics
                 ├→ E6 ablations
                 └→ E4 exploration + policy  (most expensive)
                      └→ E5 online confirmation (optional)
E7 sensitivity runs alongside E3/E4.
E8 error analysis after E3.
```

If E1 shows no challenge beats confidence-only on any domain, the honest pivot
is to report that and reframe the contribution around budgeted gating of
*escalation alone* (which does not require challengers to work).

---

## 9. Pre-registration block (fill before eval)

To be completed and committed **before** the first `eval` run:

```
primary_endpoint:      <metric> at budget B* = <value>
comparison:            NRX-G vs <baseline id>
margin_of_interest:    <absolute difference>
alpha:                 0.05 (two-sided)
n_eval_items:          <per domain / pooled>
random_seeds:          <list>
W/V settings:          [1, 3]
tau_gain:              <value selected on dev>
max_interventions:     <1 or 2>
bootstrap_resamples:   10000
```

The pre-registration file is committed with a timestamp and its hash is recorded
in every eval run manifest.

---

## 10. Reporting template

Every completed experiment writes `artifacts/runs/<run_id>/REPORT.md` with:

1. **Question** — the hypothesis under test.
2. **Configuration** — models, prompts, challengers, budgets, config hash, git
   SHA, seeds.
3. **Data** — datasets, sizes, split manifest hash, label strengths.
4. **Results** — table with N, point estimate, 95% CI, and the baseline
   comparison. Cost and latency included.
5. **Calibration** — Brier, ECE, reliability plot (if `p̂` is used).
6. **What did not work** — mandatory.
7. **Threats to validity** — specific to this run.
8. **Claims this run does and does not support** — explicit sentence-level
   list, so the README/slides cannot overreach.

---

## 11. Demo and write-up claims allowed

Only these forms are permitted, each filled from an artifact:

- "On <dataset split> (N=<n>), <system> achieved <metric> [95% CI], compared
  with <baseline> at <metric> [CI] at matched spend of <$>."
- "Challenge <X> detected incorrect initial answers with AUROC <value> [CI]
  versus <value> [CI] for verbalized confidence."
- "The controller intervened on <p>% of items; <q>% of interventions improved
  the answer and <r>% harmed a previously correct answer [CIs]."
- "We did not observe a statistically significant improvement in <setting>;
  see <artifact>."

Not permitted:

- "X% more reliable" without a baseline, N, and CI.
- "Calibrated confidence" without a calibration artifact.
- "State of the art" on any benchmark.
- Averages across domains presented as a single headline without per-domain
  results.
- Any comparison where the systems used different items, prompts, or budgets.

---

## 12. Timeline (72-hour hackathon, indicative)

| Block | Work | Exit criterion |
| --- | --- | --- |
| H0–6 | E0 harness, domain models, decision engine, fake provider tests | Unit tests green |
| H6–18 | Real provider + math/code challengers; E1 on `dev` | Signal table exists |
| H18–30 | Baselines B0–B6; E2 frontier | Curves + `B*` fixed |
| H30–42 | Exploration data collection; success model + calibration | E3 numbers with CIs |
| H42–54 | Policy training + OPE; E4/E6 | DR estimate + ESS |
| H54–66 | E8 error analysis, sensitivity, report | REPORT.md complete |
| H66–72 | Demo + write-up, claim audit | Every claim traceable |

If time is short, the order of sacrifice is: E5 → E4 → E7 → E6. **E1, E2, E3
and the report must ship.**

---

## 13. Risks specific to measurement

| Risk | Mitigation |
| --- | --- |
| Too few eval items to detect the effect | Pre-run power simulation; report CIs; downgrade claims |
| Exploration phase too expensive | Reduce action set; use fewer items; report underpowered |
| Judge labels unreliable | Prefer GOLD domains; human spot-check SILVER; report tiers separately |
| Baseline tuned unfairly (strawman) | Tune B3/B2 on `dev` with the same search budget as the controller |
| Controller tuned on eval by accident | Config hashed before run; eval touched once |
| Cost model wrong | Reconcile estimate vs actual; sensitivity analysis |
| Novelty overstated in write-up | Claim audit against §11 and RESEARCH_PROBLEM §5 |
