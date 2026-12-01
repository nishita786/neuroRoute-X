# Research Problem

**Project:** NeuroRoute-X — Challenge-First, Budget-Constrained AI Inference Controller
**Status:** Proposal. No experiments have been run. All claims below are hypotheses.

---

## 1. Motivation

Deploying an LLM for a task with a correctness requirement forces a choice
between three unsatisfactory defaults:

1. **Use one cheap model and hope.** Fast and cheap; error rate is whatever the
   model's error rate is, and errors are often fluent and confident.
2. **Always use the strongest available model.** Reduces errors on some tasks,
   but cost and latency scale with every request, including easy ones where the
   cheap model was already right.
3. **Add a fixed verification pipeline.** Self-consistency, self-critique, or a
   judge model, applied uniformly. Cost is paid on every request; verification
   signals are often uncalibrated; and verification can *change a correct answer
   into an incorrect one*.

The common failure is that **compute is allocated without a decision**. There is
no explicit estimate of whether the next unit of compute will change the
outcome, no accounting of the risk that intervention makes things worse, and no
consistent budget semantics.

NeuroRoute-X reframes inference as **sequential decision-making under a
budget**: each additional challenge, repair, or escalation is an *action with a
cost, a latency, and an uncertain effect on correctness*. The controller should
take that action only when its expected benefit exceeds its expected cost —
including the risk of harm.

---

## 2. Problem statement

### 2.1 Setting

Let:

- `x` be a request (question, task, optional context) with task type `t`
  (e.g. `math`, `code`, `factual_qa`).
- `m₀` be a cheap base model producing an initial answer `y₀`.
- `C = {c₁, …, c_k}` be a set of **challengers**: functions that inspect `x`
  and `y₀` and return evidence (a score, a pass/fail, a counterexample, an
  execution trace, supporting documents, or `UNAVAILABLE`).
- `A = {accept, repair, escalate, abstain}` be the action set. `repair` and
  `escalate` may themselves be followed by re-challenge.
- `B = (B_usd, B_ms)` be the per-request budget.
- `U(a, y)` be a utility that rewards correct returned answers, penalizes wrong
  returned answers more strongly than abstention, and subtracts cost and
  latency.

An **episode** is the tuple `(x, t, B, y₀, z, a, y_a, outcome, cost)`, where `z`
is the evidence gathered and `y_a` the final answer under action `a`.

### 2.2 Decision problem

Given `(x, t, B, y₀, z)`, choose

```
a* = argmax_{a ∈ A, cost(a) ≤ B}  E[ U(a) | x, t, y₀, z ]
```

where the expectation is over the (unknown) correctness of the answer produced
by `a`, and `cost(a)` includes the cost of any challenges `a` requires.

Two sub-problems follow:

- **Probe selection.** Which challengers in `C` to run before deciding? A
  challenger is worth running only if the expected change in the decision it
  induces exceeds its cost (a one-step value-of-information heuristic).
- **Policy learning.** Over many episodes, learn the mapping from context to
  action that maximizes expected utility, from outcomes validated independently
  of the model that generated the answer.

### 2.3 What is uncertain

`E[U(a)]` requires `P(correct | x, t, y₀, z, a)` — a **counterfactual**
probability. We only observe the outcome of the action actually taken. This is
the central methodological difficulty of the project and the reason the
experiment plan includes randomized exploration data and off-policy evaluation
rather than naive supervised learning on logged decisions.

---

## 3. Research questions

**RQ1 — Challenge value.** Which task-specific verification methods produce
evidence that actually discriminates correct from incorrect initial answers,
beyond what the generator's own confidence already provides?

**RQ2 — Predictive gating.** Does estimating the *effect* of an intervention
(and gating on expected utility net of cost and latency) produce a better
cost–reliability trade-off than static rules, confidence thresholds, or always
running a fixed verification pipeline?

**RQ3 — Learning to route.** Can a contextual bandit policy, trained on
independently validated outcomes, outperform the best fixed heuristic policy
under the same budget — and can that improvement be estimated credibly from
logged data?

**RQ4 — Harm.** How often do repair and escalation make a correct answer
incorrect, and can the controller reduce this harmful-intervention rate without
sacrificing the gains from intervention?

RQ1 and RQ2 are the core of the hackathon deliverable. RQ3 and RQ4 are
stretch goals that determine whether the "self-learning" claim is supported.

---

## 4. Hypotheses and falsification criteria

Each hypothesis is stated so that a specific measurement could refute it. All
margins are **provisional** and must be fixed before evaluation data is
inspected (see `docs/EXPERIMENT_PLAN.md` §9).

### H1 — Task-specific challenges add error-detection signal

*Claim.* For at least one task domain, a challenge-derived feature set detects
incorrect initial answers better than the base model's self-reported confidence
alone, measured by AUROC on held-out items.

*Falsified if:* the best challenge-augmented detector's AUROC does not exceed
the confidence-only detector's AUROC by the pre-registered margin (proposed
+0.05) with a bootstrap 95% CI excluding zero, in every domain tested.

*Note.* A positive result here is unsurprising if the challenge is a symbolic
checker on arithmetic — that is exactly the point: verification works where the
task is checkable. The interesting question is the *size* of the gain and
whether it survives cost accounting.

### H2 — Predictive gating dominates static policies on the frontier

*Claim.* At matched total spend, expected-utility gating achieves higher
accuracy than (a) always-accept, (b) always-escalate, (c) fixed
self-consistency, and (d) a tuned confidence-threshold escalator, on the
held-out evaluation set.

*Falsified if:* for every budget level in the sweep, no statistically
significant improvement over the best static baseline is observed, or if the
improvement exists only at budgets where the baseline is already saturated.

*Important.* "Dominates" means the cost–reliability curve is above the
baseline curves across a range of budgets, not at one cherry-picked operating
point. A single winning point is not sufficient evidence.

### H3 — A learned policy beats the best fixed heuristic

*Claim.* A LinUCB (or logistic Thompson-sampling) policy trained on randomized
exploration data yields higher mean utility on held-out episodes than the best
fixed heuristic, as estimated by a doubly robust off-policy estimator with
valid propensities.

*Falsified if:* the DR estimate's confidence interval includes zero, or the
effective sample size is too small for the estimate to be informative (in which
case the honest conclusion is "underpowered", not "no effect").

### H4 — Harmful interventions are measurable and reducible

*Claim.* Explicitly penalizing the probability of turning a correct answer
incorrect reduces the harmful-escalation rate relative to accuracy-only gating,
at a small cost in raw accuracy.

*Falsified if:* harmful-escalation rates are statistically indistinguishable
between the two controllers at matched intervention rates, or if the
utility-weighted comparison shows no benefit.

---

## 5. Proposed contribution

Framed conservatively, and subject to measurement:

1. **An integration** of task-specific challenging with expected-utility
   intervention control and a contextual-bandit router, in one inspectable
   system with a single episode record.
2. **A budget semantics** for inference control: every probe and action is
   priced, budgets are hard constraints, and results are reported as a
   cost–reliability frontier rather than a single accuracy number.
3. **Explicit accounting of harmful intervention** as a first-class metric,
   alongside the usual accuracy/cost/latency triple.
4. **An empirical characterization** (positive or negative) of when
   challenge-derived evidence is worth its cost, and when a simpler confidence
   threshold is equally good.

### What this is not

- It does **not** claim to invent LLM cascades, verifier-guided generation,
  self-consistency, contextual bandits, or value-of-information gating.
- It does **not** claim state-of-the-art accuracy on any benchmark.
- It does **not** claim that "self-learning" improves reliability until H3 is
  measured on held-out data with a defensible estimator.
- It does **not** claim calibrated confidence unless a calibration artifact and
  reliability diagram exist.

Novelty claims in any write-up must be checked against the related work in §8
before submission.

---

## 6. Formal objects (working definitions)

| Object | Definition | Notes |
| --- | --- | --- |
| Episode | One request and everything that happened to it | Primary unit of logging and analysis |
| Evidence `z` | Outputs of challengers, with status | `UNAVAILABLE` is distinct from `FAIL` |
| Verifier score | Scalar in `[0,1]` from a checker | Evidence, **not** a probability |
| Success probability `p̂` | Calibrated estimate of `P(correct \| context, action)` | Requires a fitted calibrator |
| Utility `U` | `V·1[correct] − W·1[wrong] − λ_$·cost − λ_ms·latency` | `V`, `W`, `λ` are configurable |
| Harmful intervention | Action taken when `y₀` was correct and `y_a` is wrong | Measured, not assumed |
| Propensity | Probability with which the logging policy chose the observed action | Required for off-policy evaluation |
| Label strength | Provenance/quality tier of an outcome label | See architecture doc §8 |

### Utility, written out

```
U(a) =  V · 1[correct(a)]
      − W · 1[wrong(a) ∧ answer returned]
      − λ_usd  · cost(a)
      − λ_ms   · latency(a)

with W > V > 0  (a confidently wrong answer is worse than an abstention)
     abstain contributes 0 correctness term and its own small cost.
```

The ratio `W/V` encodes risk aversion. It is a **design parameter**, not a
universal truth, and results must be reported across at least two settings
(e.g. accuracy-seeking `W/V = 1`, risk-averse `W/V = 3`) rather than one.

---

## 7. Key technical challenges

1. **Counterfactual estimation.** Logged outcomes are biased toward the actions
   the policy preferred. Mitigation: randomized exploration phase with logged
   propensities; doubly robust estimation; report effective sample size and
   confidence intervals.
2. **Label quality.** Math and code have objective checkers. Open-ended factual
   QA does not. Mitigation: tiered label strength, training weights, and
   separate reporting per tier; no silent mixing of gold and judge labels.
3. **Judge independence.** A model grading its own output is correlated with
   the error being graded. Mitigation: separate judge model where possible,
   rubric-based grading, human spot-check of a sample, and disclosure when the
   generator and judge share a family.
4. **Calibration with small data.** Isotonic regression needs volume; Platt
   scaling is more stable at small N. Mitigation: cross-fitted calibration,
   report Brier/ECE with CIs, and fall back to a documented heuristic (clearly
   labeled) when data is insufficient.
5. **Cost accounting.** Prices change; token counts are estimates before the
   call; local GPU time is not free. Mitigation: versioned price table with
   `as_of`, separate estimated/actual fields, and dual reporting of USD and
   GPU-seconds.
6. **Distribution shift.** Prompts, models, and prices drift. Mitigation: fixed
   evaluation windows, versioned prompts/models, and re-evaluation rather than
   extrapolation.
7. **Compounding error.** Multiple interventions can degrade an answer.
   Mitigation: cap interventions per episode, require positive expected gain
   with hysteresis, and always keep the initial answer available for comparison.

---

## 8. Related work (to be verified before citation)

The project sits at the intersection of several established lines of work.
**No specific numeric claim from these works is reproduced here**; every
citation added to a paper or slide must be read and checked by a human before
submission.

| Area | Representative work (verify) | Relation to this project |
| --- | --- | --- |
| LLM cascades / cost-aware routing | FrugalGPT; RouteLLM; AutoMix | We add task-specific challenging and utility-based gating with harm accounting |
| Adaptive computation | Snell et al., scaling test-time compute | We decide *whether* to spend, not only how much |
| Self-verification / critique | SelfCheckGPT; Self-Refine; Reflexion; chain-of-verification | We treat self-critique as one noisy signal among several, not as truth |
| Tool-based verification | Program-aided language models; code-interpreter prompting | Used as challengers, priced and gated |
| Selective prediction / abstention | Conformal prediction; risk–coverage literature | Abstention is an action with explicit utility |
| Contextual bandits | LinUCB; Thompson sampling | Policy layer, evaluated off-policy with propensities |
| Value of information | Classical VOI / optimal experiment design | One-step lookahead for probe selection |

**Novelty posture:** the contribution is integrative and empirical. A reviewer
could reasonably say "this is engineering". The defence is the measurement:
harmful-intervention accounting and cost-conditioned evaluation of
challenge-derived evidence are the parts most likely to be under-reported in
comparable systems. That claim itself must be checked against the literature
before it is written down as a gap.

---

## 9. Scope

### In scope (hackathon)

- Three task domains: **math word problems**, **code generation**, **factual
  QA with retrieval evidence**.
- Two model tiers: cheap base + stronger escalation target (local open-source
  preferred).
- Four challengers: symbolic math check, sandboxed code execution,
  retrieval-evidence support, self-consistency.
- Actions: accept, repair, escalate, abstain (one intervention per episode by
  default, configurable cap of two).
- Offline evaluation with randomized exploration data and off-policy estimates.

### Out of scope

- Fine-tuning models.
- Multi-turn agentic tasks and tool-use planning.
- Multimodal inputs.
- Production multi-tenancy, auth, billing.
- Any claim about tasks without an objective or audited grader.

---

## 10. Threats to validity

| Threat | Effect | Mitigation |
| --- | --- | --- |
| Small evaluation N | Wide CIs; unstable conclusions | Paired designs, bootstrap CIs, report N, avoid over-interpreting small deltas |
| Judge bias / self-preference | Inflated or deflated correctness | Independent judge, rubric, human spot-check, label-strength tiers |
| Leakage between splits | Overstated gains | Dedup by normalized text + embedding similarity; hashed fixed splits |
| Exploration data too small | Uninformative policy estimates | Report ESS; prefer "underpowered" over a point estimate |
| Price/latency drift | Cost comparisons stale | Versioned price table with date; sensitivity analysis |
| Single-run stochasticity | Noise mistaken for effect | Multiple seeds where affordable; report variance |
| Benchmark contamination | Models may have seen test items | Acknowledge; do not claim generalization beyond the benchmark |
| Task-specific checkers are easy | Results may not transfer to open-ended tasks | State the boundary explicitly; do not generalize |

---

## 11. What success looks like

Minimum credible outcome:

- A working controller with auditable episode records.
- A measured cost–reliability curve for at least two baselines and the
  controller, with confidence intervals, on held-out items.
- A clear statement of where challenge-based verification helps and where it
  does not.

Strong outcome:

- H1 and H2 supported with pre-registered margins.
- A learned policy with a positive, uncertainty-qualified off-policy estimate.
- A quantified harmful-escalation rate and evidence that penalizing it changes
  behaviour.

Acceptable outcome:

- A rigorous negative result: e.g. "task-specific challenges did not beat a
  tuned confidence threshold at matched cost on these domains". This is a
  publishable finding for a hackathon and must not be hidden.

---

## 12. Open questions (research)

Consolidated in `docs/OPEN_DECISIONS.md`. The blocking ones:

1. Which models are actually available (local GPU vs hosted budget) — determines
   whether escalation is a real tier or a simulated one.
2. What counts as ground truth for factual QA, and how strong is that label.
3. Whether the exploration phase is affordable at the scale needed for H3.
4. Whether task-specific challenging generalizes at all beyond math/code, or
   whether the honest scope is "verifiable domains only".
