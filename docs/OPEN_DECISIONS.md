# Open Decisions Register

Every unresolved research or engineering decision that could change what we
build or what we are allowed to claim. Each entry has a recommendation so work
can proceed, but none is settled until the maintainer signs off.

**Status values:** `BLOCKING` (stops Phase 1), `DEFER` (decide by the phase
noted), `DECIDED` (with date and owner).

---

## A. Decisions that block implementation

### D1 — Which models are actually available?

**Question:** Do we have local GPU capacity for two open-source model tiers
(cheap base + strong escalation), or must escalation use a hosted API?

**Options:**

1. Local only: e.g. Qwen2.5-7B-Instruct (base) + a larger local model
   (strong) via vLLM/Ollama. Zero marginal USD, GPU-seconds tracked.
2. Hybrid: local base + hosted strong model, under a hard spend cap.
3. Hosted only: two hosted tiers, explicit budget approval.

**Recommendation:** local base + local strong if the hardware can run a second
model; otherwise local base + a single approved hosted escalation model with a
per-experiment cap. **Do not simulate an escalation tier** — a fake "strong"
model invalidates the cost/latency story.

**Why it blocks:** the entire cost model, latency model, and H2 comparison
depend on real tier differences.

---

### D2 — Which task domains ship?

**Question:** Math + code + factual QA as proposed, or fewer?

**Options:** (a) math + code only (both `GOLD`-gradeable); (b) all three;
(c) factual QA only.

**Recommendation:** start with math + code. Both have objective graders, which
keeps label noise out of the first results. Add factual QA in Phase 4 only if
retrieval evidence is working and a human spot-check of labels is feasible.

**Why it blocks:** determines datasets, challengers, graders, and the eval
harness.

---

### D3 — What is ground truth for factual QA?

**Question:** If factual QA is included, what counts as correct, and at what
label strength?

**Options:** normalized exact match against a gold answer set; alias lists;
LLM judge with rubric; human adjudication of a sample.

**Recommendation:** exact match on a curated short-answer subset (`GOLD`), with
judge-only items tracked as `SILVER` and reported separately. Never merge the
two into one accuracy number.

**Why it blocks:** it determines whether the domain can support any claim at
all.

---

### D4 — Is the judge independent enough to trust?

**Question:** Which model grades open-ended answers, and is it from a different
family than the generator?

**Options:** same model (cheap, correlated errors); different local model;
hosted judge (cost, data leaving the machine); human spot-check only.

**Recommendation:** different-family local judge where possible; rubric
prompting; human spot-check of 30–50 labels; report agreement. If only the
generator is available, mark those labels `SILVER` and exclude them from
headline metrics.

---

### D5 — How much randomized exploration can we afford?

**Question:** The policy (RQ3) needs unbiased counterfactual data. What
exploration rate and sample size are feasible?

**Options:** ε-uniform over feasible actions at ε ∈ {0.15, 0.25, 0.4}; a
dedicated exploration split with full randomization; no exploration (drop RQ3).

**Recommendation:** ε = 0.25 on the `exploration` split only, with propensities
logged for every action. Compute an a-priori ESS estimate before committing. If
the budget cannot support ≥ ~100 effective samples per action, **drop RQ3** and
report cost–reliability gating only. This is the single most likely scope cut.

**Why it blocks:** the training data design and the honesty of any "self-
learning" claim.

---

## B. Decisions needed before Phase 2

### D6 — Policy algorithm: LinUCB, Thompson sampling, or fixed heuristic?

**Question:** Which contextual bandit, given expected data volume (hundreds,
not millions, of episodes)?

**Options:**

1. LinUCB with per-action ridge regression and an explicit exploration bonus.
2. Logistic Thompson sampling (Bayesian logistic approximation).
3. XGBoost ranker over actions + epsilon exploration.
4. No bandit; a calibrated success model + greedy utility.

**Recommendation:** implement (4) first — it is the baseline the bandit must
beat. Add LinUCB only if exploration data supports it. Note that LinUCB is
deterministic given context, so its propensities are degenerate; off-policy
evaluation then requires a softmax/smoothed variant or a different estimator.
Document whichever choice is made.

---

### D7 — Calibration method and minimum data

**Question:** Platt vs isotonic, and how many episodes before we call `p̂`
"calibrated"?

**Recommendation:** Platt scaling with cross-fitting below ~1,000 episodes;
isotonic above. Until then, serve a documented heuristic and set
`calibration_status = NONE`. Publish the reliability diagram either way.

**Why it matters:** `AGENTS.md` forbids calling an uncalibrated score a
probability. The threshold must be explicit, not vibes.

---

### D8 — Cost basis for local models

**Question:** How do we price local inference?

**Options:** marginal USD = 0 (with GPU-seconds reported separately); amortized
$/GPU-hour; cloud-equivalent list price.

**Recommendation:** report both `api_cost_usd = 0` and `gpu_seconds`, plus an
"equivalent cloud cost" column clearly labeled as an estimate. The headline
frontier uses the declared basis, stated in the caption. Never mix bases across
systems in one chart.

---

### D9 — Sandbox implementation

**Question:** Docker container per execution, a warm pool, or a subprocess jail?

**Recommendation:** Docker with `--network none`, read-only root, tmpfs,
non-root, CPU/memory/wall-clock limits enforced outside the container. A
subprocess jail is a documented fallback for machines without Docker, marked
as weaker security. Never execute generated code in the API process.

**Why it matters:** this is the largest security risk in the project.

---

### D10 — Postgres vs SQLite for development

**Question:** Is Docker Postgres required from day one?

**Options:** Postgres everywhere; SQLite for unit tests + Postgres for
integration; SQLite only.

**Recommendation:** Postgres via Docker for integration and all logged
experiments (JSONB for features is genuinely useful). Unit tests use
repositories against SQLite or an in-memory fake; no test requires a running DB.
Do **not** maintain two divergent schemas.

---

### D11 — Is LangGraph the right orchestrator?

**Question:** Does LangGraph earn its dependency for a mostly linear episode
with one bounded loop?

**Options:** LangGraph; a hand-written explicit state machine; a workflow
library.

**Recommendation:** keep LangGraph but confine it to `orchestration/`. Write the
episode as a plain state machine behind a small interface first if that is
faster; swap in LangGraph when checkpointing/tracing is actually needed. The
controller must not notice the difference. Reversible decision.

---

### D12 — Latency SLO

**Question:** What end-to-end latency is acceptable, and what does it imply for
challenger timeouts?

**Recommendation:** target p95 ≤ 15 s for an intervened episode, ≤ 5 s for
accept-only. Per-challenger timeout 3 s; code execution 5 s CPU. These are
targets, not measurements — they must be validated in E0/E2 before being quoted.

---

### D13 — Maximum interventions per episode

**Question:** One or two?

**Recommendation:** 1 by default, 2 as an experiment. Two interventions
materially complicate the counterfactual model (sequential actions) and the
propensity calculation.

---

### D14 — What does "repair" mean?

**Question:** Re-prompt the same model with critique/evidence, or regenerate
with a different temperature, or apply a targeted edit?

**Options:** (a) critique-and-revise prompt; (b) regenerate with the failing
test/counterexample included; (c) no repair at all (escalate only).

**Recommendation:** (b) — the most informative, least speculative form:
re-prompt with the concrete counterexample or failing test. Skip (a) until
there is evidence self-critique helps. If repair is dropped, the action set is
`{accept, escalate, abstain}` and the project is still coherent.

---

### D15 — Retrieval corpus for the evidence challenger

**Question:** Which corpus backs `retrieval_evidence`, and how is it kept small
and licensed?

**Options:** a local Wikipedia dump subset; a small curated document set;
BM25 over the dataset's own context (e.g. NQ passages).

**Recommendation:** BM25 (or a small local embedding index) over a licensed
subset; no live web retrieval during evaluation (non-reproducible). Record
corpus hash per run.

---

## C. Decisions needed before reporting/demo

### D16 — Frontend scope

**Question:** React app now or later?

**Recommendation:** later, and minimal: one page that submits a query and one
episode trace view showing action, evidence, candidates, cost, and outcome. No
dashboards until there are numbers worth plotting. A static report page is
acceptable if time is short.

---

### D17 — License

**Question:** MIT, Apache-2.0, or none yet?

**Recommendation:** decide before any public release; check dataset and model
licenses (GSM8K, HumanEval, MBPP, NQ/TriviaQA, model weights) and record them
in a `THIRD_PARTY.md`. License compatibility can invalidate a demo if a dataset
is research-only.

---

### D18 — Primary endpoint and pre-registration

**Question:** Exactly which metric at which budget is the headline?

**Recommendation:** accuracy at matched spend `B*`, where `B*` is set from B3's
`dev`-tuned operating point after E2, then frozen. Commit the pre-registration
block (`EXPERIMENT_PLAN.md` §9) before the first eval run.

---

### D19 — Prompt and model versioning

**Question:** How are prompt changes tracked so results are attributable?

**Recommendation:** prompt templates in files with IDs, hashes recorded per
episode; model IDs incl. provider and quantization in `models.yaml`; a change to
either invalidates cached results and requires a re-run, not a silent relabel.

---

### D20 — Data retention and PII

**Question:** Do we store full prompts and answers?

**Options:** store everything; store hashes + opt-in redacted copies; store
nothing but aggregates.

**Recommendation:** development mode stores everything locally; a
`NEUROROUTE_RETENTION=redacted` mode stores hashes, features, and labels only.
Demo prompts are synthetic. No user data leaves the machine unless a hosted
provider is explicitly configured.

---

## D. Smaller decisions (low risk, decide inline)

| ID | Question | Default |
| --- | --- | --- |
| D21 | Package manager | `uv` (fast, lockfile), pip fallback documented |
| D22 | Logging library | stdlib `logging` + JSON formatter (fewer deps) |
| D23 | Config format | YAML validated by Pydantic; no env-var sprawl |
| D24 | DB access | SQLAlchemy 2.x async + Alembic |
| D25 | HTTP client | `httpx` async, shared client, explicit timeouts |
| D26 | Testing DB | SQLite in unit, Postgres in integration marker |
| D27 | Numeric library | NumPy + scikit-learn; XGBoost only above ~2k episodes |
| D28 | Math checker | `sympy` parse + numeric fallback; reject ambiguous parses |
| D29 | Token counting | Provider usage when available; `tiktoken`-style estimate otherwise, labeled as estimate |
| D30 | Time handling | UTC everywhere; inject a clock for tests |

---

## E. Decisions already made (for the record)

These are treated as settled unless an ADR supersedes them.

| ID | Decision | Rationale |
| --- | --- | --- |
| A1 | Controller core is framework-agnostic | Testability; avoids LangGraph lock-in |
| A2 | Propensities logged from the first schema | Cannot be backfilled; required for OPE |
| A3 | Evidence status includes `UNAVAILABLE` | Failure must not read as a pass |
| A4 | Outcomes carry label source/strength | Prevents silent mixing of gold and judge labels |
| A5 | Utility includes a harm penalty (`W > V` option) | Escalation can destroy correct answers |
| A6 | Budget is a hard filter | "Soft budget" produces uninterpretable cost claims |
| A7 | Price table is versioned with `as_of` | Prices drift; artifacts must be interpretable |
| A8 | No paid API calls without an explicit cap | Cost control and reproducibility |
| A9 | Docs-only until approval | Scope discipline |

---

## Summary: what must be answered before any code

1. **D1** — real model tiers (availability + budget).
2. **D2** — domains (math + code, or plus factual QA).
3. **D5** — exploration budget (determines whether RQ3 survives).

Everything else can be decided during Phase 1 without blocking progress, but
D3, D4, and D9 should be settled before the first real experiment.
