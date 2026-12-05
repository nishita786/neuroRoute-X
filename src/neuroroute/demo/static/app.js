"use strict";

const $ = (id) => document.getElementById(id);

function fmt(value) {
  if (value === null || value === undefined) return "unavailable";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function stage(title, tone) {
  const section = document.createElement("section");
  section.className = "stage" + (tone ? " " + tone : "");
  const heading = document.createElement("h3");
  heading.textContent = title;
  section.appendChild(heading);
  const list = document.createElement("dl");
  list.className = "kv";
  section.appendChild(list);
  return { section, list };
}

function addKV(list, label, value) {
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  dd.textContent = fmt(value);
  list.appendChild(dt);
  list.appendChild(dd);
}

function showError(message) {
  const box = $("error-box");
  box.textContent = message;
  box.classList.remove("hidden");
}

function clearError() {
  const box = $("error-box");
  box.textContent = "";
  box.classList.add("hidden");
}

function setBusy(busy) {
  $("run-button").disabled = busy;
  $("run-button").textContent = busy ? "Running…" : "Run";
}

async function readJson(response) {
  let payload;
  try {
    payload = await response.json();
  } catch (_) {
    throw new Error(`HTTP ${response.status}: response was not JSON`);
  }
  if (!response.ok || payload.ok === false) {
    const detail = payload.error ? payload.error.message : `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return payload;
}

async function loadCatalog() {
  try {
    const response = await fetch("/api/scenarios", { cache: "no-store" });
    const payload = await readJson(response);
    renderScenarios(payload.scenarios || []);
    renderLimitations(payload.limitations || []);
  } catch (error) {
    showError("Could not load demo scenarios: " + error.message);
  }
}

function renderScenarios(scenarios) {
  const container = $("scenario-buttons");
  container.replaceChildren();
  for (const scenario of scenarios) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "scenario-button";
    const label = document.createElement("span");
    label.textContent = scenario.label;
    const small = document.createElement("small");
    small.textContent = scenario.description;
    button.appendChild(label);
    button.appendChild(small);
    button.addEventListener("click", () => {
      $("query").value = scenario.query;
      $("task-type").value = scenario.task_type;
      runEpisode({ scenario_id: scenario.scenario_id });
    });
    container.appendChild(button);
  }
}

function renderLimitations(limitations) {
  if (!limitations.length) return;
  const list = $("limitations-list");
  list.replaceChildren();
  for (const item of limitations) {
    const li = document.createElement("li");
    li.textContent = item;
    list.appendChild(li);
  }
}

async function runEpisode(payload) {
  clearError();
  setBusy(true);
  $("summary-box").classList.add("hidden");
  $("raw-details").classList.add("hidden");
  $("timeline").replaceChildren();
  // The legacy UI has no provider selector, so it always requests mock and
  // never triggers a live Gemini call even if the process default is Gemini.
  const body = Object.assign({ provider: "mock" }, payload);
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await readJson(response);
    renderResult(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

function renderResult(data) {
  const final = data.final || {};
  const summary = $("summary-box");
  summary.classList.remove("hidden");

  const pill = $("final-action");
  pill.textContent = final.action || "unknown";
  pill.className = "action-pill " + (final.action || "");
  $("final-reason").textContent = final.reason || "";

  const answer = $("final-answer");
  if (final.answer_text) {
    answer.textContent = final.answer_text;
  } else {
    answer.textContent = "No answer returned (abstained).";
  }

  const degrade = $("degrade-note");
  const degradedParts = [];
  if (final.controller_degraded) {
    degradedParts.push(
      "Controller marked degraded because adaptive priors are provisional/uncalibrated."
    );
  }
  if (final.degraded) {
    degradedParts.push("Episode degraded: " + (final.degraded_reason || "reason unavailable"));
  }
  if (degradedParts.length) {
    degrade.textContent = degradedParts.join(" ");
    degrade.classList.remove("hidden");
  } else {
    degrade.classList.add("hidden");
  }

  $("timeline").replaceChildren(
    initialStage(data.initial),
    decisionStage(data.decision),
    checkersStage(data.checkers, data.request),
    challengeStage(data.challenge),
    postChallengeStage(data.post_challenge),
    finalStage(final),
    budgetStage(data.budget),
    costLatencyStage(data.cost, data.latency)
  );

  const raw = $("raw-details");
  raw.classList.remove("hidden");
  $("raw-json").textContent = JSON.stringify(data, null, 2);
}

function initialStage(initial) {
  const tone = initial.status === "success" ? "pass" : "fail";
  const { section, list } = stage("1 · Initial answer (mock provider)", tone);
  addKV(list, "Execution status", initial.status);
  addKV(list, "Answer text", initial.answer_text);
  addKV(list, "Provider", initial.provider);
  addKV(list, "Model", initial.model ? initial.model.name : "unavailable");
  addKV(list, "Tokens in / out", `${fmt(initial.tokens_in)} / ${fmt(initial.tokens_out)}`);
  addKV(list, "Mock latency", initial.latency_ms === null ? "unavailable" : `${initial.latency_ms} ms`);
  addKV(list, "Mock cost", initial.cost_usd === null ? "unavailable" : `$${initial.cost_usd}`);
  addKV(list, "Estimated", `$${initial.estimate.usd} / ${initial.estimate.latency_ms} ms`);
  if (initial.failure) {
    addKV(list, "Failure", `${initial.failure.code}: ${initial.failure.message}`);
  }
  return section;
}

function decisionStage(decision) {
  if (!decision) {
    const { section, list } = stage("2 · Adaptive decision", "warn");
    addKV(list, "Decision", "not reached (initial generation did not succeed)");
    return section;
  }
  const { section, list } = stage(
    "2 · Adaptive decision",
    decision.degraded ? "warn" : "pass"
  );
  addKV(list, "Chosen action", decision.chosen_action);
  addKV(list, "Terminal reason", decision.terminal_reason);
  addKV(list, "Challenger", decision.challenger || "none");
  addKV(list, "Budget exhausted", decision.budget_exhausted);
  addKV(list, "Controller degraded", decision.degraded);
  addKV(list, "Degraded reasons", (decision.degraded_reasons || []).join(", ") || "none");
  addKV(list, "Policy version", decision.policy_version);
  const prior = decision.provenance ? decision.provenance.accept_rate : null;
  addKV(
    list,
    "Acceptance prior (provisional)",
    prior
      ? `${prior.success_rate} · ${prior.rate_type} · calibration: ${prior.calibration_status} — ${prior.note}`
      : "unavailable"
  );
  const candidateText = (decision.candidates || [])
    .map((c) => {
      const gain = c.net_gain_over_best_now === null ? "" : `, net gain ${c.net_gain_over_best_now}`;
      return `${c.action}: utility ${c.expected_utility}${gain}`;
    })
    .join(" | ");
  addKV(list, "Candidates", candidateText || "none");
  return section;
}

function checkersStage(checkers, request) {
  const { section, list } = stage("3 · Registered checkers for this task type", "");
  if (!checkers || !checkers.length) {
    addKV(list, "Checkers", "none registered for " + (request ? request.task_type : "task"));
    return section;
  }
  for (const checker of checkers) {
    const availability = checker.availability;
    addKV(
      list,
      `${checker.challenger}@${checker.challenger_version}`,
      availability === "available"
        ? "available"
        : `unavailable — ${checker.availability_reason}`
    );
    addKV(
      list,
      "  Provisional planning estimate",
      `$${checker.planning_cost.usd} / ${checker.planning_cost.latency_ms} ms (${checker.planning_estimate_version})`
    );
  }
  return section;
}

function challengeStage(challenge) {
  if (!challenge) {
    const { section, list } = stage("4 · Challenge execution", "");
    addKV(list, "Challenge", "none executed");
    return section;
  }
  const status = challenge.verification_status;
  const tone = status === "pass" ? "pass" : status === "fail" ? "fail" : "warn";
  const { section, list } = stage("4 · Challenge execution", tone);
  addKV(list, "Challenger", `${challenge.challenger}@${challenge.challenger_version}`);
  addKV(list, "Verdict", challenge.verdict);
  addKV(list, "Verdict reason", challenge.verdict_reason);
  addKV(list, "Verification status", status);
  addKV(list, "Budget status", challenge.budget_status);
  addKV(list, "Deadline exceeded", challenge.deadline_exceeded);
  addKV(
    list,
    "Mock challenge cost",
    challenge.actual_cost === null
      ? "unavailable"
      : `$${challenge.actual_cost.usd} / ${challenge.actual_cost.latency_ms} ms`
  );
  if (challenge.failure) {
    addKV(list, "Failure", `${challenge.failure.code}: ${challenge.failure.message}`);
  }
  if (challenge.evidence) {
    addKV(list, "Evidence status", challenge.evidence.status);
    addKV(list, "Evidence authoritative", challenge.evidence.authoritative);
    addKV(list, "Evidence detail", challenge.evidence.detail);
    if (challenge.evidence.status === "pass") {
      addKV(list, "Interpretation", "Checker PASS is non-authoritative, not proof.");
    }
  }
  return section;
}

function postChallengeStage(post) {
  if (!post) {
    const { section, list } = stage("5 · Post-challenge policy", "");
    addKV(list, "Outcome", "not applied (no challenge executed)");
    return section;
  }
  const { section, list } = stage(
    "5 · Post-challenge policy",
    post.action === "accept" ? "pass" : "warn"
  );
  addKV(list, "Action", post.action);
  addKV(list, "Reason", post.reason);
  addKV(list, "Verification status", post.verification_status);
  addKV(list, "Accept utility", post.accept_utility);
  addKV(list, "Abstain utility", post.abstain_utility);
  addKV(list, "Acceptance basis", post.acceptance_basis || "none");
  addKV(list, "Notes", (post.notes || []).join(", ") || "none");
  addKV(list, "Proof", post.proof);
  addKV(list, "Authoritative", post.verification_authoritative);
  return section;
}

function finalStage(final) {
  const tone = final.action === "accept" ? "pass" : "warn";
  const { section, list } = stage("6 · Final result", tone);
  addKV(list, "Action", final.action);
  addKV(list, "Reason", final.reason);
  addKV(list, "Answer", final.answer_text || "abstained (no answer returned)");
  addKV(list, "Proof", final.proof);
  addKV(list, "Authoritative verification", final.verification_authoritative);
  addKV(list, "Correctness claim", final.correctness_claim || "none");
  addKV(list, "Episode degraded", final.degraded);
  addKV(list, "Degraded reason", final.degraded_reason || "none");
  addKV(list, "Controller degraded", final.controller_degraded);
  addKV(list, "Budget violation", final.budget_violation);
  return section;
}

function budgetStage(budget) {
  const { section, list } = stage("7 · Budget ledger", "");
  addKV(list, "Budget", `$${budget.max_usd} / ${budget.max_ms} ms`);
  addKV(list, "Spent", `$${budget.spent_usd} / ${budget.spent_ms} ms`);
  addKV(list, "Remaining", `$${budget.remaining_usd} / ${budget.remaining_ms} ms`);
  addKV(list, "Reserved", `$${budget.reserved_usd} / ${budget.reserved_ms} ms`);
  addKV(list, "Open reservations", (budget.open_reservation_ids || []).join(", ") || "none");
  addKV(list, "Provenance", budget.provenance);
  return section;
}

function costLatencyStage(cost, latency) {
  const { section, list } = stage("8 · Cost and latency (mock fixtures)", "");
  addKV(list, "Total mock cost", cost.total_actual_usd === null ? "unavailable" : `$${cost.total_actual_usd}`);
  addKV(list, "Initial mock cost", cost.initial_actual_usd === null ? "unavailable" : `$${cost.initial_actual_usd}`);
  addKV(
    list,
    "Challenge mock cost",
    cost.challenge_actual_usd === null ? "unavailable" : `$${cost.challenge_actual_usd}`
  );
  addKV(list, "Cost provenance", cost.provenance);
  addKV(list, "Total mock latency", latency.total_ms === null ? "unavailable" : `${latency.total_ms} ms`);
  addKV(list, "Initial mock latency", latency.initial_ms === null ? "unavailable" : `${latency.initial_ms} ms`);
  addKV(
    list,
    "Challenge mock latency",
    latency.challenge_ms === null ? "unavailable" : `${latency.challenge_ms} ms`
  );
  addKV(list, "Latency provenance", latency.provenance);
  return section;
}

$("run-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = $("query").value.trim();
  if (!query) {
    showError("Enter a question first.");
    return;
  }
  runEpisode({ query, task_type: $("task-type").value });
});

loadCatalog();
