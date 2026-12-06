import * as React from "react";

import { InferenceGraph } from "../components/InferenceGraph";
import { ArrowIcon, DecisionIcon, GraphIcon, PlayIcon } from "../components/icons";
import {
  Badge,
  EmptyState,
  ErrorNotice,
  LoadingBlock,
  MetricCard,
  PageHeader,
  Panel,
  StatRow,
} from "../components/ui";
import { formatClock, formatMilliseconds, formatUsd, humanize } from "../lib/format";
import { viewHref } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";
import type { OrchestrationMode, ProviderMode, TaskType } from "../api/types";

const MAX_CUSTOM_QUESTION_CHARS = 2_000;

/**
 * Checker-routing heuristic only (no task selector in the UI): code-like
 * prompts use the code task type (checker unavailable, nothing executed);
 * everything else uses math, where unsupported questions come back
 * inconclusive. This never claims verification — the challenger decides.
 */
function inferTaskType(question: string): TaskType {
  const lowered = question.toLowerCase();
  const codeHints = [
    "code",
    "function",
    "program",
    "python",
    "javascript",
    "typescript",
    "implement",
    "algorithm",
    "def ",
    "import ",
    "script",
    "sql",
    "regex",
  ];
  return codeHints.some((hint) => lowered.includes(hint)) ? "code" : "math";
}

function explainFinalReason(reason: string): string {
  const explanations: Record<string, string> = {
    accept_authoritative_checker_pass:
      "A trusted exact checker verified the answer within its supported domain.",
    accept_non_authoritative_checker_pass:
      "A checker agreed with the answer (non-authoritative evidence, not proof).",
    accept_baseline_fallback:
      "Verification reached no verdict, and the baseline comparison favored accepting.",
    accept_no_challenge: "The controller accepted directly without running a challenge.",
    abstain_authoritatively_contradicted:
      "A trusted exact checker contradicted the answer, so it was withheld.",
    abstain_contradicted_by_challenge:
      "Verification contradicted the initial answer, so it was withheld.",
    abstain_baseline_fallback:
      "Verification reached no verdict, and the baseline favored abstaining.",
    abstain_no_challenge:
      "No challenge was executed, so the answer was withheld rather than trusted blindly.",
    degraded_initial_generation_failed:
      "The initial provider failed, so there was no answer to return.",
    degraded_initial_generation_cost_overspend:
      "The initial provider overspent its budget, so the answer was withheld.",
  };
  return explanations[reason] ?? humanize(reason);
}

export function ScenarioLabPage() {
  const {
    catalog,
    catalogError,
    bootstrapping,
    health,
    running,
    runError,
    runCustomQuestion,
    runs,
    selectRun,
    currentRun,
    lastRequestedMode,
    setLastRequestedMode,
    lastRequestedProvider,
    setLastRequestedProvider,
  } = useDashboard();

  const [mode, setMode] = React.useState<OrchestrationMode>(lastRequestedMode);
  const [provider, setProvider] = React.useState<ProviderMode>(lastRequestedProvider);
  const [customQuestion, setCustomQuestion] = React.useState<string>("");

  React.useEffect(() => {
    setMode(lastRequestedMode);
  }, [lastRequestedMode]);

  React.useEffect(() => {
    setProvider(lastRequestedProvider);
  }, [lastRequestedProvider]);

  // Restore the selected run's question on remount (navigation/refresh) and
  // when an older run is picked from Recent Runs — no new inference request.
  React.useEffect(() => {
    if (currentRun?.customQuery) {
      setCustomQuestion(currentRun.customQuery);
    }
  }, [currentRun?.id, currentRun?.customQuery]);

  const geminiStatus =
    catalog?.provider.providers.find((entry) => entry.mode === "gemini") ?? null;
  const geminiAvailable = geminiStatus?.available ?? false;
  const verificationProfile =
    catalog?.verification_profile ?? health?.verification_profile ?? "untrusted";

  const trimmedQuestion = customQuestion.trim();
  const questionTooLong = trimmedQuestion.length > MAX_CUSTOM_QUESTION_CHARS;
  const questionValid = trimmedQuestion.length > 0 && !questionTooLong;

  const result =
    currentRun &&
    currentRun.provider === provider &&
    (trimmedQuestion === "" || currentRun.payload.request.query === trimmedQuestion)
      ? currentRun.payload
      : null;

  const changeMode = (next: OrchestrationMode) => {
    setMode(next);
    setLastRequestedMode(next);
  };

  const changeProvider = (next: ProviderMode) => {
    setProvider(next);
    setLastRequestedProvider(next);
  };

  const runInference = () => {
    if (questionValid) {
      void runCustomQuestion(trimmedQuestion, inferTaskType(trimmedQuestion), mode, provider);
    }
  };

  const verificationStatus =
    result?.post_challenge?.verification_status ??
    result?.challenge?.evidence?.status ??
    result?.challenge?.verification_status ??
    null;

  return (
    <>
      <PageHeader
        eyebrow="NeuroRoute-X"
        title="Playground"
        description="Ask a question. NeuroRoute-X answers, verifies when it can, and abstains when it should not guess."
        actions={
          <Badge tone={verificationProfile === "trusted_exact" ? "good" : "neutral"}>
            {verificationProfile === "trusted_exact" ? "trusted exact" : "untrusted"}
          </Badge>
        }
      />

      {catalogError && (
        <ErrorNotice title="Catalog unavailable" message={catalogError} />
      )}
      {runError && <ErrorNotice title="Run failed" message={runError} />}
      {result?.initial.failure && (
        <ErrorNotice
          title={`Initial provider failed: ${result.initial.failure.code}`}
          message={
            result.initial.failure.message +
            (result.initial.failure.provider_failure_kind
              ? ` (${result.initial.failure.provider_failure_kind})`
              : "")
          }
        />
      )}

      {bootstrapping && !catalog ? (
        <Panel>
          <LoadingBlock label="Loading…" />
        </Panel>
      ) : (
        <div className="playground">
          <Panel>
            <label className="mini-label" htmlFor="custom-question">
              Your question
            </label>
            <textarea
              id="custom-question"
              className="question-input question-input-large"
              rows={4}
              value={customQuestion}
              disabled={running}
              placeholder="Ask anything — for example: What is 12 * 9 + 5?"
              onChange={(event) => setCustomQuestion(event.target.value)}
            />
            <button
              type="button"
              className="button button-primary run-button run-inference-button"
              disabled={running || !questionValid}
              onClick={runInference}
            >
              {running ? (
                <>
                  <span className="spinner spinner-small" aria-hidden="true" />
                  Running…
                </>
              ) : (
                <>
                  <PlayIcon width={15} height={15} />
                  Run Inference
                </>
              )}
            </button>
            <p className="fine-print">
              {questionTooLong
                ? `Question exceeds the ${MAX_CUSTOM_QUESTION_CHARS}-character limit.`
                : `${trimmedQuestion.length}/${MAX_CUSTOM_QUESTION_CHARS} characters. `}
              Unsupported questions stay inconclusive — verification is never fabricated,
              and code is never executed.
            </p>

            <details className="advanced-settings">
              <summary>Advanced settings</summary>
              <div className="controls-row advanced-settings-body">
                <div className="control-group">
                  <span className="mini-label">Provider</span>
                  <div className="segmented" role="group" aria-label="Inference provider">
                    <button
                      type="button"
                      className={provider === "mock" ? "segment segment-active" : "segment"}
                      onClick={() => changeProvider("mock")}
                      aria-pressed={provider === "mock"}
                    >
                      Mock
                      <small>deterministic demo mode</small>
                    </button>
                    <button
                      type="button"
                      className={provider === "gemini" ? "segment segment-active" : "segment"}
                      onClick={() => changeProvider("gemini")}
                      aria-pressed={provider === "gemini"}
                      disabled={!geminiAvailable}
                      title={
                        geminiAvailable
                          ? "Live provider: makes one API request for this run"
                          : geminiStatus?.reason ?? "Gemini is not configured"
                      }
                    >
                      Gemini
                      <small>live provider · API request</small>
                    </button>
                  </div>
                  {!geminiAvailable && (
                    <span className="fine-print">
                      Gemini not configured ({geminiStatus?.reason ?? "unavailable"}).
                    </span>
                  )}
                </div>

                <div className="control-group">
                  <span className="mini-label">Engine</span>
                  <div className="segmented" role="group" aria-label="Orchestration mode">
                    <button
                      type="button"
                      className={mode === "langgraph" ? "segment segment-active" : "segment"}
                      onClick={() => changeMode("langgraph")}
                      aria-pressed={mode === "langgraph"}
                    >
                      LangGraph
                    </button>
                    <button
                      type="button"
                      className={mode === "coordinator" ? "segment segment-active" : "segment"}
                      onClick={() => changeMode("coordinator")}
                      aria-pressed={mode === "coordinator"}
                    >
                      Coordinator
                    </button>
                  </div>
                </div>

                <div className="control-group control-group-readonly">
                  <span className="mini-label">Verification profile</span>
                  <span className="control-readonly">
                    {verificationProfile === "trusted_exact"
                      ? "Trusted exact (server-configured)"
                      : "Untrusted (server-configured default)"}
                  </span>
                </div>
              </div>
              <p className="fine-print">
                {provider === "gemini"
                  ? "Gemini makes one live initial API request per run. No retry, no fallback to mock. Billing disabled."
                  : "Mock answers are deterministic fixtures; no external provider is called."}
              </p>
            </details>
          </Panel>

          {runs.length > 0 && (
            <Panel
              title="Recent runs"
              subtitle="This session · selecting a run restores it without a new inference request."
            >
              <div className="recent-runs">
                {runs.map((run) => {
                  const selected = run.id === currentRun?.id;
                  const label =
                    run.customQuery ?? run.scenarioLabel ?? run.payload.request.query;
                  const preview = label.length > 72 ? `${label.slice(0, 72)}…` : label;
                  return (
                    <button
                      key={run.id}
                      type="button"
                      className={`recent-run ${selected ? "recent-run-selected" : ""}`}
                      onClick={() => selectRun(run.id)}
                      aria-pressed={selected}
                    >
                      <span className="recent-run-question">{preview}</span>
                      <span className="recent-run-meta">
                        {formatClock(run.startedAt)}
                      </span>
                      <span
                        className={
                          run.payload.final.action === "accept"
                            ? "recent-run-outcome recent-run-outcome-accept"
                            : "recent-run-outcome recent-run-outcome-abstain"
                        }
                      >
                        {run.payload.final.action.toUpperCase()}
                      </span>
                      {selected && <Badge tone="info">Selected</Badge>}
                    </button>
                  );
                })}
              </div>
              {currentRun && runs[0] && currentRun.id !== runs[0].id && (
                <button
                  type="button"
                  className="button button-small"
                  onClick={() => selectRun(runs[0].id)}
                >
                  Return to latest run
                </button>
              )}
            </Panel>
          )}

          {running && (
            <Panel>
              <LoadingBlock label="Running inference…" />
            </Panel>
          )}

          {!running && !result && (
            <Panel>
              <EmptyState
                title="No result yet"
                description="Ask a question above. The live execution graph and result will appear here."
              />
            </Panel>
          )}

          {!running && result && (
            <>
              <div className="result-layout">
                <Panel title="Execution graph" subtitle="Stages that actually ran for this question.">
                  <InferenceGraph payload={result} />
                </Panel>

                <Panel title="Result">
                  <div className="outcome-row">
                    <strong
                      className={
                        result.final.action === "accept"
                          ? "outcome outcome-accept"
                          : "outcome outcome-abstain"
                      }
                    >
                      {result.final.action.toUpperCase()}
                    </strong>
                    <span className="fine-print">{humanize(result.final.reason)}</span>
                  </div>
                  <p className="result-explanation">{explainFinalReason(result.final.reason)}</p>

                  <div className="answer-block">
                    <span className="mini-label">Question</span>
                    <p className="answer-text">{result.request.query}</p>
                  </div>
                  <div className="answer-block">
                    <span className="mini-label">Initial AI answer</span>
                    <p className={result.initial.answer_text ? "answer-text" : "answer-text muted"}>
                      {result.initial.answer_text ?? "No initial answer was produced."}
                    </p>
                  </div>
                  <div className="answer-block">
                    <span className="mini-label">
                      {result.final.answer_text ? "Final answer" : "Withheld"}
                    </span>
                    <p className={result.final.answer_text ? "answer-text" : "answer-text muted"}>
                      {result.final.answer_text ??
                        "The answer was withheld — the controller abstained rather than return an unverified response."}
                    </p>
                  </div>

                  <div className="kv-grid">
                    <StatRow
                      label="Controller decision"
                      value={humanize(result.decision?.chosen_action ?? result.final.action)}
                    />
                    <StatRow
                      label="Verification"
                      value={
                        verificationStatus
                          ? `${verificationStatus.toUpperCase()} · ${
                              result.final.verification_authoritative
                                ? "authoritative"
                                : "non-authoritative"
                            }`
                          : "Not executed"
                      }
                    />
                    <StatRow label="Checks performed" value={String(result.final.challenges_used)} />
                  </div>
                </Panel>
              </div>

              <div className="metric-cards-row">
                <MetricCard
                  label="Cost (measured)"
                  value={formatUsd(result.cost.total_actual_usd)}
                  hint={`Configured estimate ${formatUsd(result.cost.initial_estimate_usd)}`}
                />
                <MetricCard
                  label="Latency (measured)"
                  value={formatMilliseconds(result.latency.total_ms)}
                  hint={`Configured estimate ${formatMilliseconds(result.latency.initial_estimate_ms)}`}
                />
                <MetricCard
                  label="Tokens in / out"
                  value={`${result.initial.tokens_in ?? "—"} / ${result.initial.tokens_out ?? "—"}`}
                  hint={result.provider.model}
                />
                <MetricCard label="Checks" value={String(result.final.challenges_used)} hint="challenge executions" />
              </div>
              <p className="fine-print">
                {result.cost.provenance} {result.latency.provenance}
              </p>

              <details className="technical-details">
                <summary>Technical Details</summary>
                <div className="stack technical-details-body">
                  <div className="kv-grid">
                    <StatRow label="Provider / model" value={`${result.provider.name} · ${result.provider.model}`} />
                    <StatRow label="Provider call attempted" value={result.provider.call_attempted ? "yes" : "no"} />
                    <StatRow label="Engine" value={result.orchestration_effective} />
                    <StatRow
                      label="Orchestration fallback"
                      value={
                        result.orchestration_fallback
                          ? result.orchestration_fallback_reason ?? "yes"
                          : "no"
                      }
                      tone={result.orchestration_fallback ? "warn" : "good"}
                    />
                    <StatRow label="Verification profile" value={result.verification_profile} />
                    <StatRow label="Decision reason" value={result.decision?.terminal_reason ?? "—"} />
                    <StatRow label="Final reason" value={result.final.reason} />
                    <StatRow
                      label="Acceptance basis"
                      value={humanize(result.post_challenge?.acceptance_basis)}
                    />
                    <StatRow
                      label="Authoritative verification"
                      value={result.final.verification_authoritative ? "yes" : "no"}
                      tone={result.final.verification_authoritative ? "good" : "warn"}
                    />
                    <StatRow label="Proof" value={result.final.proof ? "yes" : "no"} />
                    <StatRow
                      label="Correctness claim"
                      value={result.final.correctness_claim ?? "—"}
                    />
                    <StatRow label="Budget spent" value={formatUsd(result.budget.spent_usd)} />
                    <StatRow label="Budget cap" value={formatUsd(result.budget.max_usd)} />
                    <StatRow
                      label="Budget violation"
                      value={result.final.budget_violation ? "yes" : "no"}
                      tone={result.final.budget_violation ? "bad" : "good"}
                    />
                    <StatRow label="Trace nodes" value={String(result.trace.length)} />
                    <StatRow
                      label="Node sequence"
                      value={result.node_sequence.length > 0 ? result.node_sequence.join(" → ") : "—"}
                    />
                    <StatRow
                      label="Configured initial latency"
                      value={formatMilliseconds(result.latency.initial_estimate_ms)}
                    />
                  </div>
                  {result.post_challenge && (
                    <p className="fine-print">{result.post_challenge.notes.join(" · ")}</p>
                  )}
                  {result.challenge?.evidence && (
                    <p className="fine-print">
                      Evidence: {result.challenge.evidence.challenger} ·{" "}
                      {humanize(result.challenge.evidence.status)} · score type{" "}
                      {result.challenge.evidence.score_type}
                    </p>
                  )}
                  <div className="result-links">
                    <a className="text-link" href={viewHref("decision")}>
                      <DecisionIcon width={14} height={14} />
                      Decision Inspector
                    </a>
                    <a className="text-link" href={viewHref("graph")}>
                      <GraphIcon width={14} height={14} />
                      Execution Graph
                    </a>
                    <a className="text-link" href={viewHref("evidence")}>
                      <ArrowIcon width={14} height={14} />
                      Evidence Trace
                    </a>
                    <a className="text-link" href={viewHref("budget")}>
                      Budget Monitor
                    </a>
                  </div>
                </div>
              </details>
            </>
          )}
        </div>
      )}
    </>
  );
}
