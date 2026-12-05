import * as React from "react";

import { ArrowIcon, DecisionIcon, GraphIcon, PlayIcon } from "../components/icons";
import {
  ActionPill,
  Badge,
  EmptyState,
  ErrorNotice,
  LoadingBlock,
  PageHeader,
  Panel,
  StatRow,
} from "../components/ui";
import { formatMilliseconds, formatUsd, humanize } from "../lib/format";
import { viewHref } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";
import type { OrchestrationMode, ProviderMode, TaskType } from "../api/types";

const MAX_CUSTOM_QUESTION_CHARS = 2_000;

/**
 * Checker-routing heuristic only (no UI selector): code-like prompts go to the
 * code task type (checker unavailable, nothing executed); everything else goes
 * to math, where unsupported questions simply come back inconclusive. This
 * never claims verification — the challenger decides that downstream.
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

export function ScenarioLabPage() {
  const {
    catalog,
    catalogError,
    bootstrapping,
    health,
    running,
    runError,
    runCustomQuestion,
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
    currentRun.scenarioId === null &&
    currentRun.provider === provider &&
    currentRun.payload.request.query === trimmedQuestion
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
      void runCustomQuestion(
        trimmedQuestion,
        inferTaskType(trimmedQuestion),
        mode,
        provider,
      );
    }
  };

  const verificationStatus =
    result?.post_challenge?.verification_status ??
    result?.challenge?.evidence?.status ??
    null;

  return (
    <>
      <PageHeader
        eyebrow="NeuroRoute-X"
        title="Ask a question"
        description="NeuroRoute-X answers, verifies when it can, and abstains when it should not guess."
        actions={
          <Badge tone={verificationProfile === "trusted_exact" ? "good" : "neutral"}>
            {verificationProfile === "trusted_exact" ? "trusted exact" : "untrusted"}
          </Badge>
        }
      />

      {catalogError && (
        <ErrorNotice title="Scenario catalog unavailable" message={catalogError} />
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
              className="question-input"
              rows={3}
              value={customQuestion}
              disabled={running}
              placeholder="Ask anything — for example: What is 12 * 9 + 5?"
              onChange={(event) => setCustomQuestion(event.target.value)}
            />

            <div className="controls-row">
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
                  </button>
                  <button
                    type="button"
                    className={provider === "gemini" ? "segment segment-active" : "segment"}
                    onClick={() => changeProvider("gemini")}
                    aria-pressed={provider === "gemini"}
                    disabled={!geminiAvailable}
                    title={
                      geminiAvailable
                        ? "Use one initial Gemini call for this run"
                        : geminiStatus?.reason ?? "Gemini is not configured"
                    }
                  >
                    Gemini
                  </button>
                </div>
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
                <span className="mini-label">Verification</span>
                <span className="control-readonly">
                  {verificationProfile === "trusted_exact" ? "Trusted exact" : "Untrusted (default)"}
                </span>
              </div>
            </div>

            <button
              type="button"
              className="button button-primary button-wide run-button"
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
                  Run inference
                </>
              )}
            </button>

            <p className="fine-print">
              {questionTooLong
                ? `Question exceeds the ${MAX_CUSTOM_QUESTION_CHARS}-character limit. `
                : `${trimmedQuestion.length}/${MAX_CUSTOM_QUESTION_CHARS} characters. `}
              {provider === "gemini"
                ? "One initial Gemini call; no retry or fallback. Billing disabled."
                : "Mock is the default provider."}{" "}
              Unsupported questions stay inconclusive — verification is never fabricated,
              and code is never executed.
            </p>
            {!geminiAvailable && provider === "gemini" && (
              <p className="fine-print">
                Gemini is not configured ({geminiStatus?.reason ?? "unavailable"}).
              </p>
            )}
          </Panel>

          {running && (
            <Panel>
              <LoadingBlock label="Running inference…" />
            </Panel>
          )}

          {!running && !result && (
            <Panel>
              <EmptyState
                title="No result yet"
                description="Ask a question above. The controller will answer, verify when it can, or abstain — and show you why."
              />
            </Panel>
          )}

          {!running && result && (
            <>
              <Panel
                title="Result"
                subtitle={`${result.provider.name} · ${result.provider.model}`}
                action={<ActionPill action={result.final.action} />}
              >
                <div className="answer-block">
                  <span className="mini-label">Question</span>
                  <p className="answer-text">{result.request.query}</p>
                </div>
                <div className="answer-block">
                  <span className="mini-label">Initial answer</span>
                  <p className={result.initial.answer_text ? "answer-text" : "answer-text muted"}>
                    {result.initial.answer_text ?? "No initial answer was produced."}
                  </p>
                </div>
                <div className="answer-block">
                  <span className="mini-label">
                    {result.final.answer_text ? "Final answer" : "Abstained"}
                  </span>
                  <p className={result.final.answer_text ? "answer-text" : "answer-text muted"}>
                    {result.final.answer_text ??
                      `No answer was returned — the controller abstained (${result.final.reason}).`}
                  </p>
                </div>

                <div className="kv-grid">
                  <StatRow
                    label="Controller decision"
                    value={humanize(result.decision?.chosen_action ?? result.final.action)}
                  />
                  <StatRow label="Final decision" value={humanize(result.final.action)} />
                  <StatRow
                    label="Verification"
                    value={
                      verificationStatus
                        ? `${humanize(verificationStatus)} · ${
                            result.final.verification_authoritative
                              ? "authoritative"
                              : "non-authoritative"
                          }`
                        : "Not executed"
                    }
                  />
                  <StatRow label="Checks performed" value={String(result.final.challenges_used)} />
                  <StatRow label="Cost" value={formatUsd(result.cost.total_actual_usd)} />
                  <StatRow
                    label="Latency"
                    value={formatMilliseconds(result.latency.total_ms)}
                  />
                </div>
                <p className="fine-print">
                  {result.cost.provenance} {result.latency.provenance}
                </p>
              </Panel>

              <details className="technical-details">
                <summary>View technical details</summary>
                <div className="stack technical-details-body">
                  {result.post_challenge ? (
                    <div className="kv-grid">
                      <StatRow
                        label="Post-challenge action"
                        value={humanize(result.post_challenge.action)}
                      />
                      <StatRow
                        label="Acceptance basis"
                        value={humanize(result.post_challenge.acceptance_basis)}
                      />
                      <StatRow
                        label="Authoritative verification"
                        value={result.post_challenge.verification_authoritative ? "yes" : "no"}
                        tone={result.post_challenge.verification_authoritative ? "good" : "warn"}
                      />
                      <StatRow
                        label="Proof"
                        value={result.post_challenge.proof ? "yes" : "no"}
                        tone={result.post_challenge.proof ? "good" : "warn"}
                      />
                      <StatRow label="Correctness claim" value={result.post_challenge.correctness_claim ?? "—"} />
                    </div>
                  ) : (
                    <p className="fine-print">No post-challenge policy output for this run.</p>
                  )}
                  {result.post_challenge && (
                    <p className="fine-print">{result.post_challenge.notes.join(" · ")}</p>
                  )}
                  <div className="kv-grid">
                    <StatRow label="Orchestration" value={result.orchestration_effective} />
                    <StatRow
                      label="Fallback"
                      value={
                        result.orchestration_fallback
                          ? result.orchestration_fallback_reason ?? "yes"
                          : "no"
                      }
                      tone={result.orchestration_fallback ? "warn" : "good"}
                    />
                    <StatRow
                      label="Provider call attempted"
                      value={result.provider.call_attempted ? "yes" : "no"}
                      tone={result.provider.call_attempted ? "info" : "neutral"}
                    />
                    <StatRow
                      label="Verification profile"
                      value={result.verification_profile}
                      tone={result.verification_profile === "trusted_exact" ? "good" : "neutral"}
                    />
                    <StatRow
                      label="Tokens in / out"
                      value={`${result.initial.tokens_in ?? "—"} / ${result.initial.tokens_out ?? "—"}`}
                    />
                    <StatRow label="Trace nodes" value={String(result.trace.length)} />
                    <StatRow
                      label="Node sequence"
                      value={result.node_sequence.length > 0 ? result.node_sequence.join(" → ") : "—"}
                    />
                    <StatRow label="Spent (ledger)" value={formatUsd(result.budget.spent_usd)} />
                    <StatRow
                      label="Budget violation"
                      value={result.final.budget_violation ? "yes" : "no"}
                      tone={result.final.budget_violation ? "bad" : "good"}
                    />
                  </div>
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
