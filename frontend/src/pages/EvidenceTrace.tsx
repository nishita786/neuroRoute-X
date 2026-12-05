import { AlertIcon, EmptyIcon, EvidenceIcon, PlayIcon } from "../components/icons";
import {
  Badge,
  EmptyState,
  KeyValue,
  PageHeader,
  Panel,
  StatRow,
} from "../components/ui";
import { formatMilliseconds, formatPercent, formatUsd, humanize, safeStringify } from "../lib/format";
import { viewHref } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";

export function EvidenceTracePage() {
  const { currentRun, runs } = useDashboard();
  const run = currentRun ?? runs[0] ?? null;

  if (!run) {
    return (
      <>
        <PageHeader
          eyebrow="Verification / provenance"
          title="Evidence Trace"
          description="Challenger output, evidence items, and the provenance needed to interpret them."
        />
        <Panel>
          <EmptyState
            title="No evidence to inspect"
            description="Run a scenario. Evidence items are emitted only by a challenger that actually ran."
            action={
              <a className="button button-primary" href={viewHref("lab")}>
                <PlayIcon width={15} height={15} />
                Run a scenario
              </a>
            }
          />
        </Panel>
      </>
    );
  }

  const { payload } = run;
  const challenge = payload.challenge;
  const evidence = challenge?.evidence ?? null;
  const nonAuthoritativePass =
    evidence?.status === "pass" && evidence.authoritative === false;
  const authoritativePass =
    evidence?.status === "pass" && evidence.authoritative === true;

  return (
    <>
      <PageHeader
        eyebrow={`${run.scenarioId ?? "custom"} / evidence`}
        title="Evidence Trace"
        description="A checker signal is evidence. Authoritative means a trusted exact checker verdict within its supported domain — still not a calibrated probability or formal proof."
        actions={
          evidence ? (
            <Badge tone={evidence.authoritative ? "good" : "warn"}>
              {evidence.authoritative ? "authoritative" : "non-authoritative"}
            </Badge>
          ) : undefined
        }
      />

      {nonAuthoritativePass && (
        <div className="critical-strip" role="note">
          <AlertIcon width={18} height={18} />
          <div>
            <strong>Checker PASS is not proof</strong>
            <span>
              The math checker returned PASS with score type{" "}
              <span className="mono">{evidence.score_type}</span> and{" "}
              <span className="mono">authoritative=false</span>. The final action
              may accept the answer, but this artifact does not establish
              correctness.
            </span>
          </div>
        </div>
      )}

      {authoritativePass && (
        <div className="critical-strip" role="note">
          <AlertIcon width={18} height={18} />
          <div>
            <strong>Authoritative checker PASS (supported domain)</strong>
            <span>
              A trusted exact checker established this PASS within its supported
              arithmetic domain. It remains evidence with provenance, not a
              calibrated probability or formal proof.
            </span>
          </div>
        </div>
      )}

      <div className="grid-2">
        <Panel
          title="Challenge invocation"
          subtitle="Whether a challenger ran, and what the executor reported."
          action={
            challenge ? (
              <Badge tone={challenge.invoked ? "info" : "warn"}>
                {challenge.invoked ? "invoked" : "not invoked"}
              </Badge>
            ) : undefined
          }
        >
          {!challenge ? (
            <div className="stack">
              <div className="empty-inline">
                <EmptyIcon width={20} height={20} />
                <span>No challenge was executed for this episode.</span>
              </div>
              <StatRow label="Controller action" value={humanize(payload.decision?.chosen_action ?? "—")} />
              <StatRow label="Terminal reason" value={humanize(payload.decision?.terminal_reason ?? "—")} />
              <p className="fine-print">
                The controller abstained before verification. No evidence item is
                synthesized for a checker that did not run.
              </p>
            </div>
          ) : (
            <div className="stack">
              <div className="decision-hero">
                <EvidenceIcon width={20} height={20} />
                <div>
                  <span className="mini-label">Challenger</span>
                  <strong className="mono">
                    {challenge.challenger}@{challenge.challenger_version}
                  </strong>
                </div>
                <div>
                  <span className="mini-label">Verification status</span>
                  <strong>{humanize(challenge.verification_status)}</strong>
                </div>
              </div>
              <dl className="kv-grid">
                <KeyValue label="Invoked">{challenge.invoked ? "yes" : "no"}</KeyValue>
                <KeyValue label="Verdict">{humanize(challenge.verdict)}</KeyValue>
                <KeyValue label="Verdict reason">{humanize(challenge.verdict_reason)}</KeyValue>
                <KeyValue label="Budget status">{humanize(challenge.budget_status)}</KeyValue>
                <KeyValue label="Deadline exceeded">
                  {challenge.deadline_exceeded ? "yes" : "no"}
                </KeyValue>
                <KeyValue label="Overspend USD">{formatUsd(challenge.overspend_usd)}</KeyValue>
                <KeyValue label="Overspend ms">{formatMilliseconds(challenge.overspend_ms)}</KeyValue>
                <KeyValue label="Reservation open">
                  {challenge.reservation_is_open ? "yes" : "no"}
                </KeyValue>
              </dl>
              {challenge.failure && (
                <div className="state-block state-error state-compact">
                  <AlertIcon width={18} height={18} />
                  <strong>{humanize(challenge.failure.code)}</strong>
                  <span>{challenge.failure.message}</span>
                  <span className="mono">
                    timed_out={String(challenge.failure.timed_out)} · discarded_verdict=
                    {challenge.failure.discarded_verdict ?? "—"}
                  </span>
                </div>
              )}
            </div>
          )}
        </Panel>

        <Panel
          title="Evidence item"
          subtitle="Registry projection. Score type is explicit; it is not a calibrated probability."
          action={
            evidence ? (
              <Badge tone={evidence.authoritative ? "good" : "warn"}>
                {evidence.score_type}
              </Badge>
            ) : undefined
          }
        >
          {!evidence ? (
            <div className="empty-inline">
              <EmptyIcon width={20} height={20} />
              <span>No evidence item was produced.</span>
            </div>
          ) : (
            <div className="stack">
              <div className="evidence-hero">
                <div>
                  <span className="mini-label">Status</span>
                  <strong className={`evidence-status evidence-${evidence.status}`}>
                    {humanize(evidence.status)}
                  </strong>
                </div>
                <div>
                  <span className="mini-label">Verifier score</span>
                  <strong className="mono">
                    {evidence.score === null ? "—" : formatPercent(evidence.score)}
                  </strong>
                </div>
                <div>
                  <span className="mini-label">Authoritative</span>
                  <strong className={evidence.authoritative ? "text-good" : "text-warn"}>
                    {evidence.authoritative ? "yes" : "no"}
                  </strong>
                </div>
              </div>
              <StatRow label="Challenger" value={evidence.challenger} />
              <StatRow label="Score type" value={evidence.score_type} />
              <StatRow label="Checker cost (local fixture)" value={formatUsd(evidence.cost_usd)} />
              <StatRow label="Checker latency (local)" value={formatMilliseconds(evidence.latency_ms)} />
              <div>
                <span className="mini-label">Evidence detail</span>
                <pre className="json-block">{safeStringify(evidence.detail)}</pre>
              </div>
            </div>
          )}
        </Panel>
      </div>

      <Panel
        title="Checker registry at run time"
        subtitle="Availability and planning estimates recorded by the existing registry."
      >
        {payload.checkers.length === 0 ? (
          <div className="empty-inline">
            <EmptyIcon width={20} height={20} />
            <span>The registry returned no checker statuses for this task type.</span>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Challenger</th>
                  <th>Task</th>
                  <th>Availability</th>
                  <th>Reason</th>
                  <th>Planning USD</th>
                  <th>Planning latency</th>
                  <th>Cost basis</th>
                  <th>Latency basis</th>
                </tr>
              </thead>
              <tbody>
                {payload.checkers.map((checker) => (
                  <tr key={`${checker.challenger}-${checker.challenger_version}`}>
                    <td className="mono">
                      {checker.challenger}@{checker.challenger_version}
                    </td>
                    <td>{checker.task_type}</td>
                    <td>
                      <Badge tone={checker.availability === "available" ? "good" : "warn"}>
                        {checker.availability}
                      </Badge>
                    </td>
                    <td className="mono">{checker.availability_reason ?? "—"}</td>
                    <td className="mono">{formatUsd(checker.planning_cost.usd)}</td>
                    <td className="mono">{formatMilliseconds(checker.planning_cost.latency_ms)}</td>
                    <td className="mono">{checker.cost_basis}</td>
                    <td className="mono">{checker.latency_basis}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title="Decision provenance"
        subtitle="Priors, degraded reasons, and guard status recorded by the controller."
      >
        <pre className="json-block">{safeStringify(payload.decision?.provenance ?? {})}</pre>
      </Panel>

      <div className="notice-strip">
        <AlertIcon width={15} height={15} />
        No network retrieval, candidate-code execution, or live model call is part
        of this evidence path.
      </div>
    </>
  );
}
