import { AlertIcon, DecisionIcon, EmptyIcon, PlayIcon } from "../components/icons";
import {
  ActionPill,
  Badge,
  EmptyState,
  KeyValue,
  PageHeader,
  Panel,
  StatRow,
} from "../components/ui";
import { formatMilliseconds, formatPercent, formatRatio, formatUsd, humanize, safeStringify } from "../lib/format";
import { viewHref } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";

export function DecisionInspectorPage() {
  const { currentRun, runs } = useDashboard();
  const run = currentRun ?? runs[0] ?? null;

  if (!run) {
    return (
      <>
        <PageHeader
          eyebrow="Policy / explanation"
          title="Decision Inspector"
          description="Exact controller output: chosen action, alternatives, evidence and provenance."
        />
        <Panel>
          <EmptyState
            title="No decision to inspect"
            description="Run a scenario first. The inspector never invents a decision."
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
  const decision = payload.decision;
  const evidence = payload.challenge?.evidence ?? null;
  const nonAuthoritativePass =
    evidence !== null &&
    evidence.status === "pass" &&
    evidence.authoritative === false;
  const authoritativePass =
    evidence !== null &&
    evidence.status === "pass" &&
    evidence.authoritative === true;

  return (
    <>
      <PageHeader
        eyebrow={`${run.scenarioId ?? "custom"} / ${payload.orchestration_effective}`}
        title="Decision Inspector"
        description="Values are the controller's own output. Utility is not a probability and a verifier score is not confidence."
        actions={<ActionPill action={payload.final.action} />}
      />

      {nonAuthoritativePass && (
        <div className="critical-strip" role="note">
          <AlertIcon width={18} height={18} />
          <div>
            <strong>Non-authoritative checker PASS</strong>
            <span>
              The math checker agreed with the extracted answer, but it is not an
              authoritative verifier. This is evidence, not proof of correctness.
            </span>
          </div>
        </div>
      )}

      {authoritativePass && (
        <div className="critical-strip" role="note">
          <AlertIcon width={18} height={18} />
          <div>
            <strong>Authoritative checker PASS</strong>
            <span>
              A trusted exact checker established this PASS within its supported
              domain. The outcome still records proof=false and no calibrated
              correctness claim.
            </span>
          </div>
        </div>
      )}

      <div className="grid-2">
        <Panel title="Final decision" subtitle="Emitted by the existing post-challenge policy.">
          <div className="decision-hero">
            <ActionPill action={payload.final.action} />
            <div>
              <span className="mini-label">Reason</span>
              <strong className="mono">{payload.final.reason}</strong>
            </div>
          </div>
          <dl className="kv-grid">
            <KeyValue label="Challenges used">{payload.final.challenges_used}</KeyValue>
            <KeyValue label="Degraded run">
              {payload.final.degraded ? "yes" : "no"}
            </KeyValue>
            <KeyValue label="Controller degraded">
              {payload.final.controller_degraded ? "yes" : "no"}
            </KeyValue>
            <KeyValue label="Budget violation">
              {payload.final.budget_violation ? "yes" : "no"}
            </KeyValue>
            <KeyValue label="Proof">{payload.final.proof ? "yes" : "no"}</KeyValue>
            <KeyValue label="Verification authoritative">
              {payload.final.verification_authoritative ? "yes" : "no"}
            </KeyValue>
          </dl>
          <div className="answer-block">
            <span className="mini-label">
              {payload.final.answer_text ? "Returned answer" : "Answer withheld"}
            </span>
            <p className={payload.final.answer_text ? "answer-text" : "answer-text muted"}>
              {payload.final.answer_text ?? "No answer emitted for this final action."}
            </p>
          </div>
        </Panel>

        <Panel
          title="Adaptive decision"
          subtitle="One controller invocation. MAY accept, challenge or abstain."
          action={
            decision ? (
              <Badge tone={decision.degraded ? "warn" : "good"}>
                {decision.degraded ? "degraded priors" : "ok"}
              </Badge>
            ) : undefined
          }
        >
          {!decision ? (
            <div className="empty-inline">
              <EmptyIcon width={20} height={20} />
              <span>No adaptive decision was recorded for this episode.</span>
            </div>
          ) : (
            <div className="stack">
              <div className="decision-hero">
                <ActionPill action={decision.chosen_action} />
                <div>
                  <span className="mini-label">Terminal reason</span>
                  <strong className="mono">{decision.terminal_reason}</strong>
                </div>
              </div>
              <dl className="kv-grid">
                <KeyValue label="Policy version">{decision.policy_version}</KeyValue>
                <KeyValue label="Challenger">
                  {decision.challenger
                    ? `${decision.challenger}@${decision.challenger_version}`
                    : "—"}
                </KeyValue>
                <KeyValue label="Budget exhausted">
                  {decision.budget_exhausted ? "yes" : "no"}
                </KeyValue>
                <KeyValue label="Degraded">{decision.degraded ? "yes" : "no"}</KeyValue>
              </dl>
              {decision.degraded_reasons.length > 0 && (
                <div>
                  <span className="mini-label">Degraded reasons</span>
                  <ul className="reason-list">
                    {decision.degraded_reasons.map((reason) => (
                      <li key={reason} className="mono">
                        {reason}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </Panel>
      </div>

      {decision && (
        <Panel
          title="Candidate comparison"
          subtitle="Expected utility is a policy score. It is not a calibrated success probability."
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Action</th>
                  <th>Utility</th>
                  <th>Net gain</th>
                  <th>Feasible</th>
                  <th>Est. cost</th>
                  <th>Est. latency</th>
                  <th>Challenger</th>
                  <th>Detail</th>
                </tr>
              </thead>
              <tbody>
                {decision.candidates.map((candidate) => (
                  <tr
                    key={candidate.action}
                    className={candidate.action === decision.chosen_action ? "row-active" : ""}
                  >
                    <td>
                      <ActionPill action={candidate.action} />
                    </td>
                    <td className="mono">{formatRatio(candidate.expected_utility)}</td>
                    <td className="mono">
                      {candidate.net_gain_over_best_now === null
                        ? "—"
                        : formatRatio(candidate.net_gain_over_best_now)}
                    </td>
                    <td>
                      {candidate.feasible ? (
                        <Badge tone="good">feasible</Badge>
                      ) : (
                        <Badge tone="bad">{candidate.infeasible_reason ?? "infeasible"}</Badge>
                      )}
                    </td>
                    <td className="mono">{formatUsd(candidate.estimated_cost_usd)}</td>
                    <td className="mono">{formatMilliseconds(candidate.estimated_latency_ms)}</td>
                    <td className="mono">
                      {candidate.challenger
                        ? `${candidate.challenger}@${candidate.challenger_version}`
                        : "—"}
                    </td>
                    <td>
                      {Object.keys(candidate.detail).length > 0 ? (
                        <details>
                          <summary className="text-link">view</summary>
                          <pre className="json-block json-block-inline">
                            {safeStringify(candidate.detail)}
                          </pre>
                        </details>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      <div className="grid-2">
        <Panel title="Post-challenge policy" subtitle="Existing policy, unchanged by the dashboard.">
          {!payload.post_challenge ? (
            <div className="empty-inline">
              <EmptyIcon width={20} height={20} />
              <span>No post-challenge output for this run.</span>
            </div>
          ) : (
            <div className="stack">
              <div className="decision-hero">
                <ActionPill action={payload.post_challenge.action} />
                <strong className="mono">{payload.post_challenge.reason}</strong>
              </div>
              <StatRow label="Verification" value={humanize(payload.post_challenge.verification_status)} />
              <StatRow label="Accept utility" value={formatRatio(payload.post_challenge.accept_utility)} />
              <StatRow label="Abstain utility" value={formatRatio(payload.post_challenge.abstain_utility)} />
              <StatRow label="Acceptance basis" value={humanize(payload.post_challenge.acceptance_basis)} />
              <StatRow
                label="Proof"
                value={payload.post_challenge.proof ? "yes" : "no"}
                tone={payload.post_challenge.proof ? "good" : "warn"}
              />
              <StatRow
                label="Authoritative"
                value={payload.post_challenge.verification_authoritative ? "yes" : "no"}
                tone={payload.post_challenge.verification_authoritative ? "good" : "warn"}
              />
              <ul className="reason-list">
                {payload.post_challenge.notes.map((note) => (
                  <li key={note} className="mono">
                    {note}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Panel>

        <Panel
          title="Evidence attached"
          subtitle="Verification evidence, with score type and authority."
          action={
            evidence ? (
              <Badge tone={evidence.authoritative ? "good" : "warn"}>
                {evidence.authoritative ? "authoritative" : "non-authoritative"}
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
              <div className="decision-hero">
                <DecisionIcon width={20} height={20} />
                <div>
                  <span className="mini-label">Status</span>
                  <strong>{humanize(evidence.status)}</strong>
                </div>
                <div>
                  <span className="mini-label">Score</span>
                  <strong className="mono">
                    {evidence.score === null ? "—" : formatPercent(evidence.score)}
                  </strong>
                </div>
              </div>
              <StatRow label="Challenger" value={evidence.challenger} />
              <StatRow label="Score type" value={humanize(evidence.score_type)} />
              <StatRow
                label="Authoritative"
                value={evidence.authoritative ? "yes" : "no"}
                tone={evidence.authoritative ? "good" : "warn"}
              />
              <StatRow label="Checker cost (local fixture)" value={formatUsd(evidence.cost_usd)} />
              <StatRow label="Checker latency (local)" value={formatMilliseconds(evidence.latency_ms)} />
              <details>
                <summary className="text-link">Evidence detail</summary>
                <pre className="json-block">{safeStringify(evidence.detail)}</pre>
              </details>
            </div>
          )}
        </Panel>
      </div>

      <Panel title="Controller provenance" subtitle="Priors and assumptions recorded by the decision engine.">
        <pre className="json-block">{safeStringify(decision?.provenance ?? {})}</pre>
      </Panel>
    </>
  );
}
