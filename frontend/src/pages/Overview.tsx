import { viewHref } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";
import {
  ADAPTIVE_STRATEGY_ID,
  accuracyCiAvailable,
  findAdaptiveSummary,
} from "../lib/evaluation";
import {
  formatClock,
  formatInteger,
  formatMilliseconds,
  formatPercent,
  formatUsd,
  humanize,
} from "../lib/format";
import { ActionPill, Badge, FixtureBadge, MetricCard, PageHeader, Panel, ProgressBar, StatRow } from "../components/ui";
import { AlertIcon, ArrowIcon, EmptyIcon } from "../components/icons";

export function OverviewPage() {
  const { runs, currentRun, evaluation, evaluationLoading, runError } = useDashboard();
  const lastRun = currentRun ?? runs[0] ?? null;
  const adaptive = findAdaptiveSummary(evaluation?.summary ?? null);
  const budget = lastRun?.payload.budget ?? null;
  const gemini = lastRun?.payload.provider.effective === "gemini";

  const chosenCounts = countActions(
    runs.map((run) => run.payload.decision?.chosen_action ?? "unknown"),
  );
  const finalCounts = countActions(runs.map((run) => run.payload.final.action));

  return (
    <>
      <PageHeader
        eyebrow="Control room / session"
        title="Overview"
        description="Live posture for this browser session. Every number below comes from an API response; nothing is estimated client-side."
        actions={
          <a className="button button-primary" href={viewHref("lab")}>
            Open Scenario Lab
            <ArrowIcon width={15} height={15} />
          </a>
        }
      />

      {runError && (
        <div className="inline-alert">
          <AlertIcon width={16} height={16} />
          {runError}
        </div>
      )}

      <div className="metric-grid">
        <MetricCard
          label="Session runs"
          value={formatInteger(runs.length)}
          hint="In-memory; resets on reload"
        />
        <MetricCard
          label="Current scenario"
          value={currentRun?.scenarioId ?? "—"}
          hint={currentRun?.scenarioLabel ?? "Run a scenario to populate"}
        />
        <MetricCard
          label="Final action"
          value={<ActionPill action={lastRun?.payload.final.action} />}
          hint={lastRun ? humanize(lastRun.payload.final.reason) : "No run selected"}
        />
        <MetricCard
          label="Latest spend"
          value={budget ? formatUsd(budget.spent_usd) : "—"}
          hint={budget ? `max ${formatUsd(budget.max_usd)} · reserved ${formatUsd(budget.reserved_usd)}` : "No budget yet"}
        />
      </div>

      <div className="grid-2">
        <Panel
          title="Decision distribution"
          subtitle="Chosen controller action and final emitted action across session runs."
        >
          {runs.length === 0 ? (
            <div className="empty-inline">
              <EmptyIcon width={22} height={22} />
              <span>No runs yet. The distribution appears after the first scenario.</span>
            </div>
          ) : (
            <div className="distribution-grid">
              <div>
                <h3 className="mini-heading">Controller chose</h3>
                <ActionBars counts={chosenCounts} total={runs.length} />
              </div>
              <div>
                <h3 className="mini-heading">Final action</h3>
                <ActionBars counts={finalCounts} total={runs.length} />
              </div>
            </div>
          )}
        </Panel>

        <Panel
          title="Budget consumption"
          subtitle={
            gemini
              ? "Ledger from the latest selected run. Gemini free-tier pricing; challenge cost remains a local fixture. Not billing."
              : "Ledger from the latest selected run. Mock fixture accounting, not billing."
          }
        >
          {!budget ? (
            <div className="empty-inline">
              <EmptyIcon width={22} height={22} />
              <span>No budget record until a scenario runs.</span>
            </div>
          ) : (
            <div className="stack">
              <ProgressBar
                value={budget.spent_usd}
                max={budget.max_usd}
                tone={budget.spent_usd > budget.max_usd ? "bad" : "info"}
                label="Spent against configured budget"
              />
              <StatRow label="Configured cap" value={formatUsd(budget.max_usd)} />
              <StatRow label="Spent (ledger)" value={formatUsd(budget.spent_usd)} />
              <StatRow label="Reserved" value={formatUsd(budget.reserved_usd)} />
              <StatRow
                label="Remaining"
                value={formatUsd(budget.remaining_usd)}
                tone={budget.remaining_usd < 0 ? "bad" : "good"}
              />
              <p className="fine-print">{budget.provenance}</p>
            </div>
          )}
        </Panel>
      </div>

      <div className="grid-2">
        <Panel
          title="Evaluation summary"
          subtitle="Read from existing Phase 4 artifacts. Deterministic fixtures, not live model results."
          action={<FixtureBadge />}
        >
          {evaluationLoading ? (
            <p className="muted">Loading evaluation artifacts…</p>
          ) : !evaluation?.available || !adaptive ? (
            <div className="empty-inline">
              <EmptyIcon width={22} height={22} />
              <span>No evaluation summary artifact is available on this host.</span>
            </div>
          ) : (
            <div className="stack">
              <div className="eval-headline">
                <div>
                  <span className="mini-label">Strategy</span>
                  <strong className="mono">{ADAPTIVE_STRATEGY_ID}</strong>
                </div>
                <Badge tone="info">n = {formatInteger(adaptive.metrics.n_queries)}</Badge>
              </div>
              <div className="metric-grid metric-grid-compact">
                <MetricCard
                  label="Graded accuracy"
                  value={formatPercent(adaptive.metrics.accuracy)}
                  hint={`${adaptive.metrics.n_correct}/${adaptive.metrics.n_graded} graded`}
                />
                <MetricCard
                  label="Graded coverage"
                  value={formatPercent(adaptive.metrics.graded_coverage)}
                  hint="Answers with a grade"
                />
                <MetricCard
                  label="Cost / query"
                  value={formatUsd(adaptive.metrics.cost_per_query)}
                  hint="Fixture cost"
                />
                <MetricCard
                  label="Latency p50"
                  value={formatMilliseconds(adaptive.metrics.latency_p50_ms)}
                  hint="Fixture latency"
                />
              </div>
              <p className="fine-print">
                {accuracyCiAvailable(adaptive)
                  ? "A confidence interval is present in the artifact."
                  : "No confidence interval is reported for this sample; none is invented here."}
              </p>
            </div>
          )}
        </Panel>

        <Panel
          title="Recent runs"
          subtitle="Newest first. Select a run to inspect it across every page."
        >
          {runs.length === 0 ? (
            <div className="empty-inline">
              <EmptyIcon width={22} height={22} />
              <span>No episodes recorded in this session.</span>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Scenario</th>
                    <th>Provider</th>
                    <th>Mode</th>
                    <th>Final</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {runs.slice(0, 6).map((run) => (
                    <tr key={run.id} className={currentRun?.id === run.id ? "row-active" : ""}>
                      <td className="mono">{formatClock(run.startedAt)}</td>
                      <td>{run.scenarioId ?? "custom"}</td>
                      <td>
                        <Badge tone={run.payload.provider.effective === "gemini" ? "info" : "neutral"}>
                          {run.payload.provider.effective}
                        </Badge>
                      </td>
                      <td>
                        <Badge tone={run.payload.graph_executed ? "info" : "neutral"}>
                          {run.orchestration}
                        </Badge>
                      </td>
                      <td>
                        <ActionPill action={run.payload.final.action} />
                      </td>
                      <td className="cell-right">
                        <a className="text-link" href={viewHref("graph")}>
                          inspect
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </>
  );
}

function countActions(actions: string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const action of actions) {
    counts[action] = (counts[action] ?? 0) + 1;
  }
  return counts;
}

function ActionBars({ counts, total }: { counts: Record<string, number>; total: number }) {
  const order = ["accept", "challenge", "abstain", "unknown"];
  return (
    <div className="stack stack-tight">
      {order.map((action) => {
        const count = counts[action] ?? 0;
        const share = total > 0 ? count / total : 0;
        return (
          <div className="action-bar" key={action}>
            <div className="action-bar-head">
              <span>{humanize(action)}</span>
              <span className="mono">
                {count} · {formatPercent(share, 0)}
              </span>
            </div>
            <ProgressBar value={count} max={Math.max(total, 1)} tone={actionTone(action)} />
          </div>
        );
      })}
    </div>
  );
}

function actionTone(action: string): "good" | "warn" | "info" | "neutral" {
  if (action === "accept") return "good";
  if (action === "challenge") return "info";
  if (action === "abstain") return "warn";
  return "neutral";
}
