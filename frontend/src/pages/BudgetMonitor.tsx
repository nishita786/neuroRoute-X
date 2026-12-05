import { EmptyIcon, PlayIcon } from "../components/icons";
import {
  Badge,
  EmptyState,
  PageHeader,
  Panel,
  ProgressBar,
  StatRow,
} from "../components/ui";
import { formatMilliseconds, formatUsd, humanize } from "../lib/format";
import { viewHref } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";

export function BudgetMonitorPage() {
  const { currentRun, runs } = useDashboard();
  const run = currentRun ?? runs[0] ?? null;

  if (!run) {
    return (
      <>
        <PageHeader
          eyebrow="Accounting / ledger"
          title="Budget Monitor"
          description="Configured budget, reservations, measured settlement, and overspend flags."
        />
        <Panel>
          <EmptyState
            title="No ledger to display"
            description="Run a scenario to populate budget accounting."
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
  const budget = payload.budget;
  const gemini = payload.provider.effective === "gemini";
  const spentRatio = budget.max_usd > 0 ? budget.spent_usd / budget.max_usd : 0;
  const overspend = payload.final.budget_violation || budget.spent_usd > budget.max_usd;

  return (
    <>
      <PageHeader
        eyebrow={`${run.scenarioId ?? "custom"} / ledger`}
        title="Budget Monitor"
        description={
          gemini
            ? "Budget values are the ledger's own accounting. Gemini usage is measured under the configured free-tier zero-price policy; challenge cost and latency remain local fixtures. Billing is disabled."
            : "Budget values are the ledger's own fixture accounting. Provider cost and latency are configured mock fixtures, not real billing."
        }
        actions={
          <Badge tone={overspend ? "bad" : "good"}>
            {overspend ? "overspend detected" : "within budget"}
          </Badge>
        }
      />

      <div className="metric-grid">
        <div className="metric-card metric-info">
          <span className="metric-label">Configured cap</span>
          <span className="metric-value">{formatUsd(budget.max_usd)}</span>
          <span className="metric-hint">USD · hard filter</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Reconciled spent</span>
          <span className="metric-value">{formatUsd(budget.spent_usd)}</span>
          <span className="metric-hint">{formatMilliseconds(budget.spent_ms)} wall clock</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Reserved</span>
          <span className="metric-value">{formatUsd(budget.reserved_usd)}</span>
          <span className="metric-hint">{formatMilliseconds(budget.reserved_ms)} reserved</span>
        </div>
        <div className={`metric-card ${overspend ? "metric-bad" : "metric-good"}`}>
          <span className="metric-label">Remaining</span>
          <span className="metric-value">{formatUsd(budget.remaining_usd)}</span>
          <span className="metric-hint">{formatMilliseconds(budget.remaining_ms)} left</span>
        </div>
      </div>

      <div className="grid-2">
        <Panel title="USD consumption" subtitle="Spent against the configured cap; reserved funds are separate.">
          <div className="stack">
            <div className="budget-head">
              <span className="mono">
                {formatUsd(budget.spent_usd)} / {formatUsd(budget.max_usd)}
              </span>
              <span className="mono">{budget.max_usd > 0 ? `${(spentRatio * 100).toFixed(2)}%` : "—"}</span>
            </div>
            <ProgressBar
              value={budget.spent_usd}
              max={budget.max_usd}
              tone={overspend ? "bad" : "info"}
              label="USD spent against cap"
            />
            <div className="budget-head">
              <span className="mono">
                reserved {formatUsd(budget.reserved_usd)}
              </span>
              <span className="muted">open reservations: {budget.open_reservation_ids.length}</span>
            </div>
            <ProgressBar
              value={budget.reserved_usd}
              max={Math.max(budget.max_usd - budget.spent_usd, budget.reserved_usd, 0.000001)}
              tone="warn"
              label="Reserved against remaining budget"
            />
            <p className="fine-print">{budget.provenance}</p>
          </div>
        </Panel>

        <Panel title="Latency ledger" subtitle="Budget wall-clock, not model inference latency.">
          <div className="stack">
            <div className="budget-head">
              <span className="mono">
                {formatMilliseconds(budget.spent_ms)} / {formatMilliseconds(budget.max_ms)}
              </span>
              <span className="mono">
                {budget.max_ms > 0 ? `${((budget.spent_ms / budget.max_ms) * 100).toFixed(2)}%` : "—"}
              </span>
            </div>
            <ProgressBar
              value={budget.spent_ms}
              max={budget.max_ms}
              tone={budget.spent_ms > budget.max_ms ? "bad" : "info"}
              label="Budget milliseconds spent"
            />
            <StatRow label="Reserved ms" value={formatMilliseconds(budget.reserved_ms)} />
            <StatRow label="Remaining ms" value={formatMilliseconds(budget.remaining_ms)} />
            <p className="fine-print">
              Trace node durations on the Execution Graph page are a different
              measurement: wall-clock around each graph node.
            </p>
          </div>
        </Panel>
      </div>

      <div className="grid-2">
        <Panel
          title="Configured estimates vs measured settlement"
          subtitle="Separate columns on purpose. The estimate is never overwritten by the actual."
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Estimate (configured)</th>
                  <th>Measured (ledger)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Initial inference</td>
                  <td className="mono">
                    {formatUsd(payload.initial.estimate.usd)} /{" "}
                    {formatMilliseconds(payload.initial.estimate.latency_ms)}
                  </td>
                  <td className="mono">
                    {payload.initial.actual
                      ? `${formatUsd(payload.initial.actual.usd)} / ${formatMilliseconds(payload.initial.actual.latency_ms)}`
                      : "—"}
                  </td>
                </tr>
                <tr>
                  <td>Challenge</td>
                  <td className="mono">
                    {payload.challenge
                      ? `${formatUsd(payload.challenge.planning_cost.usd)} / ${formatMilliseconds(payload.challenge.planning_cost.latency_ms)}`
                      : "—"}
                  </td>
                  <td className="mono">
                    {payload.challenge?.actual_cost
                      ? `${formatUsd(payload.challenge.actual_cost.usd)} / ${formatMilliseconds(payload.challenge.actual_cost.latency_ms)}`
                      : "—"}
                  </td>
                </tr>
                <tr>
                  <td>Episode total</td>
                  <td className="mono">
                    {formatUsd(payload.cost.initial_estimate_usd)} /{" "}
                    {formatMilliseconds(payload.latency.initial_estimate_ms)}
                  </td>
                  <td className="mono">
                    {formatUsd(payload.cost.total_actual_usd)} /{" "}
                    {formatMilliseconds(payload.latency.total_ms)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="fine-print">
            {payload.cost.provenance}. {payload.latency.provenance}. Provider billing
            is disabled for this demo.
          </p>
        </Panel>

        <Panel title="Violations and reservations" subtitle="Directly from the final episode result.">
          <div className="stack">
            <StatRow
              label="Provider"
              value={`${payload.provider.name} · ${payload.provider.model}`}
            />
            <StatRow
              label="Provider call attempted"
              value={payload.provider.call_attempted ? "yes" : "no"}
              tone={payload.provider.call_attempted ? "info" : "neutral"}
            />
            <StatRow
              label="Free-tier pricing"
              value={
                payload.provider.free_tier === null
                  ? "not applicable"
                  : payload.provider.free_tier
                    ? "yes"
                    : "no"
              }
            />
            <StatRow
              label="Budget violation"
              value={payload.final.budget_violation ? "yes" : "no"}
              tone={payload.final.budget_violation ? "bad" : "good"}
            />
            <StatRow label="Violation USD" value={formatUsd(payload.final.budget_violation_usd)} />
            <StatRow label="Violation ms" value={formatMilliseconds(payload.final.budget_violation_ms)} />
            <StatRow
              label="Reconciled actual USD"
              value={formatUsd(payload.cost.total_actual_usd)}
            />
            <StatRow
              label="Configured estimate USD"
              value={formatUsd(payload.cost.initial_estimate_usd)}
            />
            <StatRow
              label="Open reservations"
              value={
                payload.final.open_reservation_ids.length > 0
                  ? payload.final.open_reservation_ids.join(", ")
                  : "none"
              }
              tone={payload.final.open_reservation_ids.length > 0 ? "warn" : "good"}
            />
            {payload.challenge && (
              <>
                <StatRow label="Challenge budget status" value={humanize(payload.challenge.budget_status)} />
                <StatRow label="Challenge overspend USD" value={formatUsd(payload.challenge.overspend_usd)} />
                <StatRow label="Challenge overspend ms" value={formatMilliseconds(payload.challenge.overspend_ms)} />
                <StatRow
                  label="Challenge deadline exceeded"
                  value={payload.challenge.deadline_exceeded ? "yes" : "no"}
                  tone={payload.challenge.deadline_exceeded ? "bad" : "good"}
                />
              </>
            )}
            {!payload.challenge && (
              <div className="empty-inline">
                <EmptyIcon width={20} height={20} />
                <span>No challenge was executed, so there is no challenge settlement.</span>
              </div>
            )}
          </div>
        </Panel>
      </div>
    </>
  );
}
