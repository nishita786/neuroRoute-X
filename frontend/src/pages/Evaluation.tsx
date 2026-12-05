import type * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { AccuracyCi, EvalStrategySummary } from "../api/types";
import { EmptyIcon, EvaluationIcon } from "../components/icons";
import { Badge, EmptyState, ErrorNotice, FixtureBadge, LoadingBlock, PageHeader, Panel } from "../components/ui";
import {
  accuracyCiAvailable,
  findAdaptiveSummary,
  isRealProviderEvaluation,
} from "../lib/evaluation";
import {
  formatDate,
  formatInteger,
  formatMilliseconds,
  formatPercent,
  formatUsd,
} from "../lib/format";
import { useDashboard } from "../state/DashboardContext";

const ACCENT = "#58d5c0";
const BLUE = "#6ea8fe";
const VIOLET = "#b9a7ff";
const AMBER = "#e8b36a";

const SHORT_NAMES: Record<string, string> = {
  neuroroute_adaptive_challenge_v1: "adaptive (mock)",
  provider_adaptive_challenge_v1: "adaptive (provider)",
  provider_initial_no_challenge_v1: "provider initial",
  provider_fixed_trusted_verification_v1: "fixed trusted",
  always_cheap: "always cheap",
  confidence_threshold: "confidence",
};

function shortName(strategyId: string): string {
  return SHORT_NAMES[strategyId] ?? strategyId;
}

export function EvaluationPage() {
  const {
    evaluation,
    evaluationError,
    evaluationLoading,
    selectEvaluationRun,
  } = useDashboard();

  const summary = evaluation?.summary ?? null;
  const adaptive = findAdaptiveSummary(summary);
  const realProvider = isRealProviderEvaluation(summary);
  const strategies = summary?.summaries ?? [];
  const chartData = strategies.map((strategy) => ({
    name: shortName(strategy.strategy_id),
    accuracy: strategy.metrics.accuracy ?? 0,
    graded_coverage: strategy.metrics.graded_coverage ?? 0,
    cost_coverage: strategy.metrics.cost_coverage ?? 0,
    cost_per_query: strategy.metrics.cost_per_query ?? 0,
    latency_p50_ms: strategy.metrics.latency_p50_ms ?? 0,
    latency_p95_ms: strategy.metrics.latency_p95_ms ?? 0,
    n_queries: strategy.metrics.n_queries,
    n_graded: strategy.metrics.n_graded,
  }));

  return (
    <>
      <PageHeader
        eyebrow="Evaluation / artifacts"
        title="Evaluation"
        description={
          realProvider
            ? "Charts read a real-provider evaluation artifact verbatim. Mock and provider strategies remain separate; their aggregates are never combined."
            : "Charts read existing evaluation summaries. They describe deterministic fixtures, not live-model performance."
        }
        actions={realProvider ? <Badge tone="info">real provider artifact</Badge> : <FixtureBadge />}
      />

      {evaluationError && (
        <ErrorNotice title="Evaluation artifact unavailable" message={evaluationError} />
      )}

      {evaluationLoading ? (
        <Panel>
          <LoadingBlock label="Reading evaluation artifacts…" />
        </Panel>
      ) : !evaluation?.available || !summary ? (
        <Panel>
          <EmptyState
            title="No evaluation artifact available"
            description={`No readable summary.json was found under ${evaluation?.root ?? "artifacts"}. Generate a Phase 4 evaluation run, then reload.`}
          />
        </Panel>
      ) : (
        <>
          <div className="critical-strip critical-strip-warn" role="note">
            <EmptyIcon width={18} height={18} />
            <div>
              <strong>
                {realProvider ? "Real-provider evaluation artifact" : "Deterministic fixture results"}
              </strong>
              <span>
                {realProvider
                  ? "Values are read from the selected artifact. Provider and mock summaries stay separate by strategy and evidence source; unknown costs or latencies remain null rather than fabricated."
                  : "These values come from committed-format Phase 4 artifacts. They are not real-model measurements, and no confidence interval is invented for small samples."}
              </span>
            </div>
          </div>

          <Panel
            title="Artifact run"
            subtitle={`${summary.manifest.dataset.dataset_id} · ${summary.manifest.dataset.split} split · seed ${summary.manifest.seed}`}
            action={
              <select
                className="select"
                value={evaluation.selected ?? ""}
                onChange={(event) => selectEvaluationRun(event.target.value)}
                aria-label="Evaluation artifact run"
              >
                {evaluation.runs.map((runItem) => (
                  <option key={runItem.path} value={runItem.path}>
                    {runItem.path}
                  </option>
                ))}
              </select>
            }
          >
            <div className="kv-grid">
              <Meta label="Run id" value={summary.manifest.run_id} mono />
              <Meta label="Started" value={formatDate(summary.manifest.started_at)} />
              <Meta label="Counterfactual" value={summary.counterfactual_strategy_id} mono />
              <Meta label="Pairing complete" value={summary.paired_comparisons_complete ? "yes" : "no"} />
              <Meta label="Dataset version" value={summary.manifest.dataset.version} />
              <Meta
                label="Evidence sources"
                value={summary.evidence_sources_present.join(", ") || "—"}
              />
            </div>
            {adaptive && (
              <p className="fine-print">
                Adaptive strategy n = {formatInteger(adaptive.metrics.n_queries)} queries,{" "}
                {formatInteger(adaptive.metrics.n_graded)} graded. Accuracy is only
                over graded answers.
              </p>
            )}
          </Panel>

          <div className="grid-2">
            <ChartPanel
              title="Graded accuracy"
              subtitle="Higher is not automatically better when coverage is low."
              note="Bars are point estimates. CI bands are shown only when the artifact provides them."
            >
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={chartData} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid stroke="#233043" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" stroke="#8595ab" tickLine={false} axisLine={false} fontSize={12} />
                  <YAxis
                    domain={[0, 1]}
                    stroke="#8595ab"
                    tickLine={false}
                    axisLine={false}
                    fontSize={12}
                    tickFormatter={(value) => formatPercent(Number(value), 0)}
                  />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(value) => formatPercent(Number(value))}
                  />
                  <Bar dataKey="accuracy" name="accuracy" fill={ACCENT} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartPanel>

            <ChartPanel
              title="Coverage"
              subtitle="Graded coverage and cost coverage are different claims."
              note="A high accuracy with low graded coverage does not establish superiority."
            >
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={chartData} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid stroke="#233043" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" stroke="#8595ab" tickLine={false} axisLine={false} fontSize={12} />
                  <YAxis
                    domain={[0, 1]}
                    stroke="#8595ab"
                    tickLine={false}
                    axisLine={false}
                    fontSize={12}
                    tickFormatter={(value) => formatPercent(Number(value), 0)}
                  />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(value) => formatPercent(Number(value))}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="graded_coverage" name="graded coverage" fill={BLUE} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="cost_coverage" name="cost coverage" fill={VIOLET} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartPanel>

            <ChartPanel
              title="Cost per query"
              subtitle={
                realProvider
                  ? "Measured provider cost where reported (configured estimates are stored separately per case)."
                  : "Configured fixture cost, not provider billing."
              }
              note={
                realProvider
                  ? "Zero cost reflects the configured free-tier zero-price policy, not a billing guarantee."
                  : "Zero cost reflects the deterministic mock configuration."
              }
            >
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={chartData} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid stroke="#233043" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" stroke="#8595ab" tickLine={false} axisLine={false} fontSize={12} />
                  <YAxis stroke="#8595ab" tickLine={false} axisLine={false} fontSize={12} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(value) => formatUsd(Number(value))}
                  />
                  <Bar dataKey="cost_per_query" name="USD / query" fill={AMBER} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartPanel>

            <ChartPanel
              title="Latency"
              subtitle="Measured p50 and p95 from the evaluation artifact where reported."
              note="This is evaluation latency, not execution-graph node duration."
            >
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={chartData} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid stroke="#233043" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" stroke="#8595ab" tickLine={false} axisLine={false} fontSize={12} />
                  <YAxis stroke="#8595ab" tickLine={false} axisLine={false} fontSize={12} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(value) => formatMilliseconds(Number(value))}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="latency_p50_ms" name="p50" fill={ACCENT} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="latency_p95_ms" name="p95" fill={BLUE} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartPanel>
          </div>

          <Panel title="Strategy table" subtitle="Every metric below is read verbatim from the selected artifact.">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>n</th>
                    <th>Graded</th>
                    <th>Accuracy</th>
                    <th>CI</th>
                    <th>Graded cov.</th>
                    <th>Abstain</th>
                    <th>Verification (auth pass/fail)</th>
                    <th>Cost / query</th>
                    <th>p50</th>
                    <th>p95</th>
                  </tr>
                </thead>
                <tbody>
                  {strategies.map((strategy) => (
                    <tr
                      key={strategy.strategy_id}
                      className={strategy.strategy_id === adaptive?.strategy_id ? "row-active" : ""}
                    >
                      <td className="mono">{strategy.strategy_id}</td>
                      <td className="mono">{formatInteger(strategy.metrics.n_queries)}</td>
                      <td className="mono">{formatInteger(strategy.metrics.n_graded)}</td>
                      <td className="mono">{formatPercent(strategy.metrics.accuracy)}</td>
                      <td>
                        <CiCell strategy={strategy} />
                      </td>
                      <td className="mono">{formatPercent(strategy.metrics.graded_coverage)}</td>
                      <td className="mono">{formatPercent(strategy.metrics.abstention_rate)}</td>
                      <td
                        className="mono"
                        title={`pass=${strategy.metrics.n_verification_pass ?? "—"} fail=${strategy.metrics.n_verification_fail ?? "—"} inconclusive=${strategy.metrics.n_verification_inconclusive ?? "—"} unavailable=${strategy.metrics.n_verification_unavailable ?? "—"}`}
                      >
                        {strategy.metrics.n_verification_authoritative_pass !== undefined
                          ? `${formatInteger(strategy.metrics.n_verification_authoritative_pass ?? 0)} / ${formatInteger(strategy.metrics.n_verification_authoritative_fail ?? 0)}`
                          : "—"}
                      </td>
                      <td className="mono">{formatUsd(strategy.metrics.cost_per_query)}</td>
                      <td className="mono">{formatMilliseconds(strategy.metrics.latency_p50_ms)}</td>
                      <td className="mono">{formatMilliseconds(strategy.metrics.latency_p95_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          <div className="grid-2">
            <Panel title="Caveats recorded with the artifact" subtitle="Verbatim from the evaluation summary.">
              <ul className="reason-list reason-list-plain">
                {summary.caveats.map((caveat) => (
                  <li key={caveat}>{caveat}</li>
                ))}
              </ul>
            </Panel>
            <Panel title="Artifact limitations" subtitle="From the dashboard endpoint, not a performance claim.">
              <ul className="reason-list reason-list-plain">
                {evaluation.limitations.map((limitation) => (
                  <li key={limitation}>{limitation}</li>
                ))}
              </ul>
              <div className="inline-badges">
                <Badge tone="warn">no fabricated CIs</Badge>
                <Badge tone="warn">no best-strategy claim</Badge>
                <EvaluationIcon width={15} height={15} />
              </div>
            </Panel>
          </div>
        </>
      )}
    </>
  );
}

function ChartPanel({
  title,
  subtitle,
  note,
  children,
}: {
  title: string;
  subtitle: string;
  note: string;
  children: React.ReactNode;
}) {
  return (
    <Panel title={title} subtitle={subtitle}>
      {children}
      <p className="fine-print">{note}</p>
    </Panel>
  );
}

function Meta({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="kv">
      <dt>{label}</dt>
      <dd className={mono ? "mono" : undefined}>{value}</dd>
    </div>
  );
}

function CiCell({ strategy }: { strategy: EvalStrategySummary }) {
  const ci: AccuracyCi = strategy.metrics.accuracy_ci;
  if (!accuracyCiAvailable(strategy)) {
    return (
      <span className="muted" title={ci.unavailable_reason ?? "unavailable"}>
        unavailable
      </span>
    );
  }
  return (
    <span className="mono">
      [{formatPercent(ci.low)}, {formatPercent(ci.high)}]
    </span>
  );
}

const tooltipStyle = {
  background: "#0d1622",
  border: "1px solid #26364a",
  borderRadius: 8,
  color: "#dbe7f5",
  fontSize: 12,
} as const;
