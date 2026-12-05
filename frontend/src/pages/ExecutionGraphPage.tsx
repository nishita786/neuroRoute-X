import { ExecutionGraph } from "../components/ExecutionGraph";
import { AlertIcon, ArrowIcon, GraphIcon, PlayIcon } from "../components/icons";
import { Badge, EmptyState, ErrorNotice, LoadingBlock, PageHeader, Panel, StatusDot } from "../components/ui";
import { formatMilliseconds, humanize, safeStringify } from "../lib/format";
import { viewHref } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";

export function ExecutionGraphPage() {
  const { currentRun, runs, running, runError, runScenario, runCustomQuestion } = useDashboard();
  const run = currentRun ?? runs[0] ?? null;

  return (
    <>
      <PageHeader
        eyebrow="Orchestration / trace"
        title="Execution Graph"
        description="Rendered only from trace events returned by the actual episode. Nodes absent from the trace are skipped, never completed."
        actions={
          <a className="button" href={viewHref("lab")}>
            Scenario Lab
            <ArrowIcon width={15} height={15} />
          </a>
        }
      />

      {runError && <ErrorNotice title="Scenario run failed" message={runError} />}

      {!run ? (
        <Panel>
          <EmptyState
            title="No episode selected"
            description="Run a scenario with LangGraph orchestration to generate a real node trace."
            action={
              <a className="button button-primary" href={viewHref("lab")}>
                <PlayIcon width={15} height={15} />
                Run a scenario
              </a>
            }
          />
        </Panel>
      ) : run.payload.trace.length === 0 ? (
        <Panel>
          <EmptyState
            title="This run has no graph trace"
            description={
              `${run.scenarioId ?? "This episode"} executed through the ${run.orchestration} ` +
              "orchestrator. The coordinator does not emit node events, so no graph is drawn."
            }
            action={
              run.scenarioId ? (
                <button
                  type="button"
                  className="button button-primary"
                  disabled={running}
                  onClick={() =>
                    void runScenario(run.scenarioId!, "langgraph", run.provider)
                  }
                >
                  {running ? "Running…" : "Rerun with LangGraph"}
                </button>
              ) : run.customQuery ? (
                <button
                  type="button"
                  className="button button-primary"
                  disabled={running}
                  onClick={() =>
                    void runCustomQuestion(
                      run.customQuery!,
                      run.taskType ?? "math",
                      "langgraph",
                      run.provider,
                    )
                  }
                >
                  {running ? "Running…" : "Rerun with LangGraph"}
                </button>
              ) : undefined
            }
          />
          <p className="fine-print graph-fine-print">
            The trace endpoint deliberately reports an empty array rather than
            synthesizing nodes for coordinator execution.
          </p>
        </Panel>
      ) : (
        <>
          <Panel
            title="Actual execution path"
            subtitle={`${run.payload.node_sequence.length} nodes emitted by the ${run.orchestration} orchestrator.`}
            action={
              <span className="inline-badges">
                <Badge tone={run.payload.orchestration_fallback ? "warn" : "info"}>
                  {run.payload.orchestration_effective}
                </Badge>
                <Badge tone="neutral">graph_executed={String(run.payload.graph_executed)}</Badge>
              </span>
            }
          >
            <ExecutionGraph
              trace={run.payload.trace}
              nodeSequence={run.payload.node_sequence}
            />
          </Panel>

          <Panel
            title="Trace events"
            subtitle="One row per executed node. Route and duration are taken verbatim from the event."
          >
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Node</th>
                    <th>Status</th>
                    <th>Route</th>
                    <th>Duration</th>
                    <th>Summary</th>
                  </tr>
                </thead>
                <tbody>
                  {run.payload.trace.map((event, index) => (
                    <tr key={`${event.node}-${index}`}>
                      <td className="mono">{String(index + 1).padStart(2, "0")}</td>
                      <td>
                        <span className="node-name">
                          <GraphIcon width={14} height={14} />
                          {event.node}
                        </span>
                      </td>
                      <td>
                        <span className="node-status">
                          <StatusDot
                            tone={
                              event.status === "ok"
                                ? "good"
                                : event.status === "degraded"
                                  ? "warn"
                                  : "bad"
                            }
                          />
                          {event.status}
                        </span>
                      </td>
                      <td>
                        {event.route ? <Badge tone="neutral">{event.route}</Badge> : <span className="muted">—</span>}
                      </td>
                      <td className="mono">{formatMilliseconds(event.duration_ms)}</td>
                      <td>{event.summary}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>

          <Panel
            title="Node detail payloads"
            subtitle="JSON-safe detail emitted by each node. No values are added client-side."
          >
            <div className="trace-detail-grid">
              {run.payload.trace.map((event) => (
                <details className="trace-detail" key={`detail-${event.node}`}>
                  <summary>
                    <span className="mono">{event.node}</span>
                    <Badge tone={event.status === "ok" ? "good" : event.status === "degraded" ? "warn" : "bad"}>
                      {event.status}
                    </Badge>
                  </summary>
                  <p className="trace-summary">{humanize(event.summary)}</p>
                  <pre className="json-block">{safeStringify(event.detail)}</pre>
                </details>
              ))}
            </div>
          </Panel>
        </>
      )}

      {running && (
        <Panel>
          <LoadingBlock label="Executing the compiled graph…" />
        </Panel>
      )}

      <div className="notice-strip">
        <AlertIcon width={15} height={15} />
        Trace durations are node wall-clock measurements from the graph run. They
        are not model inference latency, and they are not a benchmark.
      </div>
    </>
  );
}
