import type { TraceEvent } from "../api/types";
import { formatMilliseconds, humanize } from "../lib/format";

interface GraphNode {
  id: string;
  title: string;
  subtitle: string;
  x: number;
}

const NODE_WIDTH = 158;
const NODE_HEIGHT = 86;
const NODE_Y = 104;

const NODES: GraphNode[] = [
  { id: "initial", title: "Initial", subtitle: "provider inference", x: 32 },
  { id: "decision", title: "Decision", subtitle: "adaptive controller", x: 278 },
  { id: "challenge", title: "Challenge", subtitle: "verification", x: 524 },
  { id: "finalize", title: "Finalize", subtitle: "post-challenge policy", x: 770 },
];

const NODE_BY_ID = new Map(NODES.map((node) => [node.id, node]));

function centerX(node: GraphNode): number {
  return node.x + NODE_WIDTH / 2;
}

function edgeActive(
  traceByNode: Map<string, TraceEvent>,
  from: string,
  to: string,
): boolean {
  const event = traceByNode.get(from);
  return event ? event.route === to : false;
}

function statusLabel(event: TraceEvent | undefined): string {
  if (!event) return "not executed";
  if (event.status === "degraded") return "degraded";
  if (event.status === "error") return "error";
  return "completed";
}

export function ExecutionGraph({
  trace,
  nodeSequence,
}: {
  trace: TraceEvent[];
  nodeSequence: string[];
}) {
  const traceByNode = new Map(trace.map((event) => [event.node, event]));
  const executedCount = NODES.filter((node) => traceByNode.has(node.id)).length;

  const showInitialBypass = edgeActive(traceByNode, "initial", "finalize");
  const showDecisionBypass = edgeActive(traceByNode, "decision", "finalize");

  return (
    <div className="graph-wrap">
      <div className="graph-sequence" aria-label="Actual node sequence">
        {nodeSequence.length === 0 ? (
          <span className="muted">No node sequence reported by this run.</span>
        ) : (
          nodeSequence.map((node, index) => (
            <span key={`${node}-${index}`} className="sequence-item">
              <span className="sequence-index">{String(index + 1).padStart(2, "0")}</span>
              <span>{node}</span>
              {index < nodeSequence.length - 1 && <span className="sequence-arrow">→</span>}
            </span>
          ))
        )}
      </div>

      <svg
        className="execution-graph"
        viewBox="0 0 960 300"
        role="img"
        aria-labelledby="graph-title graph-desc"
      >
        <title id="graph-title">Execution graph from actual trace events</title>
        <desc id="graph-desc">
          {executedCount} of 4 nodes executed. Nodes absent from the trace are
          drawn as skipped; durations come only from trace events.
        </desc>

        <defs>
          <marker
            id="arrow-base"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 0 L 10 5 L 0 10 z" className="arrow-base" />
          </marker>
          <marker
            id="arrow-active"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="7"
            markerHeight="7"
            orient="auto-start-reverse"
          >
            <path d="M 0 0 L 10 5 L 0 10 z" className="arrow-active" />
          </marker>
        </defs>

        {/* Potential edges, dimmed. Only the route recorded in the trace is active. */}
        {[
          ["initial", "decision"],
          ["decision", "challenge"],
          ["challenge", "finalize"],
        ].map(([from, to]) => {
          const source = NODE_BY_ID.get(from);
          const target = NODE_BY_ID.get(to);
          if (!source || !target) return null;
          const startX = source.x + NODE_WIDTH;
          const endX = target.x - 2;
          const active = edgeActive(traceByNode, from, to);
          const route = traceByNode.get(from)?.route;
          return (
            <g key={`${from}-${to}`} className={active ? "edge-active" : "edge-idle"}>
              <line
                x1={startX}
                y1={NODE_Y + NODE_HEIGHT / 2}
                x2={endX}
                y2={NODE_Y + NODE_HEIGHT / 2}
                markerEnd={active ? "url(#arrow-active)" : "url(#arrow-base)"}
                className="graph-edge"
              />
              {active && (
                <text
                  x={(startX + endX) / 2}
                  y={NODE_Y + NODE_HEIGHT / 2 - 10}
                  textAnchor="middle"
                  className="edge-label"
                >
                  {humanize(route)}
                </text>
              )}
            </g>
          );
        })}

        {showInitialBypass && (
          <g className="edge-active">
            <path
              d={`M ${centerX(NODE_BY_ID.get("initial")!)} ${NODE_Y + NODE_HEIGHT} C 210 282, 640 282, ${centerX(NODE_BY_ID.get("finalize")!)} ${NODE_Y + NODE_HEIGHT}`}
              className="graph-edge graph-edge-bypass"
              markerEnd="url(#arrow-active)"
            />
            <text x={480} y={286} textAnchor="middle" className="edge-label edge-label-bypass">
route: finalize · initial bypass
            </text>
          </g>
        )}

        {showDecisionBypass && !showInitialBypass && (
          <g className="edge-active">
            <path
              d={`M ${centerX(NODE_BY_ID.get("decision")!)} ${NODE_Y + NODE_HEIGHT} C 560 238, 700 238, ${centerX(NODE_BY_ID.get("finalize")!)} ${NODE_Y + NODE_HEIGHT}`}
              className="graph-edge graph-edge-bypass"
              markerEnd="url(#arrow-active)"
            />
            <text x={650} y={250} textAnchor="middle" className="edge-label edge-label-bypass">
route: finalize · decision bypass
            </text>
          </g>
        )}

        {NODES.map((node) => {
          const event = traceByNode.get(node.id);
          const executed = event !== undefined;
          const stateClass = !executed
            ? "node-skipped"
            : event.status === "error"
              ? "node-error"
              : event.status === "degraded"
                ? "node-degraded"
                : "node-completed";
          return (
            <g
              key={node.id}
              className={`graph-node ${stateClass}`}
              transform={`translate(${node.x}, ${NODE_Y})`}
            >
              <title>
                {`${node.title}: ${statusLabel(event)}${event ? `, ${formatMilliseconds(event.duration_ms)}` : ""}`}
              </title>
              <rect width={NODE_WIDTH} height={NODE_HEIGHT} rx="10" className="node-box" />
              <circle cx="20" cy="24" r="4.5" className="node-dot" />
              <text x="34" y="28" className="node-title">
                {node.title}
              </text>
              <text x="18" y="49" className="node-subtitle">
                {node.subtitle}
              </text>
              {executed ? (
                <>
                  <text x="18" y="68" className="node-duration">
                    {formatMilliseconds(event.duration_ms)}
                  </text>
                  <text x={NODE_WIDTH - 16} y="68" textAnchor="end" className="node-state">
                    {statusLabel(event)}
                  </text>
                </>
              ) : (
                <text x="18" y="68" className="node-state node-state-skipped">
                  not executed
                </text>
              )}
            </g>
          );
        })}

        {/* Terminal marker after finalize, only when the trace routed there. */}
        {traceByNode.get("finalize")?.route === "end" && (
          <g className="edge-active">
            <line
              x1={NODES[3].x + NODE_WIDTH}
              y1={NODE_Y + NODE_HEIGHT / 2}
              x2={930}
              y2={NODE_Y + NODE_HEIGHT / 2}
              className="graph-edge"
              markerEnd="url(#arrow-active)"
            />
            <text x={925} y={NODE_Y + NODE_HEIGHT / 2 - 10} textAnchor="end" className="edge-label">
              end
            </text>
          </g>
        )}
      </svg>

      <div className="graph-legend">
        <span>
          <i className="legend-swatch legend-completed" /> completed
        </span>
        <span>
          <i className="legend-swatch legend-degraded" /> degraded
        </span>
        <span>
          <i className="legend-swatch legend-skipped" /> skipped (absent from trace)
        </span>
        <span className="muted">
          Durations are node wall-clock from the trace, not inference latency.
        </span>
      </div>
    </div>
  );
}
