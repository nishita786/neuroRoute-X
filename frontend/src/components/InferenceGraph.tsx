import type { RunPayload } from "../api/types";
import { formatMilliseconds, humanize } from "../lib/format";

/**
 * Live execution graph derived solely from the actual API payload (and the
 * LangGraph trace when present). Coordinator runs have an empty trace, so
 * node completion is taken from payload fields that record what actually ran
 * (decision presence, challenges_used, post-challenge outcome) — never
 * fabricated. Skipped stages are labelled as skipped.
 */

type NodeState = "completed" | "skipped" | "failed";

interface GraphNode {
  id: string;
  title: string;
  subtitle: string;
  state: NodeState;
}

function traceDuration(payload: RunPayload, node: string): string | null {
  const event = payload.trace.find((item) => item.node === node);
  return event ? formatMilliseconds(event.duration_ms) : null;
}

export function InferenceGraph({ payload }: { payload: RunPayload }) {
  const chosenAction = payload.decision?.chosen_action ?? null;
  const challengeRan =
    payload.final.challenges_used > 0 ||
    payload.challenge?.invoked === true ||
    payload.post_challenge !== null;
  const verificationStatus =
    payload.post_challenge?.verification_status ??
    payload.challenge?.evidence?.status ??
    payload.challenge?.verification_status ??
    null;

  const initialState: NodeState = payload.initial.failure
    ? "failed"
    : payload.initial.answer_text !== null || payload.initial.status === "success"
      ? "completed"
      : "skipped";
  const controllerState: NodeState = payload.decision ? "completed" : "skipped";

  const nodes: GraphNode[] = [
    {
      id: "question",
      title: "User Question",
      subtitle: payload.request.query,
      state: "completed",
    },
    {
      id: "initial",
      title: "Initial AI Response",
      subtitle: payload.initial.failure
        ? `Failed: ${payload.initial.failure.code}`
        : `${payload.provider.name} · ${payload.provider.model}`,
      state: initialState,
    },
    {
      id: "controller",
      title: "Adaptive Controller",
      subtitle: chosenAction ? `Chose ${chosenAction.toUpperCase()}` : "Not run",
      state: controllerState,
    },
    {
      id: "verification",
      title: "Verification",
      subtitle: challengeRan
        ? verificationStatus
          ? `${verificationStatus.toUpperCase()} · ${
              payload.final.verification_authoritative ? "authoritative" : "non-authoritative"
            }`
          : "Executed"
        : "Skipped",
      state: challengeRan ? "completed" : "skipped",
    },
    {
      id: "post",
      title: "Post-Challenge Decision",
      subtitle: payload.post_challenge
        ? humanize(payload.post_challenge.action)
        : "Skipped",
      state: payload.post_challenge ? "completed" : "skipped",
    },
    {
      id: "final",
      title: "Final Decision",
      subtitle: payload.final.action.toUpperCase(),
      state: "completed",
    },
  ];

  const routeLabel = chosenAction ? chosenAction.toUpperCase() : null;
  const routeClass = !chosenAction
    ? "route-none"
    : chosenAction === "accept"
      ? "route-accept"
      : chosenAction === "challenge"
        ? "route-challenge"
        : "route-abstain";

  return (
    <div className="inference-graph" aria-label="Actual execution path for this run">
      {nodes.map((node, index) => {
        const duration =
          node.id === "initial"
            ? traceDuration(payload, "initial")
            : node.id === "controller"
              ? traceDuration(payload, "decision")
              : node.id === "verification"
                ? traceDuration(payload, "challenge")
                : node.id === "final"
                  ? traceDuration(payload, "finalize")
                  : null;
        return (
          <span className="ig-step" key={node.id}>
            {index > 0 && (
              <span className={`ig-arrow ${index === 3 || index === 4 ? "" : ""}`} aria-hidden="true">
                →
                {index === 3 && routeLabel && (
                  <span className={`ig-route-label ${routeClass}`}>{routeLabel}</span>
                )}
              </span>
            )}
            <span className={`ig-node ig-node-${node.state}`}>
              <span className="ig-node-title">{node.title}</span>
              <span className="ig-node-subtitle">{node.subtitle}</span>
              <span className="ig-node-state">
                {node.state === "completed" ? "Completed" : node.state === "failed" ? "Failed" : "Skipped"}
                {duration ? ` · ${duration}` : ""}
              </span>
            </span>
          </span>
        );
      })}
    </div>
  );
}
