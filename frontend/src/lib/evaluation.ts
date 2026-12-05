import type { EvalStrategySummary, EvaluationSummaryPayload } from "../api/types";

/** The adaptive strategy id used by the Phase 4 evaluation artifacts. */
export const ADAPTIVE_STRATEGY_ID = "neuroroute_adaptive_challenge_v1";

/** Phase 10 provider-backed adaptive strategy id. */
export const PROVIDER_ADAPTIVE_STRATEGY_ID = "provider_adaptive_challenge_v1";

export function findAdaptiveSummary(
  summary: EvaluationSummaryPayload | null,
): EvalStrategySummary | null {
  if (!summary) return null;
  return (
    summary.summaries.find((item) => item.strategy_id === ADAPTIVE_STRATEGY_ID) ??
    summary.summaries.find((item) => item.strategy_id === PROVIDER_ADAPTIVE_STRATEGY_ID) ??
    summary.summaries[0] ??
    null
  );
}

export function accuracyCiAvailable(summary: EvalStrategySummary | null): boolean {
  if (!summary) return false;
  return summary.metrics.accuracy_ci.low !== null && summary.metrics.accuracy_ci.high !== null;
}

/**
 * True only when the artifact itself records a real provider evidence source
 * (for example `gemini_provider`). Fixture artifacts must never be relabelled.
 */
export function isRealProviderEvaluation(summary: EvaluationSummaryPayload | null): boolean {
  if (!summary) return false;
  return summary.evidence_sources_present.some((source) =>
    source.toLowerCase().includes("gemini"),
  );
}
