/**
 * TypeScript contracts for the existing NeuroRoute-X demo API.
 *
 * These types mirror the JSON emitted by `neuroroute.demo.app` / `.service`.
 * Optional values are optional because the API genuinely omits or nulls them
 * (for example a challenge that never ran). Nothing here is synthetic.
 */

export type OrchestrationMode = "coordinator" | "langgraph";
export type TaskType = "math" | "code";
export type FinalAction = "accept" | "abstain";
export type ProviderMode = "mock" | "gemini";

export interface ProviderAvailability {
  mode: ProviderMode;
  configured: boolean;
  available: boolean;
  reason: string | null;
  sdk_installed: boolean;
  api_key_present: boolean | null;
  model: string;
  tier: string;
  free_tier: boolean | null;
  billing_enabled: boolean;
}

export interface ProviderCatalog {
  default: ProviderMode;
  providers: ProviderAvailability[];
}

export interface OrchestrationStatus {
  requested: string;
  effective: string;
  fallback: boolean;
  fallback_reason: string | null;
  graph_available: boolean;
}

export interface FrontendStatus {
  built: boolean;
  serving: "react" | "static";
}

export interface HealthResponse {
  schema_version: string;
  ok: boolean;
  mode: string;
  mock_inference: boolean;
  verification_profile: string;
  provider: ProviderCatalog;
  orchestration: OrchestrationStatus;
  frontend?: FrontendStatus;
}

export interface Scenario {
  scenario_id: string;
  label: string;
  description: string;
  task_type: TaskType;
  query: string;
  expected_outcome: string;
}

export interface PlanningCost {
  usd: number;
  latency_ms: number;
}

export interface CheckerStatus {
  challenger: string;
  challenger_version: string;
  task_type: TaskType;
  availability: string;
  availability_reason: string | null;
  planning_cost: PlanningCost;
  planning_estimate_version: string;
  cost_basis: string;
  latency_basis: string;
  trust_level: string;
}

export interface CatalogResponse {
  schema_version: string;
  mode: string;
  mock_inference: boolean;
  real_model_inference: boolean;
  gemini_called: boolean;
  candidate_code_executed: boolean;
  billing_enabled: boolean;
  verification_profile: string;
  provider: ProviderCatalog;
  orchestration: OrchestrationStatus;
  scenarios: Scenario[];
  checkers: {
    math: CheckerStatus[];
    code: CheckerStatus[];
  };
  limitations: string[];
}

export interface TraceEvent {
  node: string;
  status: "ok" | "degraded" | "error";
  route: string | null;
  duration_ms: number;
  summary: string;
  detail: Record<string, unknown>;
}

export interface ModelRef {
  name: string;
  tier: string;
  quantization: string | null;
}

export interface FailureInfo {
  code: string;
  message: string;
  provider: string | null;
  model: string | null;
  provider_failure_kind: string | null;
  retryable: boolean;
  provider_http_status: number | null;
  provider_status_name: string | null;
  verification_status?: string;
  timed_out?: boolean;
  discarded_verdict?: string | null;
}

export interface CostValue {
  usd: number;
  latency_ms: number;
}

export interface ExecutionSummary {
  stage: string;
  status: string;
  answer_text: string | null;
  finish_reason: string | null;
  model: ModelRef | null;
  provider: string;
  tokens_in: number | null;
  tokens_out: number | null;
  latency_ms: number | null;
  cost_usd: number | null;
  estimate: CostValue;
  actual: CostValue | null;
  reservation_id: string | null;
  reservation_is_open: boolean;
  failure: FailureInfo | null;
}

export interface CandidateDecision {
  action: string;
  expected_utility: number;
  feasible: boolean;
  infeasible_reason: string | null;
  net_gain_over_best_now: number | null;
  estimated_cost_usd: number;
  estimated_latency_ms: number;
  challenger: string | null;
  challenger_version: string | null;
  detail: Record<string, unknown>;
}

export interface DecisionSummary {
  chosen_action: string;
  terminal_reason: string;
  challenger: string | null;
  challenger_version: string | null;
  policy_version: string;
  budget_exhausted: boolean;
  degraded: boolean;
  degraded_reasons: string[];
  candidates: CandidateDecision[];
  provenance: Record<string, unknown>;
}

export interface EvidenceSummary {
  challenger: string;
  status: string;
  score: number | null;
  score_type: string;
  authoritative: boolean;
  detail: Record<string, unknown>;
  cost_usd: number | null;
  latency_ms: number | null;
}

export interface ChallengeSummary {
  challenger: string;
  challenger_version: string;
  invoked: boolean;
  verification_status: string | null;
  verdict: string | null;
  verdict_reason: string | null;
  budget_status: string;
  planning_cost: CostValue;
  actual_cost: CostValue | null;
  executor_elapsed_ms: number;
  verification_latency_ms: number;
  deadline_exceeded: boolean;
  overspend_usd: number;
  overspend_ms: number;
  reservation_id: string | null;
  reservation_is_open: boolean;
  evidence: EvidenceSummary | null;
  failure: FailureInfo | null;
}

export interface PostChallengeSummary {
  action: string;
  reason: string;
  verification_status: string;
  accept_utility: number;
  abstain_utility: number;
  acceptance_basis: string;
  budget_violation: boolean;
  budget_violation_usd: number;
  budget_violation_ms: number;
  notes: string[];
  proof: boolean;
  verification_authoritative: boolean;
  correctness_claim: string | null;
}

export interface FinalSummary {
  action: FinalAction;
  reason: string;
  answer_text: string | null;
  answer: Record<string, unknown> | null;
  proof: boolean;
  verification_authoritative: boolean;
  correctness_claim: string | null;
  degraded: boolean;
  degraded_reason: string | null;
  controller_degraded: boolean;
  challenges_used: number;
  budget_violation: boolean;
  budget_violation_usd: number;
  budget_violation_ms: number;
  open_reservation_ids: string[];
}

export interface BudgetSummary {
  max_usd: number;
  max_ms: number;
  spent_usd: number;
  spent_ms: number;
  remaining_usd: number;
  remaining_ms: number;
  reserved_usd: number;
  reserved_ms: number;
  open_reservation_ids: string[];
  provenance: string;
}

export interface CostSummary {
  initial_actual_usd: number | null;
  challenge_actual_usd: number | null;
  total_actual_usd: number | null;
  initial_estimate_usd: number;
  unit: string;
  provenance: string;
}

export interface LatencySummary {
  initial_ms: number | null;
  challenge_ms: number | null;
  total_ms: number | null;
  initial_estimate_ms: number;
  provenance: string;
}

export interface RunRequest {
  query: string;
  task_type: TaskType;
  episode_id: string;
}

export interface ProviderSummary {
  requested: ProviderMode;
  effective: ProviderMode;
  name: string;
  model: string;
  tier: string;
  free_tier: boolean | null;
  call_attempted: boolean;
  real_inference: boolean;
  billing_enabled: boolean;
  scenario_expectations: "scripted_mock" | "mock_only";
  verification_profile: string;
}

export interface RunPayload {
  schema_version: string;
  ok: boolean;
  mode: string;
  mock_inference: boolean;
  real_model_inference: boolean;
  gemini_called: boolean;
  candidate_code_executed: boolean;
  billing_enabled: boolean;
  declared_provider_identity: string;
  declared_model_identity: string;
  verification_profile: string;
  provider: ProviderSummary;
  orchestration: string;
  orchestration_requested: string;
  orchestration_effective: string;
  orchestration_fallback: boolean;
  orchestration_fallback_reason: string | null;
  orchestration_graph_available: boolean;
  orchestration_status: OrchestrationStatus;
  graph_executed: boolean;
  trace: TraceEvent[];
  node_sequence: string[];
  scenario: Scenario | null;
  request: RunRequest;
  checkers: CheckerStatus[];
  initial: ExecutionSummary;
  decision: DecisionSummary | null;
  challenge: ChallengeSummary | null;
  post_challenge: PostChallengeSummary | null;
  final: FinalSummary;
  budget: BudgetSummary;
  cost: CostSummary;
  latency: LatencySummary;
  limitations: string[];
}

export interface ApiErrorPayload {
  schema_version: string;
  ok: false;
  mode: string;
  mock_inference: boolean;
  error: {
    code: string;
    message: string;
  };
  limitations: string[];
}

export interface RunRequestBody {
  scenario_id?: string;
  query?: string;
  task_type?: TaskType;
  orchestration?: OrchestrationMode;
  provider?: ProviderMode;
}

export interface EvaluationRunInfo {
  run_id: string;
  path: string;
  started_at: string | null;
  dataset_split: string | null;
  dataset_version: string | null;
  seed: number | null;
  n_strategies: number;
}

export interface AccuracyCi {
  level: number;
  low: number | null;
  high: number | null;
  n: number;
  method: string;
  unavailable_reason: string | null;
  exploratory_small_sample: boolean;
}

export interface EvalMetrics {
  accuracy: number | null;
  accuracy_ci: AccuracyCi;
  abstention_rate: number | null;
  budget_adherence: number | null;
  cost_coverage: number | null;
  cost_per_correct: number | null;
  cost_per_query: number | null;
  cost_per_query_ci: AccuracyCi | null;
  degraded_rate: number | null;
  graded_coverage: number | null;
  intervention_rate: number | null;
  latency_coverage: number | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  n_abstained: number;
  n_budget_adherent: number;
  n_correct: number;
  n_cost_known: number;
  n_degraded: number | null;
  n_degraded_reported: number;
  n_graded: number;
  n_interventions: number;
  n_latency_known: number;
  n_missing: number;
  n_queries: number;
  total_cost_usd: number | null;
  n_verification_pass?: number;
  n_verification_fail?: number;
  n_verification_inconclusive?: number;
  n_verification_unavailable?: number;
  n_verification_authoritative_pass?: number;
  n_verification_authoritative_fail?: number;
  verification_coverage?: number | null;
  verification_pass_rate?: number | null;
  authoritative_verification_rate?: number | null;
}

export interface EvalStrategySummary {
  strategy_id: string;
  strategy_version: string;
  description: string;
  n_records: number;
  n_missing_records: number;
  metrics: EvalMetrics;
}

export interface EvalManifest {
  run_id: string;
  started_at: string;
  dataset: {
    dataset_id: string;
    version: string;
    split: string;
    checksum: string;
  };
  seed: number;
  python_version: string;
  platform: string;
  notes: string[];
  config: Record<string, unknown>;
}

export interface EvaluationSummaryPayload {
  schema_version: string;
  manifest: EvalManifest;
  counterfactual_strategy_id: string;
  paired_comparisons_complete: boolean;
  missing_comparisons: Record<string, unknown>[];
  evidence_sources_present: string[];
  runtime_observed_identities: Record<string, unknown>;
  summaries: EvalStrategySummary[];
  caveats: string[];
}

export interface EvaluationResponse {
  schema_version: string;
  available: boolean;
  root: string;
  selected: string | null;
  runs: EvaluationRunInfo[];
  summary: EvaluationSummaryPayload | null;
  limitations: string[];
}
