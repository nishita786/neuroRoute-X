import * as React from "react";

import { ApiError, api } from "../api/client";
import type {
  CatalogResponse,
  EvaluationResponse,
  HealthResponse,
  OrchestrationMode,
  ProviderMode,
  RunPayload,
  TaskType,
} from "../api/types";

export interface RunRecord {
  id: string;
  startedAt: number;
  scenarioId: string | null;
  scenarioLabel: string | null;
  customQuery: string | null;
  taskType: TaskType | null;
  orchestration: string;
  provider: ProviderMode;
  payload: RunPayload;
}

interface DashboardContextValue {
  health: HealthResponse | null;
  healthError: string | null;
  catalog: CatalogResponse | null;
  catalogError: string | null;
  bootstrapping: boolean;

  runs: RunRecord[];
  currentRun: RunRecord | null;
  selectRun: (id: string) => void;

  running: boolean;
  runError: string | null;
  runScenario: (
    scenarioId: string,
    orchestration: OrchestrationMode,
    provider: ProviderMode,
  ) => Promise<void>;
  runCustomQuestion: (
    query: string,
    taskType: TaskType,
    orchestration: OrchestrationMode,
    provider: ProviderMode,
  ) => Promise<void>;
  lastRequestedMode: OrchestrationMode;
  setLastRequestedMode: (mode: OrchestrationMode) => void;
  lastRequestedProvider: ProviderMode;
  setLastRequestedProvider: (provider: ProviderMode) => void;

  evaluation: EvaluationResponse | null;
  evaluationError: string | null;
  evaluationLoading: boolean;
  selectEvaluationRun: (runId: string) => void;

  reload: () => void;
}

const DashboardContext = React.createContext<DashboardContextValue | null>(null);

function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Unexpected dashboard error.";
}

export function DashboardProvider({ children }: { children: React.ReactNode }) {
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = React.useState<string | null>(null);
  const [catalog, setCatalog] = React.useState<CatalogResponse | null>(null);
  const [catalogError, setCatalogError] = React.useState<string | null>(null);
  const [bootstrapping, setBootstrapping] = React.useState(true);

  const [runs, setRuns] = React.useState<RunRecord[]>([]);
  const [currentRunId, setCurrentRunId] = React.useState<string | null>(null);
  const [running, setRunning] = React.useState(false);
  const [runError, setRunError] = React.useState<string | null>(null);
  const [lastRequestedMode, setLastRequestedMode] =
    React.useState<OrchestrationMode>("langgraph");
  const [lastRequestedProvider, setLastRequestedProvider] =
    React.useState<ProviderMode>("mock");

  const [evaluation, setEvaluation] = React.useState<EvaluationResponse | null>(null);
  const [evaluationError, setEvaluationError] = React.useState<string | null>(null);
  const [evaluationLoading, setEvaluationLoading] = React.useState(true);

  const loadBootstrap = React.useCallback(async () => {
    setBootstrapping(true);
    setHealthError(null);
    setCatalogError(null);
    const [healthResult, catalogResult] = await Promise.allSettled([
      api.health(),
      api.catalog(),
    ]);
    if (healthResult.status === "fulfilled") {
      setHealth(healthResult.value);
      const requested = healthResult.value.orchestration.requested;
      if (requested === "coordinator" || requested === "langgraph") {
        setLastRequestedMode(requested);
      }
      const defaultProvider = healthResult.value.provider?.default;
      if (defaultProvider === "mock" || defaultProvider === "gemini") {
        setLastRequestedProvider(defaultProvider);
      }
    } else {
      setHealthError(messageOf(healthResult.reason));
    }
    if (catalogResult.status === "fulfilled") {
      setCatalog(catalogResult.value);
    } else {
      setCatalogError(messageOf(catalogResult.reason));
    }
    setBootstrapping(false);
  }, []);

  const loadEvaluation = React.useCallback(async (runId?: string) => {
    setEvaluationLoading(true);
    setEvaluationError(null);
    try {
      const response = await api.evaluation(runId);
      setEvaluation(response);
    } catch (error) {
      setEvaluationError(messageOf(error));
    } finally {
      setEvaluationLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void loadBootstrap();
    void loadEvaluation();
  }, [loadBootstrap, loadEvaluation]);

  const runScenario = React.useCallback(
    async (
      scenarioId: string,
      orchestration: OrchestrationMode,
      provider: ProviderMode,
    ) => {
      setRunning(true);
      setRunError(null);
      try {
        const payload = await api.run({
          scenario_id: scenarioId,
          orchestration,
          provider,
        });
        const record: RunRecord = {
          id: newId(),
          startedAt: Date.now(),
          scenarioId,
          scenarioLabel: payload.scenario?.label ?? null,
          customQuery: null,
          taskType: payload.request.task_type,
          orchestration: payload.orchestration,
          provider: payload.provider.effective,
          payload,
        };
        setRuns((previous) => [record, ...previous]);
        setCurrentRunId(record.id);
      } catch (error) {
        setRunError(messageOf(error));
      } finally {
        setRunning(false);
      }
    },
    [],
  );

  const runCustomQuestion = React.useCallback(
    async (
      query: string,
      taskType: TaskType,
      orchestration: OrchestrationMode,
      provider: ProviderMode,
    ) => {
      setRunning(true);
      setRunError(null);
      try {
        // The exact user-entered text is sent as `query`; no scenario_id is
        // included, so the backend cannot substitute a predefined scenario.
        const payload = await api.run({
          query,
          task_type: taskType,
          orchestration,
          provider,
        });
        const record: RunRecord = {
          id: newId(),
          startedAt: Date.now(),
          scenarioId: null,
          scenarioLabel: "Custom question",
          customQuery: payload.request.query,
          taskType: payload.request.task_type,
          orchestration: payload.orchestration,
          provider: payload.provider.effective,
          payload,
        };
        setRuns((previous) => [record, ...previous]);
        setCurrentRunId(record.id);
      } catch (error) {
        setRunError(messageOf(error));
      } finally {
        setRunning(false);
      }
    },
    [],
  );

  const selectRun = React.useCallback((id: string) => setCurrentRunId(id), []);

  const selectEvaluationRun = React.useCallback(
    (runId: string) => {
      void loadEvaluation(runId);
    },
    [loadEvaluation],
  );

  const reload = React.useCallback(() => {
    void loadBootstrap();
    void loadEvaluation(evaluation?.selected ?? undefined);
  }, [evaluation?.selected, loadBootstrap, loadEvaluation]);

  const currentRun = React.useMemo(
    () => runs.find((run) => run.id === currentRunId) ?? null,
    [runs, currentRunId],
  );

  const value = React.useMemo<DashboardContextValue>(
    () => ({
      health,
      healthError,
      catalog,
      catalogError,
      bootstrapping,
      runs,
      currentRun,
      selectRun,
      running,
      runError,
      runScenario,
      runCustomQuestion,
      lastRequestedMode,
      setLastRequestedMode,
      lastRequestedProvider,
      setLastRequestedProvider,
      evaluation,
      evaluationError,
      evaluationLoading,
      selectEvaluationRun,
      reload,
    }),
    [
      health,
      healthError,
      catalog,
      catalogError,
      bootstrapping,
      runs,
      currentRun,
      selectRun,
      running,
      runError,
      runScenario,
      runCustomQuestion,
      lastRequestedMode,
      lastRequestedProvider,
      evaluation,
      evaluationError,
      evaluationLoading,
      selectEvaluationRun,
      reload,
    ],
  );

  return <DashboardContext.Provider value={value}>{children}</DashboardContext.Provider>;
}

export function useDashboard(): DashboardContextValue {
  const context = React.useContext(DashboardContext);
  if (context === null) {
    throw new Error("useDashboard must be used inside DashboardProvider");
  }
  return context;
}
