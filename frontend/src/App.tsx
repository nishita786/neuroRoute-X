import * as React from "react";

import { AppShell } from "./components/AppShell";
import { useHashView } from "./lib/routes";
import { DashboardProvider } from "./state/DashboardContext";
import { BudgetMonitorPage } from "./pages/BudgetMonitor";
import { DecisionInspectorPage } from "./pages/DecisionInspector";
import { EvaluationPage } from "./pages/Evaluation";
import { EvidenceTracePage } from "./pages/EvidenceTrace";
import { ExecutionGraphPage } from "./pages/ExecutionGraphPage";
import { OverviewPage } from "./pages/Overview";
import { ScenarioLabPage } from "./pages/ScenarioLab";

export default function App() {
  const [view, navigate] = useHashView();

  React.useEffect(() => {
    window.scrollTo({ top: 0, behavior: "auto" });
  }, [view]);

  return (
    <DashboardProvider>
      <AppShell view={view} onNavigate={navigate}>
        {view === "overview" && <OverviewPage />}
        {view === "graph" && <ExecutionGraphPage />}
        {view === "lab" && <ScenarioLabPage />}
        {view === "decision" && <DecisionInspectorPage />}
        {view === "budget" && <BudgetMonitorPage />}
        {view === "evaluation" && <EvaluationPage />}
        {view === "evidence" && <EvidenceTracePage />}
      </AppShell>
    </DashboardProvider>
  );
}
