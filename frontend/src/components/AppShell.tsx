import type { ReactNode } from "react";

import { NAV_ITEMS, viewHref, type ViewId } from "../lib/routes";
import { useDashboard } from "../state/DashboardContext";
import { StatusDot } from "./ui";
import {
  BudgetIcon,
  DecisionIcon,
  EvaluationIcon,
  EvidenceIcon,
  GraphIcon,
  LabIcon,
  OverviewIcon,
} from "./icons";

const NAV_ICONS: Record<ViewId, ReactNode> = {
  overview: <OverviewIcon />,
  graph: <GraphIcon />,
  lab: <LabIcon />,
  decision: <DecisionIcon />,
  budget: <BudgetIcon />,
  evaluation: <EvaluationIcon />,
  evidence: <EvidenceIcon />,
};

export function AppShell({
  view,
  onNavigate,
  children,
}: {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
  children: ReactNode;
}) {
  const { health, healthError, runs, bootstrapping } = useDashboard();
  const active =
    NAV_ITEMS.find((item) => item.id === view) ??
    ({ id: view, label: "Technical details", caption: "Advanced view" } as const);
  const backendTone = healthError ? "bad" : health ? "good" : "warn";
  const defaultProvider = health?.provider?.default ?? "mock";
  const geminiConfigured =
    health?.provider?.providers.find((entry) => entry.mode === "gemini")?.configured ??
    false;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href={viewHref("lab")} onClick={() => onNavigate("lab")}>
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" width="28" height="28">
              <path
                d="M6 24V8l10 9 10-9v16"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx="16" cy="17" r="2.2" fill="currentColor" />
            </svg>
          </span>
          <span>
            <strong>NEUROROUTE-X</strong>
            <small>inference control plane</small>
          </span>
        </a>

        <nav className="nav" aria-label="Primary">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.id}
              href={viewHref(item.id)}
              className={`nav-item ${view === item.id ? "nav-active" : ""}`}
              onClick={() => onNavigate(item.id)}
              aria-current={view === item.id ? "page" : undefined}
            >
              <span className="nav-icon">{NAV_ICONS[item.id]}</span>
              <span className="nav-text">
                <span>{item.label}</span>
                <small>{item.caption}</small>
              </span>
            </a>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-status">
            <StatusDot tone={backendTone} />
            <span>
              {healthError
                ? "backend unreachable"
                : health
                  ? "backend online"
                  : bootstrapping
                    ? "connecting"
                    : "backend unknown"}
            </span>
          </div>
          <p className="sidebar-note">
            {defaultProvider === "gemini"
              ? "Gemini default · one initial call per run · billing disabled"
              : geminiConfigured
                ? "Mock default · Gemini optional · no code execution"
                : "Deterministic mock · no code execution"}
            <br />
            {health?.verification_profile === "trusted_exact"
              ? "Verification: trusted exact"
              : "Verification: untrusted (default)"}
          </p>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-title">
            <span className="topbar-section">{active.label}</span>
            <span className="topbar-caption">{active.caption}</span>
          </div>
          <div className="topbar-meta">
            <span className="topbar-chip">
              <StatusDot tone={health?.orchestration.fallback ? "warn" : "info"} />
              {health ? health.orchestration.effective : "—"}
              {health?.orchestration.fallback ? " (fallback)" : ""}
            </span>
            <span className="topbar-chip">
              {runs.length} session {runs.length === 1 ? "run" : "runs"}
            </span>
          </div>
        </header>
        <main className="content">{children}</main>
      </div>
    </div>
  );
}
