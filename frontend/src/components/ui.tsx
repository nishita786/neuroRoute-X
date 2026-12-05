import type { ReactNode } from "react";

import { AlertIcon, EmptyIcon } from "./icons";
import { humanize, formatPercent } from "../lib/format";

export function Panel({
  children,
  className = "",
  title,
  subtitle,
  action,
}: {
  children: ReactNode;
  className?: string;
  title?: string;
  subtitle?: string;
  action?: ReactNode;
}) {
  return (
    <section className={`panel ${className}`.trim()}>
      {(title || action) && (
        <header className="panel-header">
          <div>
            {title && <h2 className="panel-title">{title}</h2>}
            {subtitle && <p className="panel-subtitle">{subtitle}</p>}
          </div>
          {action && <div className="panel-action">{action}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string;
  title: string;
  description: string;
  actions?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p className="page-description">{description}</p>
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  );
}

type BadgeTone = "neutral" | "good" | "warn" | "bad" | "info";

export function Badge({
  children,
  tone = "neutral",
  title,
}: {
  children: ReactNode;
  tone?: BadgeTone;
  title?: string;
}) {
  return (
    <span className={`badge badge-${tone}`} title={title}>
      {children}
    </span>
  );
}

export function StatusDot({ tone = "neutral" }: { tone?: BadgeTone }) {
  return <span className={`status-dot status-${tone}`} aria-hidden="true" />;
}

export function MetricCard({
  label,
  value,
  hint,
  tone = "neutral",
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: BadgeTone;
}) {
  return (
    <div className={`metric-card metric-${tone}`}>
      <span className="metric-label">{label}</span>
      <span className="metric-value">{value}</span>
      {hint && <span className="metric-hint">{hint}</span>}
    </div>
  );
}

export function ActionPill({ action }: { action: string | null | undefined }) {
  if (!action) return <span className="muted">—</span>;
  const tone: BadgeTone =
    action === "accept" ? "good" : action === "challenge" ? "info" : action === "abstain" ? "warn" : "neutral";
  return <span className={`action-pill action-${tone}`}>{humanize(action)}</span>;
}

export function LoadingBlock({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="state-block" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="state-block state-empty">
      <EmptyIcon className="state-icon" width={26} height={26} />
      <strong>{title}</strong>
      <span>{description}</span>
      {action}
    </div>
  );
}

export function ErrorNotice({
  title = "Request failed",
  message,
  action,
}: {
  title?: string;
  message: string;
  action?: ReactNode;
}) {
  return (
    <div className="state-block state-error" role="alert">
      <AlertIcon className="state-icon" width={24} height={24} />
      <strong>{title}</strong>
      <span>{message}</span>
      {action}
    </div>
  );
}

export function ProgressBar({
  value,
  max,
  tone = "info",
  label,
}: {
  value: number;
  max: number;
  tone?: BadgeTone;
  label?: string;
}) {
  const ratio = max > 0 ? Math.min(Math.max(value / max, 0), 1) : 0;
  return (
    <div
      className="progress"
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={max}
      aria-valuenow={value}
      aria-label={label}
    >
      <div
        className={`progress-fill progress-${tone}`}
        style={{ width: `${(ratio * 100).toFixed(2)}%` }}
      />
    </div>
  );
}

export function KeyValue({
  label,
  children,
  mono = false,
}: {
  label: string;
  children: ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="kv">
      <dt>{label}</dt>
      <dd className={mono ? "mono" : undefined}>{children}</dd>
    </div>
  );
}

export function StatRow({
  label,
  value,
  tone,
}: {
  label: string;
  value: ReactNode;
  tone?: BadgeTone;
}) {
  return (
    <div className="stat-row">
      <span className="stat-label">{label}</span>
      <span className={`stat-value ${tone ? `text-${tone}` : ""}`}>{value}</span>
    </div>
  );
}

export function FixtureBadge() {
  return (
    <Badge tone="warn" title="Deterministic fixtures, not live model measurements">
      Mock fixtures
    </Badge>
  );
}

export function PercentBar({
  label,
  value,
  tone = "info",
}: {
  label: string;
  value: number | null;
  tone?: BadgeTone;
}) {
  return (
    <div className="percent-bar">
      <div className="percent-bar-head">
        <span>{label}</span>
        <span className="mono">{value === null ? "—" : formatPercent(value)}</span>
      </div>
      <ProgressBar value={value === null ? 0 : value} max={1} tone={tone} label={label} />
    </div>
  );
}
