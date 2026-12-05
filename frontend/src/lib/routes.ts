/** Minimal hash navigation. The playground is the landing experience; the
 * technical views remain reachable by deep link / technical-details links. */

import * as React from "react";

export type ViewId =
  | "overview"
  | "graph"
  | "lab"
  | "decision"
  | "budget"
  | "evaluation"
  | "evidence";

export interface NavItem {
  id: ViewId;
  label: string;
  caption: string;
}

export const NAV_ITEMS: readonly NavItem[] = [
  { id: "lab", label: "Playground", caption: "Ask a question" },
  { id: "evaluation", label: "Evaluation", caption: "Benchmark artifacts" },
];

const VIEW_IDS = new Set<string>([
  "overview",
  "graph",
  "lab",
  "decision",
  "budget",
  "evaluation",
  "evidence",
]);

export function parseView(hash: string): ViewId {
  const value = hash.replace(/^#\/?/, "").trim();
  return VIEW_IDS.has(value) ? (value as ViewId) : "lab";
}

export function viewHref(view: ViewId): string {
  return `#/${view}`;
}

export function useHashView(): [ViewId, (view: ViewId) => void] {
  const [view, setView] = React.useState<ViewId>(() =>
    typeof window === "undefined" ? "lab" : parseView(window.location.hash),
  );

  React.useEffect(() => {
    const onChange = () => setView(parseView(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const navigate = React.useCallback((next: ViewId) => {
    window.location.hash = `/${next}`;
    setView(next);
  }, []);

  return [view, navigate];
}
