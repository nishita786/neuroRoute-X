import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

const base = {
  width: 18,
  height: 18,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.7,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
};

export function OverviewIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <rect x="3" y="3" width="7" height="7" rx="1.5" />
      <rect x="14" y="3" width="7" height="7" rx="1.5" />
      <rect x="3" y="14" width="7" height="7" rx="1.5" />
      <rect x="14" y="14" width="7" height="7" rx="1.5" />
    </svg>
  );
}

export function GraphIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <circle cx="5" cy="12" r="2.4" />
      <circle cx="12" cy="6" r="2.4" />
      <circle cx="12" cy="18" r="2.4" />
      <circle cx="19" cy="12" r="2.4" />
      <path d="M7.2 10.9 10 7.9M7.2 13.1 10 16.1M14 7.9l2.8 3M14 16.1l2.8-3" />
    </svg>
  );
}

export function LabIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M9 3h6M10 3v5.2L4.9 18a2 2 0 0 0 1.7 3h10.8a2 2 0 0 0 1.7-3L14 8.2V3" />
      <path d="M7.5 15h9" />
    </svg>
  );
}

export function DecisionIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M12 3 5 6v5c0 4.6 3 8 7 10 4-2 7-5.4 7-10V6l-7-3Z" />
      <path d="m9 11.5 2 2 4-4.5" />
    </svg>
  );
}

export function BudgetIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <rect x="3" y="6" width="18" height="13" rx="2" />
      <path d="M3 9h18M7 14h3" />
      <path d="M6 6V5a1 1 0 0 1 1-1h10" />
    </svg>
  );
}

export function EvaluationIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M4 20V4M4 20h16" />
      <path d="M8 16v-4M12 16V7M16 16v-6M20 16V9" />
    </svg>
  );
}

export function EvidenceIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M12 11a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z" />
      <path d="M6 6.5A9 9 0 0 1 20 12v3" />
      <path d="M4 10v2a8 8 0 0 0 3 6.3" />
      <path d="M8 12a4 4 0 0 1 8 0v5" />
      <path d="M12 15v5" />
    </svg>
  );
}

export function PlayIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="m8 5 11 7-11 7V5Z" />
    </svg>
  );
}

export function RefreshIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M20 11a8 8 0 1 0-2.3 6.7" />
      <path d="M20 4v7h-7" />
    </svg>
  );
}

export function AlertIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M12 3 2.7 20h18.6L12 3Z" />
      <path d="M12 9v5M12 17.2v.1" />
    </svg>
  );
}

export function EmptyIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M3 9h18M8 13h8M8 16.5h5" />
    </svg>
  );
}

export function ArrowIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M4 12h15M14 7l5 5-5 5" />
    </svg>
  );
}

export function CheckIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="m4 12.5 5 5L20 6" />
    </svg>
  );
}

export function SkipIcon(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M5 5v14M19 5v14M9 12h6" />
    </svg>
  );
}
