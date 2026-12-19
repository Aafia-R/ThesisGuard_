// Student-facing wording. Keys are the backend's identifiers; the labels match
// backend/modules/thesis_analysis/aspects.py and the examiner roles in the project spec.

export const ASPECTS: { key: string; label: string }[] = [
  { key: "research_problem", label: "Research problem and objectives" },
  { key: "literature_gap", label: "Literature gap and novelty" },
  { key: "methodology", label: "Methodology" },
  { key: "technical_design", label: "Technical design and implementation" },
  { key: "results", label: "Results and interpretation" },
  { key: "limitations", label: "Limitations and threats to validity" },
  { key: "contributions", label: "Contributions and future work" },
];

export function aspectLabel(key: string): string {
  return ASPECTS.find((a) => a.key === key)?.label ?? key.replace(/_/g, " ");
}

export const EXAMINERS: Record<string, { name: string; focus: string }> = {
  research_methodologist: { name: "Research Methodologist", focus: "design, sampling, validity and methods" },
  research_critic: { name: "Research Critic", focus: "the research gap, novelty and alternative explanations" },
  technical_examiner: { name: "Technical Examiner", focus: "technical decisions, implementation and results" },
};

export function examinerName(key: string): string {
  return EXAMINERS[key]?.name ?? key.replace(/_/g, " ");
}

export const DIFFICULTY: Record<string, string> = {
  justify: "Justify a choice",
  probe: "Probe alternatives",
  challenge: "Challenge",
};

export const OUTCOME: Record<string, { label: string; tone: "good" | "mid" | "low" }> = {
  strong: { label: "Strong answer", tone: "good" },
  partial: { label: "Partly there", tone: "mid" },
  weak: { label: "Needs more work", tone: "low" },
};

export const ITEM_STATUS: Record<string, string> = {
  stated: "Stated in your thesis",
  inferred: "Inferred by the AI",
  contradictory: "Your thesis seems inconsistent here",
  uncertain: "Unclear from your thesis",
  missing: "Not found in your thesis",
  not_assessed: "Not assessed",
};

export const BAND: Record<string, string> = {
  ready: "Looking ready",
  developing: "Developing",
  needs_work: "Needs work",
  not_assessed: "Not assessed yet",
  not_enough_answers: "Too early to tell",
};

export function formatDate(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
