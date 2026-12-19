import type { CriterionKey, DispenseStatus, MedicationClass, ResolutionState, SpanType } from "./types";

export const FEATURED_PAIRS = [
  {
    title: "Ruled out or still possible?",
    summary: "Compare two notes with nearly identical wording and different levels of certainty.",
    primaryId: "PAT-DEV-001", secondaryId: "PAT-DEV-002",
  },
  {
    title: "Did the patient use a biologic?",
    summary: "See how office samples and a disputed prescription fill affect the decision.",
    primaryId: "PAT-DEV-003", secondaryId: "PAT-DEV-004",
  },
] as const;

export const CRITERIA: Record<CriterionKey, string> = {
  active_plaque_psoriasis: "Active plaque psoriasis",
  current_bsa: "Current body surface area",
  prior_topical_failure: "Prior topical failure",
  no_prior_biologic: "No prior biologic exposure",
};

export const states: Record<ResolutionState, string> = {
  cited_span: "Chart evidence",
  structured_only: "Fill history",
  structured_and_span: "Fill history and notes",
  missing_in_chart: "Missing in chart",
  conflicting_sources: "Conflicting sources",
  uncertain_or_ambiguous: "Uncertain evidence",
  contract_error: "Evidence verification failed",
};

export function formatDecision(decision: string) {
  return decision === "Review" ? "Sent to review" : decision;
}

export function formatSpanType(spanType: SpanType) {
  return spanType.replaceAll("_", " ");
}

export function formatMedClass(medClass: MedicationClass) {
  if (medClass === "topical_psoriasis") return "Topical";
  return medClass === "biologic" ? "Biologic" : "Other";
}

export function formatDispenseStatus(status: DispenseStatus) {
  if (status === "entered-in-error") return "Entered in error";
  return status === "cancelled" ? "Cancelled" : "Completed";
}

export function formatPercent(value: number | null, decimals = 1) {
  if (value === null || !Number.isFinite(value)) return "unavailable";
  return `${(value * 100).toFixed(decimals)}%`;
}

export function signed(value: number) {
  return value > 0 ? "+" + value : String(value);
}

export function formatFindingValue(min: number | null, max: number | null, unit: string | null) {
  if (min === null && max === null) return "—";
  if (min !== null && max !== null && min !== max) return `${min}–${max}${unit ?? ""}`;
  return `${min ?? max}${unit ?? ""}`;
}

export function dateLabel(value: string | null) {
  return value ? new Date(value).toLocaleDateString("en-US", {
    month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
  }) : "—";
}
