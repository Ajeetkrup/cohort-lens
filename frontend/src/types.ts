export type BsaCutoff = 5 | 10 | 15 | 20;

export const VALID_BSA_CUTOFFS: readonly BsaCutoff[] = [5, 10, 15, 20];

export type SpanType =
  | "plaque_psoriasis"
  | "bsa_measurement"
  | "topical_failure"
  | "topical_controlled"
  | "topical_naive"
  | "topical_mention"
  | "biologic_ever_use"
  | "biologic_current_use";

export type Subject = "patient" | "family" | "other";

export type Assertion = "affirmed" | "negated" | "historical" | "uncertain";

export type CriterionKey =
  | "active_plaque_psoriasis"
  | "current_bsa"
  | "prior_topical_failure"
  | "no_prior_biologic";

export const CRITERION_ORDER: readonly CriterionKey[] = [
  "active_plaque_psoriasis",
  "current_bsa",
  "prior_topical_failure",
  "no_prior_biologic",
];

export type CriterionStatus = "Passed" | "Failed" | "Unresolved";

export type Decision = "Match" | "Exclude" | "Review";

export type StructuredDecision = "Match" | "Exclude";

export type CompareCellKey =
  | "matched_both"
  | "removed_by_notes"
  | "review_from_screen_match"
  | "added_by_notes"
  | "excluded_both"
  | "review_from_screen_exclude";

export type ResolutionState =
  | "cited_span"
  | "structured_only"
  | "structured_and_span"
  | "missing_in_chart"
  | "conflicting_sources"
  | "uncertain_or_ambiguous"
  | "contract_error";

export type MedicationClass = "topical_psoriasis" | "biologic" | "other";

export type DispenseStatus = "completed" | "cancelled" | "entered-in-error";

export type EvalMode =
  | "structured_screen"
  | "chart_strict_binary"
  | "chart_with_review";

export type MissingEvidenceScope =
  | "latest_note"
  | "all_notes"
  | "dispense_history"
  | "structured_and_notes";

export interface HealthResponse {
  status: "ok";
  dataset_version: string;
  model_version: string;
  rules_version: string;
  dev_count: number;
  valid_bsa_cutoffs: BsaCutoff[];
  holdout_available: boolean;
}

export interface EvidenceFinding {
  finding_id: string;
  patient_id: string;
  source_id: string;
  source_date: string;
  char_start: number;
  char_end: number;
  exact_quote: string;
  criterion: CriterionKey;
  span_type: SpanType;
  subject: Subject;
  assertion: Assertion;
  confidence: number;
  value_min: number | null;
  value_max: number | null;
  unit: string | null;
  verified: boolean;
}

export interface MissingEvidence {
  criterion: CriterionKey;
  reason: string;
  source_scope: MissingEvidenceScope;
}

export interface ContractError {
  patient_id: string;
  source_id: string;
  criterion: CriterionKey;
  span_type: SpanType;
  char_start: number;
  char_end: number;
  expected_quote: string;
  actual_slice: string;
  message: string;
}

export interface CriterionResult {
  key: CriterionKey;
  index: number;
  label: string;
  raw_status: CriterionStatus;
  effective_status: CriterionStatus;
  mapped_by_review_off: boolean;
  resolution_state: ResolutionState;
  rationale: string;
  cited_finding_ids: string[];
  missing_evidence: MissingEvidence[];
  conflict_summary: string | null;
  related_dispense_ids: string[];
}

export interface ParsedCondition {
  id: string;
  code: string;
  system: string;
  display: string;
  clinical_status: string;
  verification_status: string | null;
  recorded_date: string | null;
}

export interface ParsedDispense {
  id: string;
  medication_name: string;
  medication_class: MedicationClass;
  status: DispenseStatus;
  when_handed_over: string | null;
  days_supply: number | null;
}

export interface ParsedNote {
  id: string;
  date: string;
  title: string;
  author: string;
  text: string;
  is_latest: boolean;
}

export interface MatrixCellSummary {
  key: CompareCellKey;
  label: string;
  structured: StructuredDecision;
  chart: Decision;
  count: number;
  share: number;
}

export interface MatrixCell extends MatrixCellSummary {
  patient_ids: string[];
}

export interface ReviewChangedRecord {
  patient_id: string;
  from_decision: Decision;
  to_decision: Decision;
  gold_decision: Decision;
  trigger_criteria: CriterionKey[];
  trigger_labels: string[];
}

export interface ReviewToggleDelta {
  changed_count: number;
  changed_patient_ids: string[];
  review_to_exclude_count: number;
  match_count_with_review: number;
  match_count_strict_binary: number;
  match_precision_with_review: number | null;
  match_precision_strict_binary: number | null;
  match_recall_with_review: number | null;
  match_recall_strict_binary: number | null;
  false_exclusions_delta: number;
  forced_exclusions_of_gold_review_delta: number;
  review_workload_delta: number;
  changed_records: ReviewChangedRecord[];
}

export interface CohortRecordSummary {
  patient_id: string;
  full_name: string;
  age: number;
  gender: string;
  active_l40_0: boolean;
  primary_codes: string[];
  completed_topical_fills: number;
  completed_biologic_fills: number;
  dispense_history_complete: boolean;
  note_count: number;
  latest_note_date: string;
  structured_decision: StructuredDecision;
  chart_decision: Decision;
  chart_decision_with_review: Decision;
  chart_decision_strict_binary: Decision;
  compare_cell: CompareCellKey;
  compare_cell_label: string;
  changed_by_review_toggle: boolean;
  toggle_trigger_criteria: CriterionKey[];
  criteria_statuses: Record<CriterionKey, CriterionStatus>;
  criteria_raw_statuses: Record<CriterionKey, CriterionStatus>;
  latest_bsa_display: string | null;
  scenario_hint: string | null;
  gold_decision: Decision;
}

export interface CohortResponse {
  bsa_cutoff: BsaCutoff;
  review_enabled: boolean;
  dataset_version: string;
  model_version: string;
  rules_version: string;
  total_count: number;
  structured_counts: Record<StructuredDecision, number>;
  chart_counts: Record<Decision, number>;
  matrix: MatrixCell[];
  review_toggle_delta: ReviewToggleDelta;
  records: CohortRecordSummary[];
}

export interface RecordDetail {
  patient_id: string;
  full_name: string;
  birth_date: string;
  age: number;
  gender: string;
  bsa_cutoff: BsaCutoff;
  review_enabled: boolean;
  dispense_history_complete: boolean;
  conditions: ParsedCondition[];
  dispenses: ParsedDispense[];
  notes: ParsedNote[];
  structured_decision: StructuredDecision;
  structured_reasons: string[];
  chart_decision: Decision;
  chart_decision_with_review: Decision;
  chart_decision_strict_binary: Decision;
  compare_cell: CompareCellKey;
  compare_cell_label: string;
  changed_by_review_toggle: boolean;
  toggle_trigger_criteria: CriterionKey[];
  criteria: CriterionResult[];
  findings: EvidenceFinding[];
  contract_errors: ContractError[];
  gold_decision: Decision;
  gold_criteria: Record<CriterionKey, CriterionStatus>;
}

export interface TraceabilityMetrics {
  total_spans: number;
  verified_spans: number;
  contract_errors: number;
  verification_rate: number;
}

export interface ModeMetrics {
  mode: EvalMode;
  label: string;
  tp: number;
  fp: number;
  fn: number;
  match_precision: number | null;
  match_recall: number | null;
  predicted_counts: Record<Decision, number>;
  false_matches: number;
  false_exclusions: number;
  forced_exclusions_of_gold_review: number;
  deferred_count: number;
  deferred_share: number;
  screen_match_to_review: number;
  screen_exclude_to_review: number;
  review_cap_checked: boolean;
  review_cap_exceeded: boolean;
  confusion_matrix: number[][];
  confusion_labels: string[];
  shift_matrix_2x3: MatrixCellSummary[];
}

export interface SplitMetrics {
  split_name: "dev_60" | "holdout_20";
  label: string;
  n: number;
  reference_counts: Record<Decision, number>;
  gold_review_share: number;
  modes: Record<EvalMode, ModeMetrics>;
  traceability: TraceabilityMetrics;
}

export interface EvalRunResponse {
  bsa_cutoff: BsaCutoff;
  dataset_version: string;
  model_version: string;
  rules_version: string;
  run_timestamp: string;
  duration_ms: number;
  dev: SplitMetrics;
  holdout: SplitMetrics;
}

export type ActiveTab = "compare" | "records" | "inspector" | "evaluation";

