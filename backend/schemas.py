"""Pydantic v2 contracts and shared constants for Cohort Lens (Draft 0.5)."""

from typing import Literal

from pydantic import BaseModel, Field

DATASET_VERSION = "0.5.0"
MODEL_VERSION = "0.5.0-logreg-tfidf"
RULES_VERSION = "0.5.0"
VALID_BSA_CUTOFFS = (5, 10, 15, 20)
DISPENSE_COMPLETE_EXT_URL = (
    "https://cohort-lens.example/fhir/StructureDefinition/dispense-history-complete"
)
MED_CLASS_EXT_URL = (
    "https://cohort-lens.example/fhir/StructureDefinition/medication-class"
)
ICD10CM_SYSTEM = "http://hl7.org/fhir/sid/icd-10-cm"

SpanType = Literal[
    "plaque_psoriasis",
    "bsa_measurement",
    "topical_failure",
    "topical_controlled",
    "topical_naive",
    "topical_mention",
    "biologic_ever_use",
    "biologic_current_use",
]
Subject = Literal["patient", "family", "other"]
Assertion = Literal["affirmed", "negated", "historical", "uncertain"]
CriterionKey = Literal[
    "active_plaque_psoriasis",
    "current_bsa",
    "prior_topical_failure",
    "no_prior_biologic",
]
CriterionStatus = Literal["Passed", "Failed", "Unresolved"]
Decision = Literal["Match", "Exclude", "Review"]
StructuredDecision = Literal["Match", "Exclude"]
CompareCellKey = Literal[
    "matched_both",
    "removed_by_notes",
    "review_from_screen_match",
    "added_by_notes",
    "excluded_both",
    "review_from_screen_exclude",
]
ResolutionState = Literal[
    "cited_span",
    "structured_only",
    "structured_and_span",
    "missing_in_chart",
    "conflicting_sources",
    "uncertain_or_ambiguous",
    "contract_error",
]
MedicationClass = Literal["topical_psoriasis", "biologic", "other"]
DispenseStatus = Literal["completed", "cancelled", "entered-in-error"]
EvalMode = Literal["structured_screen", "chart_strict_binary", "chart_with_review"]

COMPARE_CELL_LABELS: dict[CompareCellKey, str] = {
    "matched_both": "Matched in both",
    "removed_by_notes": "Removed by notes",
    "review_from_screen_match": "Review (from screen match)",
    "added_by_notes": "Added by notes",
    "excluded_both": "Excluded in both",
    "review_from_screen_exclude": "Review (from screen exclude)",
}

COMPARE_CELL_ORDER: tuple[tuple[CompareCellKey, StructuredDecision, Decision], ...] = (
    ("matched_both", "Match", "Match"),
    ("removed_by_notes", "Match", "Exclude"),
    ("review_from_screen_match", "Match", "Review"),
    ("added_by_notes", "Exclude", "Match"),
    ("excluded_both", "Exclude", "Exclude"),
    ("review_from_screen_exclude", "Exclude", "Review"),
)

_COMPARE_CELL_LOOKUP: dict[tuple[StructuredDecision, Decision], CompareCellKey] = {
    (structured, chart): key for key, structured, chart in COMPARE_CELL_ORDER
}

CRITERION_META: dict[CriterionKey, tuple[int, str]] = {
    "active_plaque_psoriasis": (1, "Active plaque psoriasis"),
    "current_bsa": (2, "Current BSA ≥ cutoff"),
    "prior_topical_failure": (3, "Prior topical failure"),
    "no_prior_biologic": (4, "No prior biologic exposure"),
}


class CandidateSpan(BaseModel):
    span_id: str
    patient_id: str
    source_id: str
    source_date: str
    char_start: int
    char_end: int
    exact_quote: str
    criterion: CriterionKey
    span_type: SpanType
    sentence: str
    clause: str
    sentence_char_start: int
    value_min: float | None = None
    value_max: float | None = None
    unit: str | None = None
    explicit_resolved: bool = False


class EvidenceFinding(BaseModel):
    finding_id: str
    patient_id: str
    source_id: str
    source_date: str
    char_start: int
    char_end: int
    exact_quote: str
    criterion: CriterionKey
    span_type: SpanType
    subject: Subject
    assertion: Assertion
    confidence: float = Field(ge=0.0, le=1.0)
    value_min: float | None = None
    value_max: float | None = None
    unit: str | None = None
    verified: bool = True


class MissingEvidence(BaseModel):
    criterion: CriterionKey
    reason: str
    source_scope: Literal[
        "latest_note", "all_notes", "dispense_history", "structured_and_notes"
    ]


class ContractError(BaseModel):
    patient_id: str
    source_id: str
    criterion: CriterionKey
    span_type: SpanType
    char_start: int
    char_end: int
    expected_quote: str
    actual_slice: str
    message: str


class CriterionResult(BaseModel):
    key: CriterionKey
    index: int
    label: str
    raw_status: CriterionStatus
    effective_status: CriterionStatus
    mapped_by_review_off: bool
    resolution_state: ResolutionState
    rationale: str
    cited_finding_ids: list[str]
    missing_evidence: list[MissingEvidence]
    conflict_summary: str | None = None
    related_dispense_ids: list[str]


class ParsedCondition(BaseModel):
    id: str
    code: str
    system: str
    display: str
    clinical_status: str
    verification_status: str | None = None
    recorded_date: str | None = None


class ParsedDispense(BaseModel):
    id: str
    medication_name: str
    medication_class: MedicationClass
    status: DispenseStatus
    when_handed_over: str | None = None
    days_supply: int | None = None


class ParsedNote(BaseModel):
    id: str
    date: str
    title: str
    author: str
    text: str
    is_latest: bool = False


class ParsedPatientRecord(BaseModel):
    patient_id: str
    full_name: str
    birth_date: str
    age: int
    gender: str
    dispense_history_complete: bool
    conditions: list[ParsedCondition]
    dispenses: list[ParsedDispense]
    notes: list[ParsedNote]


class BaselineResult(BaseModel):
    decision: StructuredDecision
    has_active_l40_0: bool
    completed_topical_count: int
    completed_biologic_count: int
    reasons: list[str]


class GoldBSALabel(BaseModel):
    status_override: CriterionStatus | None = None
    value_min: float | None = None
    value_max: float | None = None


class GoldRecordLabel(BaseModel):
    patient_id: str
    scenario_tag: str
    c1_active_plaque_psoriasis: CriterionStatus
    c2_latest_bsa: GoldBSALabel
    c3_prior_topical_failure: CriterionStatus
    c4_no_prior_biologic: CriterionStatus


class GoldLabelFile(BaseModel):
    dataset_version: str
    split: Literal["dev_60", "holdout_20"]
    seed: int
    records: dict[str, GoldRecordLabel]


class MatrixCellSummary(BaseModel):
    key: CompareCellKey
    label: str
    structured: StructuredDecision
    chart: Decision
    count: int
    share: float


class MatrixCell(MatrixCellSummary):
    patient_ids: list[str]


class ReviewChangedRecord(BaseModel):
    patient_id: str
    from_decision: Decision
    to_decision: Decision
    gold_decision: Decision
    trigger_criteria: list[CriterionKey]
    trigger_labels: list[str]


class ReviewToggleDelta(BaseModel):
    changed_count: int
    changed_patient_ids: list[str]
    review_to_exclude_count: int
    match_count_with_review: int
    match_count_strict_binary: int
    match_precision_with_review: float | None
    match_precision_strict_binary: float | None
    match_recall_with_review: float | None
    match_recall_strict_binary: float | None
    false_exclusions_delta: int
    forced_exclusions_of_gold_review_delta: int
    review_workload_delta: float
    changed_records: list[ReviewChangedRecord]


class CohortRecordSummary(BaseModel):
    patient_id: str
    full_name: str
    age: int
    gender: str
    active_l40_0: bool
    primary_codes: list[str]
    completed_topical_fills: int
    completed_biologic_fills: int
    dispense_history_complete: bool
    note_count: int
    latest_note_date: str
    structured_decision: StructuredDecision
    chart_decision: Decision
    chart_decision_with_review: Decision
    chart_decision_strict_binary: Decision
    compare_cell: CompareCellKey
    compare_cell_label: str
    changed_by_review_toggle: bool
    toggle_trigger_criteria: list[CriterionKey]
    criteria_statuses: dict[CriterionKey, CriterionStatus]
    criteria_raw_statuses: dict[CriterionKey, CriterionStatus]
    latest_bsa_display: str | None = None
    scenario_hint: str | None = None
    gold_decision: Decision


class CohortResponse(BaseModel):
    bsa_cutoff: int
    review_enabled: bool
    dataset_version: str
    model_version: str
    rules_version: str
    total_count: int
    structured_counts: dict[StructuredDecision, int]
    chart_counts: dict[Decision, int]
    matrix: list[MatrixCell]
    review_toggle_delta: ReviewToggleDelta
    records: list[CohortRecordSummary]


class RecordDetail(BaseModel):
    patient_id: str
    full_name: str
    birth_date: str
    age: int
    gender: str
    bsa_cutoff: int
    review_enabled: bool
    dispense_history_complete: bool
    conditions: list[ParsedCondition]
    dispenses: list[ParsedDispense]
    notes: list[ParsedNote]
    structured_decision: StructuredDecision
    structured_reasons: list[str]
    chart_decision: Decision
    chart_decision_with_review: Decision
    chart_decision_strict_binary: Decision
    compare_cell: CompareCellKey
    compare_cell_label: str
    changed_by_review_toggle: bool
    toggle_trigger_criteria: list[CriterionKey]
    criteria: list[CriterionResult]
    findings: list[EvidenceFinding]
    contract_errors: list[ContractError]
    gold_decision: Decision
    gold_criteria: dict[CriterionKey, CriterionStatus]


class TraceabilityMetrics(BaseModel):
    total_spans: int
    verified_spans: int
    contract_errors: int
    verification_rate: float


class ModeMetrics(BaseModel):
    mode: EvalMode
    label: str
    tp: int
    fp: int
    fn: int
    match_precision: float | None
    match_recall: float | None
    predicted_counts: dict[Decision, int]
    false_matches: int
    false_exclusions: int
    forced_exclusions_of_gold_review: int
    deferred_count: int
    deferred_share: float
    screen_match_to_review: int
    screen_exclude_to_review: int
    review_cap_checked: bool
    review_cap_exceeded: bool
    confusion_matrix: list[list[int]]
    confusion_labels: list[str]
    shift_matrix_2x3: list[MatrixCellSummary]


class SplitMetrics(BaseModel):
    split_name: Literal["dev_60", "holdout_20"]
    label: str
    n: int
    reference_counts: dict[Decision, int]
    gold_review_share: float
    modes: dict[EvalMode, ModeMetrics]
    traceability: TraceabilityMetrics


class EvalRunResponse(BaseModel):
    bsa_cutoff: int
    dataset_version: str
    model_version: str
    rules_version: str
    run_timestamp: str
    duration_ms: float
    dev: SplitMetrics
    holdout: SplitMetrics


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    dataset_version: str
    model_version: str
    rules_version: str
    dev_count: int
    valid_bsa_cutoffs: list[int]
    holdout_available: bool = True


def get_compare_cell(
    structured: StructuredDecision, chart: Decision
) -> tuple[CompareCellKey, str]:
    """Return the (key, display label) for a structured-vs-chart decision pair."""
    key = _COMPARE_CELL_LOOKUP[(structured, chart)]
    return key, COMPARE_CELL_LABELS[key]
