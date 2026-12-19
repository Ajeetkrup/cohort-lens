"""End-to-end tests for the 8 named edge cases plus extended deterministic rule-engine unit tests."""

from __future__ import annotations

import pytest

from backend.baseline import run_baseline
from backend.data_loader import load_dev_record_by_id
from backend.evaluation import compute_mode_metrics
from backend.pipeline import evaluate_record
from backend.rules import evaluate_criteria
from backend.schemas import (
    EvidenceFinding,
    ICD10CM_SYSTEM,
    ParsedCondition,
    ParsedDispense,
    ParsedNote,
    ParsedPatientRecord,
)


def _crit_map(criteria):
    return {c.key: c for c in criteria}


def _make_record(
    *,
    patient_id: str = "PAT-SYN-001",
    notes: list[ParsedNote] | None = None,
    dispenses: list[ParsedDispense] | None = None,
    dispense_history_complete: bool = True,
    conditions: list[ParsedCondition] | None = None,
) -> ParsedPatientRecord:
    if notes is None:
        notes = [
            ParsedNote(
                id="NOTE-1",
                date="2026-11-20",
                title="Dermatology Progress Note",
                author="Dr. Test",
                text=(
                    "Active plaque psoriasis involving elbows. "
                    "Current BSA 12%. "
                    "Failed prior clobetasol cream. "
                    "Strictly biologic-naive. "
                    "Not currently on biologics. "
                    "Prior adalimumab starter samples from outside clinic. "
                    "Never tried topicals. "
                    "Well-controlled on triamcinolone. "
                    "Plaque psoriasis ruled out today. "
                    "Spouse has plaque psoriasis."
                ),
                is_latest=True,
            )
        ]
    if conditions is None:
        conditions = [
            ParsedCondition(
                id="COND-1",
                code="L40.0",
                system=ICD10CM_SYSTEM,
                display="Psoriasis vulgaris",
                clinical_status="active",
                verification_status="confirmed",
                recorded_date="2025-01-10",
            )
        ]
    if dispenses is None:
        dispenses = [
            ParsedDispense(
                id="DISP-TOP-1",
                medication_name="Clobetasol propionate 0.05% cream",
                medication_class="topical_psoriasis",
                status="completed",
                when_handed_over="2026-06-01",
                days_supply=30,
            )
        ]
    return ParsedPatientRecord(
        patient_id=patient_id,
        full_name="Test Patient",
        birth_date="1985-04-12",
        age=41,
        gender="female",
        dispense_history_complete=dispense_history_complete,
        conditions=conditions,
        dispenses=dispenses,
        notes=notes,
    )


def _finding(
    record: ParsedPatientRecord,
    *,
    finding_id: str,
    note_id: str = "NOTE-1",
    quote: str,
    criterion: str,
    span_type: str,
    subject: str = "patient",
    assertion: str = "affirmed",
    confidence: float = 0.9,
    value_min: float | None = None,
    value_max: float | None = None,
    unit: str | None = None,
) -> EvidenceFinding:
    note = next(n for n in record.notes if n.id == note_id)
    start = note.text.index(quote)
    end = start + len(quote)
    return EvidenceFinding(
        finding_id=finding_id,
        patient_id=record.patient_id,
        source_id=note.id,
        source_date=note.date,
        char_start=start,
        char_end=end,
        exact_quote=quote,
        criterion=criterion,
        span_type=span_type,
        subject=subject,
        assertion=assertion,
        confidence=confidence,
        value_min=value_min,
        value_max=value_max,
        unit=unit,
        verified=True,
    )


def _baseline_passing_findings(record: ParsedPatientRecord) -> list[EvidenceFinding]:
    """Findings on default NOTE-1 that cleanly pass C1, C2 (12%), C3, and C4."""
    return [
        _finding(
            record,
            finding_id="F-C1",
            quote="Active plaque psoriasis",
            criterion="active_plaque_psoriasis",
            span_type="plaque_psoriasis",
            assertion="affirmed",
        ),
        _finding(
            record,
            finding_id="F-C2",
            quote="BSA 12%",
            criterion="current_bsa",
            span_type="bsa_measurement",
            assertion="affirmed",
            value_min=12.0,
            value_max=12.0,
            unit="%",
        ),
        _finding(
            record,
            finding_id="F-C3",
            quote="Failed prior clobetasol cream",
            criterion="prior_topical_failure",
            span_type="topical_failure",
            assertion="historical",
        ),
        _finding(
            record,
            finding_id="F-C4",
            quote="Strictly biologic-naive",
            criterion="no_prior_biologic",
            span_type="biologic_ever_use",
            assertion="negated",
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Eight required named edge cases (end-to-end 3-stage pipeline + rules)
# ---------------------------------------------------------------------------


def test_edge_1_direct_negation_pat_dev_001() -> None:
    rec = load_dev_record_by_id("PAT-DEV-001")
    assert rec is not None
    assert any("Plaque psoriasis was ruled out." in n.text for n in rec.notes)

    out = evaluate_record(rec, bsa_cutoff=10, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert out.baseline.decision == "Match"
    assert cmap["active_plaque_psoriasis"].raw_status == "Failed"
    assert out.decision == "Exclude"
    assert out.compare_cell == "removed_by_notes"
    assert out.contract_errors == []


def test_edge_2_diagnostic_uncertainty_pat_dev_002() -> None:
    rec = load_dev_record_by_id("PAT-DEV-002")
    assert rec is not None
    assert any("Plaque psoriasis cannot be ruled out." in n.text for n in rec.notes)

    out = evaluate_record(rec, bsa_cutoff=10, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert out.baseline.decision == "Match"
    assert cmap["active_plaque_psoriasis"].raw_status == "Unresolved"
    assert out.decision == "Review"
    assert out.compare_cell == "review_from_screen_match"
    assert out.contract_errors == []


def test_edge_3_unbilled_biologic_samples_pat_dev_003() -> None:
    rec = load_dev_record_by_id("PAT-DEV-003")
    assert rec is not None
    assert any(
        "Failed prior adalimumab starter samples from outside clinic." in n.text
        for n in rec.notes
    )

    out = evaluate_record(rec, bsa_cutoff=10, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert out.baseline.decision == "Match"
    assert cmap["no_prior_biologic"].raw_status == "Failed"
    assert out.decision == "Exclude"
    assert out.compare_cell == "removed_by_notes"
    assert out.contract_errors == []


def test_edge_4_claim_vs_note_biologic_conflict_pat_dev_004() -> None:
    rec = load_dev_record_by_id("PAT-DEV-004")
    assert rec is not None
    assert any(
        "Strictly biologic-naive; prior authorization was canceled and never dispensed." in n.text
        for n in rec.notes
    )
    assert any(
        d.medication_class == "biologic" and d.status == "completed" for d in rec.dispenses
    )

    out = evaluate_record(rec, bsa_cutoff=10, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert out.baseline.decision == "Exclude"
    assert cmap["no_prior_biologic"].raw_status == "Unresolved"
    assert cmap["no_prior_biologic"].resolution_state == "conflicting_sources"
    assert cmap["no_prior_biologic"].conflict_summary
    assert out.decision == "Review"
    assert out.compare_cell == "review_from_screen_exclude"
    assert out.contract_errors == []


def test_edge_5_family_history_pat_dev_005() -> None:
    rec = load_dev_record_by_id("PAT-DEV-005")
    assert rec is not None

    out = evaluate_record(rec, bsa_cutoff=10, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert cmap["active_plaque_psoriasis"].raw_status == "Unresolved"
    assert out.decision == "Review"
    assert out.contract_errors == []


def test_edge_6_resolved_historical_disease_pat_dev_006() -> None:
    rec = load_dev_record_by_id("PAT-DEV-006")
    assert rec is not None

    out = evaluate_record(rec, bsa_cutoff=10, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert cmap["active_plaque_psoriasis"].raw_status == "Failed"
    assert cmap["current_bsa"].raw_status == "Failed"
    assert out.decision == "Exclude"
    assert out.contract_errors == []


def test_edge_7_topical_fill_without_failure_pat_dev_007() -> None:
    rec = load_dev_record_by_id("PAT-DEV-007")
    assert rec is not None

    out = evaluate_record(rec, bsa_cutoff=10, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert cmap["prior_topical_failure"].raw_status == "Unresolved"
    assert out.decision == "Review"
    assert out.contract_errors == []


@pytest.mark.parametrize(
    ("bsa", "expected_c2", "expected_decision"),
    [
        (5, "Passed", "Match"),
        (10, "Passed", "Match"),
        (15, "Failed", "Exclude"),
        (20, "Failed", "Exclude"),
    ],
)
def test_edge_8_bsa_exact_cutoff_pat_dev_008(
    bsa: int, expected_c2: str, expected_decision: str
) -> None:
    rec = load_dev_record_by_id("PAT-DEV-008")
    assert rec is not None

    out = evaluate_record(rec, bsa_cutoff=bsa, review_enabled=True)
    cmap = _crit_map(out.criteria)
    assert cmap["current_bsa"].raw_status == expected_c2
    assert out.decision == expected_decision
    assert out.contract_errors == []


# ---------------------------------------------------------------------------
# 2. Extended deterministic rule-engine unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bsa", "expected_c2", "expected_decision"),
    [
        (5, "Passed", "Match"),
        (10, "Unresolved", "Review"),
        (15, "Failed", "Exclude"),
        (20, "Failed", "Exclude"),
    ],
)
def test_rule_bsa_spanning_range(bsa: int, expected_c2: str, expected_decision: str) -> None:
    note = ParsedNote(
        id="NOTE-1",
        date="2026-11-20",
        title="Note",
        author="Dr. Test",
        text="Active plaque psoriasis. BSA 8-12%. Failed topical cream. Biologic-naive.",
        is_latest=True,
    )
    rec = _make_record(notes=[note])
    findings = [
        _finding(rec, finding_id="F1", quote="Active plaque psoriasis", criterion="active_plaque_psoriasis", span_type="plaque_psoriasis"),
        _finding(rec, finding_id="F2", quote="BSA 8-12%", criterion="current_bsa", span_type="bsa_measurement", value_min=8.0, value_max=12.0, unit="%"),
        _finding(rec, finding_id="F3", quote="Failed topical cream", criterion="prior_topical_failure", span_type="topical_failure", assertion="historical"),
        _finding(rec, finding_id="F4", quote="Biologic-naive", criterion="no_prior_biologic", span_type="biologic_ever_use", assertion="negated"),
    ]
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=bsa, review_enabled=True)
    assert errors == []
    assert _crit_map(criteria)["current_bsa"].raw_status == expected_c2
    assert active_dec == expected_decision


@pytest.mark.parametrize(
    ("quote", "vmin", "vmax", "expected_c2"),
    [
        ("BSA 12-15%", 12.0, 15.0, "Passed"),
        ("BSA 5-8%", 5.0, 8.0, "Failed"),
    ],
)
def test_rule_bsa_non_spanning_ranges(quote: str, vmin: float, vmax: float, expected_c2: str) -> None:
    note = ParsedNote(
        id="NOTE-1",
        date="2026-11-20",
        title="Note",
        author="Dr. Test",
        text=f"Active plaque psoriasis. {quote}. Failed topical cream. Biologic-naive.",
        is_latest=True,
    )
    rec = _make_record(notes=[note])
    findings = [
        _finding(rec, finding_id="F1", quote="Active plaque psoriasis", criterion="active_plaque_psoriasis", span_type="plaque_psoriasis"),
        _finding(rec, finding_id="F2", quote=quote, criterion="current_bsa", span_type="bsa_measurement", value_min=vmin, value_max=vmax, unit="%"),
        _finding(rec, finding_id="F3", quote="Failed topical cream", criterion="prior_topical_failure", span_type="topical_failure", assertion="historical"),
        _finding(rec, finding_id="F4", quote="Biologic-naive", criterion="no_prior_biologic", span_type="biologic_ever_use", assertion="negated"),
    ]
    criteria, _, errors, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    assert _crit_map(criteria)["current_bsa"].raw_status == expected_c2


def test_rule_latest_note_overall_stale_bsa_not_carried_forward() -> None:
    newer = ParsedNote(
        id="NOTE-NEW",
        date="2026-11-25",
        title="Follow-up",
        author="Dr. Test",
        text="Active plaque psoriasis persists. Failed topical therapy. Biologic-naive.",
        is_latest=True,
    )
    older = ParsedNote(
        id="NOTE-OLD",
        date="2026-08-10",
        title="Initial",
        author="Dr. Test",
        text="Plaque psoriasis present. BSA 15%.",
        is_latest=False,
    )
    rec = _make_record(notes=[newer, older])
    findings = [
        _finding(rec, finding_id="F1", note_id="NOTE-NEW", quote="Active plaque psoriasis", criterion="active_plaque_psoriasis", span_type="plaque_psoriasis"),
        _finding(rec, finding_id="F2", note_id="NOTE-OLD", quote="BSA 15%", criterion="current_bsa", span_type="bsa_measurement", value_min=15.0, value_max=15.0, unit="%"),
        _finding(rec, finding_id="F3", note_id="NOTE-NEW", quote="Failed topical therapy", criterion="prior_topical_failure", span_type="topical_failure", assertion="historical"),
        _finding(rec, finding_id="F4", note_id="NOTE-NEW", quote="Biologic-naive", criterion="no_prior_biologic", span_type="biologic_ever_use", assertion="negated"),
    ]
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c2 = _crit_map(criteria)["current_bsa"]
    assert c2.raw_status == "Unresolved"
    assert c2.resolution_state == "missing_in_chart"
    assert any(m.source_scope == "latest_note" for m in c2.missing_evidence)
    assert active_dec == "Review"


def test_rule_incomplete_dispense_history_with_biologic_naive_is_unresolved() -> None:
    rec = _make_record(dispense_history_complete=False)
    findings = _baseline_passing_findings(rec)  # includes negated biologic_ever_use
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c4 = _crit_map(criteria)["no_prior_biologic"]
    assert c4.raw_status == "Unresolved"
    assert active_dec == "Review"


def test_rule_incomplete_dispense_history_overridden_by_historical_biologic() -> None:
    rec = _make_record(dispense_history_complete=False)
    findings = [f for f in _baseline_passing_findings(rec) if f.criterion != "no_prior_biologic"]
    findings.append(
        _finding(
            rec,
            finding_id="F-C4-HIST",
            quote="Prior adalimumab starter samples from outside clinic",
            criterion="no_prior_biologic",
            span_type="biologic_ever_use",
            assertion="historical",
        )
    )
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c4 = _crit_map(criteria)["no_prior_biologic"]
    assert c4.raw_status == "Failed"
    assert active_dec == "Exclude"


def test_rule_completed_biologic_plus_negated_current_use_fails_without_conflict() -> None:
    rec = _make_record(
        dispenses=[
            ParsedDispense(
                id="DISP-TOP-1",
                medication_name="Clobetasol 0.05%",
                medication_class="topical_psoriasis",
                status="completed",
                when_handed_over="2026-06-01",
            ),
            ParsedDispense(
                id="DISP-BIO-1",
                medication_name="Adalimumab 40mg",
                medication_class="biologic",
                status="completed",
                when_handed_over="2026-02-15",
            ),
        ]
    )
    findings = [f for f in _baseline_passing_findings(rec) if f.criterion != "no_prior_biologic"]
    findings.append(
        _finding(
            rec,
            finding_id="F-C4-CUR",
            quote="Not currently on biologics",
            criterion="no_prior_biologic",
            span_type="biologic_current_use",
            assertion="negated",
        )
    )
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c4 = _crit_map(criteria)["no_prior_biologic"]
    assert c4.raw_status == "Failed"
    assert c4.resolution_state != "conflicting_sources"
    assert active_dec == "Exclude"


def test_rule_cancelled_and_entered_in_error_biologic_dispenses_ignored() -> None:
    rec = _make_record(
        dispenses=[
            ParsedDispense(
                id="DISP-TOP-1",
                medication_name="Clobetasol 0.05%",
                medication_class="topical_psoriasis",
                status="completed",
                when_handed_over="2026-06-01",
            ),
            ParsedDispense(
                id="DISP-BIO-CAN",
                medication_name="Adalimumab 40mg",
                medication_class="biologic",
                status="cancelled",
                when_handed_over="2026-03-01",
            ),
            ParsedDispense(
                id="DISP-BIO-ERR",
                medication_name="Secukinumab 150mg",
                medication_class="biologic",
                status="entered-in-error",
                when_handed_over="2026-04-01",
            ),
        ]
    )
    base = run_baseline(rec)
    assert base.completed_biologic_count == 0
    assert base.decision == "Match"

    findings = _baseline_passing_findings(rec)
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    assert _crit_map(criteria)["no_prior_biologic"].raw_status == "Passed"
    assert active_dec == "Match"


def test_rule_topical_failure_plus_naive_is_conflict() -> None:
    rec = _make_record()
    findings = _baseline_passing_findings(rec)
    findings.append(
        _finding(
            rec,
            finding_id="F-C3-NAIVE",
            quote="Never tried topicals",
            criterion="prior_topical_failure",
            span_type="topical_naive",
            assertion="affirmed",
        )
    )
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c3 = _crit_map(criteria)["prior_topical_failure"]
    assert c3.raw_status == "Unresolved"
    assert c3.resolution_state == "conflicting_sources"
    assert active_dec == "Review"


def test_rule_topical_failure_plus_controlled_failure_wins() -> None:
    rec = _make_record()
    findings = _baseline_passing_findings(rec)
    findings.append(
        _finding(
            rec,
            finding_id="F-C3-CTRL",
            quote="Well-controlled on triamcinolone",
            criterion="prior_topical_failure",
            span_type="topical_controlled",
            assertion="affirmed",
        )
    )
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c3 = _crit_map(criteria)["prior_topical_failure"]
    assert c3.raw_status == "Passed"
    assert active_dec == "Match"


@pytest.mark.parametrize("subject", ["family", "other"])
def test_rule_subject_other_matches_family_for_c1(subject: str) -> None:
    rec = _make_record()
    findings = [f for f in _baseline_passing_findings(rec) if f.criterion != "active_plaque_psoriasis"]
    findings.append(
        _finding(
            rec,
            finding_id="F-C1-NONPAT",
            quote="Spouse has plaque psoriasis",
            criterion="active_plaque_psoriasis",
            span_type="plaque_psoriasis",
            subject=subject,
            assertion="affirmed",
        )
    )
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c1 = _crit_map(criteria)["active_plaque_psoriasis"]
    assert c1.raw_status == "Unresolved"
    assert active_dec == "Review"


def test_rule_same_date_contradictory_plaque_psoriasis_is_conflict() -> None:
    rec = _make_record()
    findings = _baseline_passing_findings(rec)
    findings.append(
        _finding(
            rec,
            finding_id="F-C1-NEG",
            quote="Plaque psoriasis ruled out today",
            criterion="active_plaque_psoriasis",
            span_type="plaque_psoriasis",
            subject="patient",
            assertion="negated",
        )
    )
    criteria, _, errors, active_dec, *_ = evaluate_criteria(rec, findings, bsa_cutoff=10, review_enabled=True)
    assert errors == []
    c1 = _crit_map(criteria)["active_plaque_psoriasis"]
    assert c1.raw_status == "Unresolved"
    assert c1.resolution_state == "conflicting_sources"
    assert active_dec == "Review"


def test_rule_corrupt_offset_discarded_and_forces_contract_error() -> None:
    rec = _make_record()
    findings = _baseline_passing_findings(rec)
    bad = findings[0].model_copy(update={"char_start": findings[0].char_start + 3})
    findings[0] = bad

    criteria, verified_findings, contract_errors, active_dec, *_ = evaluate_criteria(
        rec, findings, bsa_cutoff=10, review_enabled=True
    )
    assert bad.finding_id not in {f.finding_id for f in verified_findings}
    assert len(contract_errors) == 1
    assert contract_errors[0].criterion == "active_plaque_psoriasis"

    c1 = _crit_map(criteria)["active_plaque_psoriasis"]
    assert c1.raw_status == "Unresolved"
    assert c1.resolution_state == "contract_error"
    assert active_dec == "Review"


def test_zero_denominator_precision_and_recall_are_none() -> None:
    both_zero = compute_mode_metrics(
        mode="chart_with_review",
        label="Chart",
        structured_decisions=["Exclude", "Exclude"],
        predicted_decisions=["Exclude", "Review"],
        gold_decisions=["Exclude", "Review"],
        bsa_cutoff=10,
    )
    assert both_zero.tp == 0 and both_zero.fp == 0 and both_zero.fn == 0
    assert both_zero.match_precision is None
    assert both_zero.match_recall is None

    prec_zero = compute_mode_metrics(
        mode="chart_with_review",
        label="Chart",
        structured_decisions=["Match"],
        predicted_decisions=["Exclude"],
        gold_decisions=["Match"],
        bsa_cutoff=10,
    )
    assert prec_zero.match_precision is None
    assert prec_zero.match_recall == 0.0

    rec_zero = compute_mode_metrics(
        mode="chart_with_review",
        label="Chart",
        structured_decisions=["Match"],
        predicted_decisions=["Match"],
        gold_decisions=["Exclude"],
        bsa_cutoff=10,
    )
    assert rec_zero.match_precision == 0.0
    assert rec_zero.match_recall is None
