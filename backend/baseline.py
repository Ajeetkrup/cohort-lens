"""Structured-only cohort screening baseline for Cohort Lens (Draft 0.5)."""

from backend.schemas import (
    ICD10CM_SYSTEM,
    BaselineResult,
    ParsedPatientRecord,
    StructuredDecision,
)

_EXCLUDED_VERIFICATION_STATUSES = frozenset({"refuted", "entered-in-error"})


def run_baseline(record: ParsedPatientRecord) -> BaselineResult:
    """Evaluate structured FHIR fields (Condition + MedicationDispense) only.

    A record matches the structured baseline iff all three conditions hold:
    1. Active ICD-10-CM ``L40.0`` condition (not refuted or entered-in-error).
    2. At least one ``completed`` ``topical_psoriasis`` dispense.
    3. Zero ``completed`` ``biologic`` dispenses (``cancelled`` and
       ``entered-in-error`` dispenses are ignored).
    """
    has_active_l40_0 = any(
        cond.system == ICD10CM_SYSTEM
        and cond.code == "L40.0"
        and cond.clinical_status == "active"
        and cond.verification_status not in _EXCLUDED_VERIFICATION_STATUSES
        for cond in record.conditions
    )

    completed_topical_count = sum(
        1
        for disp in record.dispenses
        if disp.status == "completed" and disp.medication_class == "topical_psoriasis"
    )
    completed_biologic_count = sum(
        1
        for disp in record.dispenses
        if disp.status == "completed" and disp.medication_class == "biologic"
    )
    ignored_biologic_count = sum(
        1
        for disp in record.dispenses
        if disp.status != "completed" and disp.medication_class == "biologic"
    )

    reasons: list[str] = []
    if has_active_l40_0:
        reasons.append("Active ICD-10-CM L40.0 (psoriasis vulgaris) condition present.")
    else:
        reasons.append(
            "Missing active ICD-10-CM L40.0 condition "
            "(absent, inactive/resolved, or refuted/entered-in-error)."
        )

    if completed_topical_count >= 1:
        reasons.append(
            f"{completed_topical_count} completed topical psoriasis dispense(s) found."
        )
    else:
        reasons.append("No completed topical psoriasis dispenses found.")

    if completed_biologic_count == 0:
        if ignored_biologic_count > 0:
            reasons.append(
                "No completed biologic dispenses found "
                f"({ignored_biologic_count} cancelled/entered-in-error ignored)."
            )
        else:
            reasons.append("No completed biologic dispenses found.")
    else:
        reasons.append(
            f"{completed_biologic_count} completed biologic dispense(s) found."
        )

    decision: StructuredDecision = (
        "Match"
        if (
            has_active_l40_0
            and completed_topical_count >= 1
            and completed_biologic_count == 0
        )
        else "Exclude"
    )

    return BaselineResult(
        decision=decision,
        has_active_l40_0=has_active_l40_0,
        completed_topical_count=completed_topical_count,
        completed_biologic_count=completed_biologic_count,
        reasons=reasons,
    )
