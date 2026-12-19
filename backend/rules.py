"""Stage 3: Offset contract verification, deterministic Draft 0.5 rules, and gold evaluation."""

from __future__ import annotations

import logging

from backend.schemas import (
    CRITERION_META,
    ContractError,
    CriterionKey,
    CriterionResult,
    CriterionStatus,
    Decision,
    EvidenceFinding,
    GoldRecordLabel,
    MissingEvidence,
    ParsedPatientRecord,
    ResolutionState,
)

logger = logging.getLogger(__name__)


def format_bsa_value(val: float) -> str:
    """Format a BSA percentage cleanly (10.0 -> '10', 10.5 -> '10.5')."""
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.1f}".rstrip("0").rstrip(".")


def format_bsa_finding(finding: EvidenceFinding) -> str:
    """Format a finding's BSA scalar or range as a concise string (e.g. '10%' or '8–12%')."""
    if finding.value_min is None or finding.value_max is None:
        return finding.exact_quote
    if finding.value_min == finding.value_max:
        return f"{format_bsa_value(finding.value_min)}%"
    return f"{format_bsa_value(finding.value_min)}–{format_bsa_value(finding.value_max)}%"


def verify_findings(
    record: ParsedPatientRecord, findings: list[EvidenceFinding]
) -> tuple[list[EvidenceFinding], list[ContractError]]:
    """Verify exact Python str slice offsets for every finding against note text.

    Any finding whose source note is missing, whose offsets are out of bounds,
    or whose exact_quote does not match note.text[char_start:char_end] is
    discarded and recorded as a ContractError.
    """
    notes_by_id = {note.id: note for note in record.notes}
    verified: list[EvidenceFinding] = []
    errors: list[ContractError] = []

    for finding in findings:
        note = notes_by_id.get(finding.source_id)
        if note is None:
            err = ContractError(
                patient_id=finding.patient_id,
                source_id=finding.source_id,
                criterion=finding.criterion,
                span_type=finding.span_type,
                char_start=finding.char_start,
                char_end=finding.char_end,
                expected_quote=finding.exact_quote,
                actual_slice="",
                message=f"Source note '{finding.source_id}' not found on record '{record.patient_id}'.",
            )
            logger.warning("Offset contract error: %s", err.message)
            errors.append(err)
            continue

        text_len = len(note.text)
        if (
            finding.char_start < 0
            or finding.char_end < finding.char_start
            or finding.char_end > text_len
        ):
            safe_s = max(0, min(finding.char_start, text_len))
            safe_e = max(safe_s, min(finding.char_end, text_len))
            actual = note.text[safe_s:safe_e]
            err = ContractError(
                patient_id=finding.patient_id,
                source_id=finding.source_id,
                criterion=finding.criterion,
                span_type=finding.span_type,
                char_start=finding.char_start,
                char_end=finding.char_end,
                expected_quote=finding.exact_quote,
                actual_slice=actual,
                message=(
                    f"Offsets [{finding.char_start}:{finding.char_end}] out of bounds "
                    f"for note '{finding.source_id}' (length {text_len})."
                ),
            )
            logger.warning("Offset contract error: %s", err.message)
            errors.append(err)
            continue

        actual = note.text[finding.char_start : finding.char_end]
        if actual != finding.exact_quote:
            err = ContractError(
                patient_id=finding.patient_id,
                source_id=finding.source_id,
                criterion=finding.criterion,
                span_type=finding.span_type,
                char_start=finding.char_start,
                char_end=finding.char_end,
                expected_quote=finding.exact_quote,
                actual_slice=actual,
                message=(
                    f"Offset slice mismatch on note '{finding.source_id}' "
                    f"[{finding.char_start}:{finding.char_end}]: "
                    f"expected {finding.exact_quote!r}, got {actual!r}."
                ),
            )
            logger.warning("Offset contract error: %s", err.message)
            errors.append(err)
            continue

        verified.append(finding if finding.verified else finding.model_copy(update={"verified": True}))

    return verified, errors


def _latest_note_ids(record: ParsedPatientRecord) -> set[str]:
    ids = {n.id for n in record.notes if n.is_latest}
    if not ids and record.notes:
        max_date = max(n.date for n in record.notes)
        ids = {n.id for n in record.notes if n.date == max_date}
    return ids


def _dedup_ids(findings: list[EvidenceFinding]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for f in findings:
        if f.finding_id not in seen:
            seen.add(f.finding_id)
            out.append(f.finding_id)
    return out


def _contract_error_result(
    key: CriterionKey,
    label: str,
    errs: list[ContractError],
    related_dispense_ids: list[str],
    review_enabled: bool,
) -> CriterionResult:
    index = CRITERION_META[key][0]
    mapped = not review_enabled
    return CriterionResult(
        key=key,
        index=index,
        label=label,
        raw_status="Unresolved",
        effective_status="Failed" if mapped else "Unresolved",
        mapped_by_review_off=mapped,
        resolution_state="contract_error",
        rationale=(
            f"Offset verification failed for {len(errs)} extracted span(s); "
            f"criterion forced to Unresolved. ({errs[0].message})"
        ),
        cited_finding_ids=[],
        missing_evidence=[],
        conflict_summary=None,
        related_dispense_ids=related_dispense_ids,
    )


def _eval_c1(
    verified: list[EvidenceFinding],
    latest_ids: set[str],
    errors: list[ContractError],
    review_enabled: bool,
) -> CriterionResult:
    key: CriterionKey = "active_plaque_psoriasis"
    index, label = CRITERION_META[key]
    if errors:
        return _contract_error_result(key, label, errors, [], review_enabled)

    latest_pp = [
        f for f in verified if f.source_id in latest_ids and f.span_type == "plaque_psoriasis"
    ]
    pt_pp = [f for f in latest_pp if f.subject == "patient"]
    affirmed = [f for f in pt_pp if f.assertion == "affirmed"]
    negated = [f for f in pt_pp if f.assertion == "negated"]
    uncertain = [f for f in pt_pp if f.assertion == "uncertain"]
    historical = [f for f in pt_pp if f.assertion == "historical"]
    non_patient = [f for f in latest_pp if f.subject in ("family", "other")]
    zero_bsa = [
        f
        for f in verified
        if f.source_id in latest_ids
        and f.span_type == "bsa_measurement"
        and f.subject == "patient"
        and f.assertion == "affirmed"
        and f.value_max is not None
        and f.value_max == 0.0
    ]

    raw_status: CriterionStatus
    res_state: ResolutionState
    rationale: str
    cited: list[EvidenceFinding] = []
    missing: list[MissingEvidence] = []
    conflict_summary: str | None = None

    if affirmed and negated:
        raw_status = "Unresolved"
        res_state = "conflicting_sources"
        conflict_summary = (
            "Latest-date note(s) contain both affirmed and negated patient plaque psoriasis statements."
        )
        rationale = conflict_summary
        cited = affirmed + negated
    elif affirmed:
        raw_status = "Passed"
        res_state = "cited_span"
        rationale = "Latest-date note documents active plaque psoriasis for the patient."
        cited = affirmed
    elif negated:
        raw_status = "Failed"
        res_state = "cited_span"
        rationale = "Latest-date note rules out, negates, or marks plaque psoriasis as resolved."
        cited = negated
    elif zero_bsa:
        raw_status = "Failed"
        res_state = "cited_span"
        rationale = (
            "Latest-date note documents BSA 0% with no affirmed active plaque psoriasis, "
            "indicating cleared or resolved disease."
        )
        cited = zero_bsa
    elif uncertain:
        raw_status = "Unresolved"
        res_state = "uncertain_or_ambiguous"
        rationale = "Latest-date note lists plaque psoriasis as uncertain or differential only."
        cited = uncertain
    elif historical:
        raw_status = "Unresolved"
        res_state = "uncertain_or_ambiguous"
        rationale = (
            "Latest-date note references only historical plaque psoriasis without confirming "
            "current active disease."
        )
        cited = historical
    elif non_patient:
        raw_status = "Unresolved"
        res_state = "uncertain_or_ambiguous"
        subjects = sorted({f.subject for f in non_patient})
        rationale = (
            f"Latest-date note mentions plaque psoriasis only for {'/'.join(subjects)} subject(s), "
            "not for the patient."
        )
        cited = non_patient
    else:
        raw_status = "Unresolved"
        res_state = "missing_in_chart"
        older_pp = any(
            f.source_id not in latest_ids and f.span_type == "plaque_psoriasis"
            for f in verified
        )
        reason = "No plaque psoriasis assessment found on the latest-date note."
        if older_pp:
            reason += " Earlier-note mentions are not carried forward as current active disease."
        rationale = reason
        missing.append(
            MissingEvidence(
                criterion=key,
                reason=reason,
                source_scope="latest_note",
            )
        )

    mapped = not review_enabled and raw_status == "Unresolved"
    return CriterionResult(
        key=key,
        index=index,
        label=label,
        raw_status=raw_status,
        effective_status="Failed" if mapped else raw_status,
        mapped_by_review_off=mapped,
        resolution_state=res_state,
        rationale=rationale,
        cited_finding_ids=_dedup_ids(cited),
        missing_evidence=missing,
        conflict_summary=conflict_summary,
        related_dispense_ids=[],
    )


def _eval_c2(
    verified: list[EvidenceFinding],
    latest_ids: set[str],
    bsa_cutoff: int,
    errors: list[ContractError],
    review_enabled: bool,
) -> CriterionResult:
    key: CriterionKey = "current_bsa"
    index = CRITERION_META[key][0]
    label = f"Current BSA ≥ {bsa_cutoff}%"
    if errors:
        return _contract_error_result(key, label, errors, [], review_enabled)

    bsa_latest = [
        f for f in verified if f.source_id in latest_ids and f.span_type == "bsa_measurement"
    ]
    bsa_valid = [
        f
        for f in bsa_latest
        if f.subject == "patient"
        and f.assertion == "affirmed"
        and f.value_min is not None
        and f.value_max is not None
    ]

    raw_status: CriterionStatus
    res_state: ResolutionState
    rationale: str
    cited: list[EvidenceFinding] = []
    missing: list[MissingEvidence] = []
    conflict_summary: str | None = None

    if bsa_valid:
        max_min = max(float(f.value_min) for f in bsa_valid if f.value_min is not None)
        min_max = min(float(f.value_max) for f in bsa_valid if f.value_max is not None)
        any_pass = any(
            f.value_min is not None and f.value_min >= bsa_cutoff for f in bsa_valid
        )
        any_fail = any(
            f.value_max is not None and f.value_max < bsa_cutoff for f in bsa_valid
        )
        any_span = any(
            f.value_min is not None
            and f.value_max is not None
            and f.value_min < bsa_cutoff <= f.value_max
            for f in bsa_valid
        )
        vals_str = ", ".join(format_bsa_finding(f) for f in bsa_valid)

        if max_min > min_max or (any_pass and any_fail):
            raw_status = "Unresolved"
            res_state = "conflicting_sources"
            conflict_summary = (
                f"Contradictory current BSA measurements on latest-date note(s): {vals_str}."
            )
            rationale = conflict_summary
            cited = bsa_valid
        elif any_span:
            raw_status = "Unresolved"
            res_state = "uncertain_or_ambiguous"
            rationale = (
                f"Current BSA range ({vals_str}) spans the {bsa_cutoff}% cutoff and cannot be "
                "resolved without clarification."
            )
            cited = bsa_valid
        elif all(f.value_min is not None and f.value_min >= bsa_cutoff for f in bsa_valid):
            raw_status = "Passed"
            res_state = "cited_span"
            rationale = f"Current BSA ({vals_str}) meets the ≥ {bsa_cutoff}% cutoff."
            cited = bsa_valid
        else:
            raw_status = "Failed"
            res_state = "cited_span"
            rationale = f"Current BSA ({vals_str}) is below the ≥ {bsa_cutoff}% cutoff."
            cited = bsa_valid
    elif bsa_latest:
        raw_status = "Unresolved"
        res_state = "uncertain_or_ambiguous"
        rationale = (
            "Latest-date note includes only non-current, uncertain, negated, or non-patient "
            "BSA measurement(s)."
        )
        cited = bsa_latest
    else:
        raw_status = "Unresolved"
        res_state = "missing_in_chart"
        older_bsa = any(
            f.source_id not in latest_ids and f.span_type == "bsa_measurement"
            for f in verified
        )
        reason = "No current BSA measurement documented on the latest-date note."
        if older_bsa:
            reason += " Older-note BSA measurements are not carried forward."
        rationale = reason
        missing.append(
            MissingEvidence(
                criterion=key,
                reason=reason,
                source_scope="latest_note",
            )
        )

    mapped = not review_enabled and raw_status == "Unresolved"
    return CriterionResult(
        key=key,
        index=index,
        label=label,
        raw_status=raw_status,
        effective_status="Failed" if mapped else raw_status,
        mapped_by_review_off=mapped,
        resolution_state=res_state,
        rationale=rationale,
        cited_finding_ids=_dedup_ids(cited),
        missing_evidence=missing,
        conflict_summary=conflict_summary,
        related_dispense_ids=[],
    )


def _eval_c3(
    record: ParsedPatientRecord,
    verified: list[EvidenceFinding],
    errors: list[ContractError],
    review_enabled: bool,
) -> CriterionResult:
    key: CriterionKey = "prior_topical_failure"
    index, label = CRITERION_META[key]
    related_dispense_ids = [
        d.id for d in record.dispenses if d.medication_class == "topical_psoriasis"
    ]
    if errors:
        return _contract_error_result(key, label, errors, related_dispense_ids, review_enabled)

    topical_all = [
        f
        for f in verified
        if f.span_type
        in ("topical_failure", "topical_naive", "topical_controlled", "topical_mention")
    ]
    topical_pt = [f for f in topical_all if f.subject == "patient"]
    failures = [
        f
        for f in topical_pt
        if f.span_type == "topical_failure" and f.assertion in ("affirmed", "historical")
    ]
    naives = [
        f
        for f in topical_pt
        if f.span_type == "topical_naive" and f.assertion in ("affirmed", "historical")
    ]
    controlled = [
        f
        for f in topical_pt
        if f.span_type == "topical_controlled" and f.assertion in ("affirmed", "historical")
    ]

    raw_status: CriterionStatus
    res_state: ResolutionState
    rationale: str
    cited: list[EvidenceFinding] = []
    missing: list[MissingEvidence] = []
    conflict_summary: str | None = None

    if failures and naives:
        raw_status = "Unresolved"
        res_state = "conflicting_sources"
        conflict_summary = (
            "Chart notes document both prior topical therapy failure and topical-naive status."
        )
        rationale = conflict_summary
        cited = failures + naives
    elif failures:
        raw_status = "Passed"
        res_state = "cited_span"
        if controlled:
            rationale = (
                "Notes document prior topical therapy failure/inadequate response "
                "(takes precedence over separate topical-controlled note)."
            )
        else:
            rationale = "Notes document prior topical therapy failure, inadequate response, or intolerance."
        cited = failures
    elif naives or controlled:
        raw_status = "Failed"
        res_state = "cited_span"
        if naives and controlled:
            rationale = "Notes document topical-naive and/or topical-controlled status without failure."
        elif naives:
            rationale = "Notes document that the patient is topical-naive (no prior topical therapy)."
        else:
            rationale = "Notes document disease controlled or responding well on topical therapy."
        cited = naives + controlled
    elif topical_all:
        raw_status = "Unresolved"
        res_state = "uncertain_or_ambiguous"
        rationale = (
            "Topical therapy is mentioned without documented treatment failure, response, "
            "or clear patient-level assertion."
        )
        cited = topical_all
    else:
        raw_status = "Unresolved"
        res_state = "missing_in_chart"
        completed_top = sum(
            1
            for d in record.dispenses
            if d.medication_class == "topical_psoriasis" and d.status == "completed"
        )
        reason = "No documentation of prior topical therapy response found across chart notes."
        if completed_top > 0:
            reason += (
                f" Structured pharmacy records show {completed_top} completed topical fill(s), "
                "but a fill alone does not document failure or inadequate response."
            )
        rationale = reason
        missing.append(
            MissingEvidence(
                criterion=key,
                reason=reason,
                source_scope="all_notes",
            )
        )

    mapped = not review_enabled and raw_status == "Unresolved"
    return CriterionResult(
        key=key,
        index=index,
        label=label,
        raw_status=raw_status,
        effective_status="Failed" if mapped else raw_status,
        mapped_by_review_off=mapped,
        resolution_state=res_state,
        rationale=rationale,
        cited_finding_ids=_dedup_ids(cited),
        missing_evidence=missing,
        conflict_summary=conflict_summary,
        related_dispense_ids=related_dispense_ids,
    )


def _eval_c4(
    record: ParsedPatientRecord,
    verified: list[EvidenceFinding],
    errors: list[ContractError],
    review_enabled: bool,
) -> CriterionResult:
    key: CriterionKey = "no_prior_biologic"
    index, label = CRITERION_META[key]
    bio_dispenses = [d for d in record.dispenses if d.medication_class == "biologic"]
    related_dispense_ids = [d.id for d in bio_dispenses]
    if errors:
        return _contract_error_result(key, label, errors, related_dispense_ids, review_enabled)

    completed_bio = [d for d in bio_dispenses if d.status == "completed"]
    ignored_bio = [d for d in bio_dispenses if d.status != "completed"]

    bio_pt = [
        f
        for f in verified
        if f.subject == "patient"
        and f.span_type in ("biologic_ever_use", "biologic_current_use")
    ]
    neg_ever = [
        f for f in bio_pt if f.span_type == "biologic_ever_use" and f.assertion == "negated"
    ]
    neg_curr = [
        f for f in bio_pt if f.span_type == "biologic_current_use" and f.assertion == "negated"
    ]
    pos_bio = [f for f in bio_pt if f.assertion in ("affirmed", "historical")]
    unc_bio = [f for f in bio_pt if f.assertion == "uncertain"]

    raw_status: CriterionStatus
    res_state: ResolutionState
    rationale: str
    cited: list[EvidenceFinding] = []
    missing: list[MissingEvidence] = []
    conflict_summary: str | None = None

    # Strict Draft 0.5 order: (a) -> (b) -> (c) -> (d).
    if completed_bio and neg_ever:
        raw_status = "Unresolved"
        res_state = "conflicting_sources"
        meds = ", ".join(sorted({d.medication_name for d in completed_bio}))
        conflict_summary = (
            f"Completed biologic dispense(s) ({meds}) contradict note text denying "
            "prior/ever biologic exposure."
        )
        rationale = conflict_summary
        cited = neg_ever
    elif completed_bio or pos_bio:
        raw_status = "Failed"
        if completed_bio and pos_bio:
            res_state = "structured_and_span"
            rationale = "Prior/current biologic exposure documented in both completed dispense(s) and chart notes."
        elif completed_bio:
            res_state = "structured_only"
            meds = ", ".join(sorted({d.medication_name for d in completed_bio}))
            rationale = f"Completed biologic dispense(s) found ({meds})."
            if neg_curr:
                rationale += " Note stating no current biologic use does not contest prior exposure."
        else:
            res_state = "cited_span"
            rationale = (
                "Prior/current biologic exposure documented in chart note(s) "
                "(e.g., outside clinic or unbilled starter samples)."
            )
        if not record.dispense_history_complete:
            rationale += " Documented exposure overrides incomplete dispense history."
        cited = pos_bio
    elif (not record.dispense_history_complete) or unc_bio:
        raw_status = "Unresolved"
        reasons: list[str] = []
        if not record.dispense_history_complete:
            inc_reason = (
                "12-month MedicationDispense history is marked incomplete; absence of prior "
                "biologic exposure cannot be confirmed."
            )
            reasons.append(inc_reason)
            missing.append(
                MissingEvidence(
                    criterion=key,
                    reason=inc_reason,
                    source_scope="dispense_history",
                )
            )
        if unc_bio:
            reasons.append("Chart note expresses uncertainty regarding prior biologic exposure.")
        res_state = (
            "missing_in_chart"
            if (not record.dispense_history_complete and not unc_bio)
            else "uncertain_or_ambiguous"
        )
        if neg_ever:
            reasons.append("Note states biologic-naive, but review is still required.")
        rationale = " ".join(reasons)
        cited = unc_bio + neg_ever
    else:
        raw_status = "Passed"
        cited = neg_ever + neg_curr
        if cited:
            res_state = "structured_and_span"
            rationale = (
                "Complete 12-month dispense history shows no completed biologic fills, "
                "consistent with chart note(s)."
            )
        else:
            res_state = "structured_only"
            rationale = (
                "Complete 12-month dispense history shows no completed biologic fills "
                "and no biologic exposure is documented in notes."
            )
        if ignored_bio:
            statuses = ", ".join(sorted({d.status for d in ignored_bio}))
            rationale += f" Non-completed biologic dispense(s) ({statuses}) were ignored."

    mapped = not review_enabled and raw_status == "Unresolved"
    return CriterionResult(
        key=key,
        index=index,
        label=label,
        raw_status=raw_status,
        effective_status="Failed" if mapped else raw_status,
        mapped_by_review_off=mapped,
        resolution_state=res_state,
        rationale=rationale,
        cited_finding_ids=_dedup_ids(cited),
        missing_evidence=missing,
        conflict_summary=conflict_summary,
        related_dispense_ids=related_dispense_ids,
    )


def evaluate_criteria(
    record: ParsedPatientRecord,
    findings: list[EvidenceFinding],
    bsa_cutoff: int,
    review_enabled: bool,
) -> tuple[
    list[CriterionResult],
    list[EvidenceFinding],
    list[ContractError],
    Decision,
    Decision,
    Decision,
    bool,
    list[CriterionKey],
]:
    """Verify finding offsets, evaluate all 4 criteria, and compute patient-level decisions."""
    verified, contract_errors = verify_findings(record, findings)

    errors_by_crit: dict[CriterionKey, list[ContractError]] = {}
    for err in contract_errors:
        errors_by_crit.setdefault(err.criterion, []).append(err)

    latest_ids = _latest_note_ids(record)

    c1 = _eval_c1(verified, latest_ids, errors_by_crit.get("active_plaque_psoriasis", []), review_enabled)
    c2 = _eval_c2(verified, latest_ids, bsa_cutoff, errors_by_crit.get("current_bsa", []), review_enabled)
    c3 = _eval_c3(record, verified, errors_by_crit.get("prior_topical_failure", []), review_enabled)
    c4 = _eval_c4(record, verified, errors_by_crit.get("no_prior_biologic", []), review_enabled)
    criteria = [c1, c2, c3, c4]

    raw_statuses = [c.raw_status for c in criteria]
    if "Failed" in raw_statuses:
        decision_with_review: Decision = "Exclude"
    elif "Unresolved" in raw_statuses:
        decision_with_review = "Review"
    else:
        decision_with_review = "Match"

    decision_strict_binary: Decision = (
        "Match" if all(s == "Passed" for s in raw_statuses) else "Exclude"
    )
    active_decision: Decision = (
        decision_with_review if review_enabled else decision_strict_binary
    )
    changed_by_review_toggle = decision_with_review != decision_strict_binary
    toggle_trigger_criteria: list[CriterionKey] = (
        [c.key for c in criteria if c.raw_status == "Unresolved"]
        if changed_by_review_toggle
        else []
    )

    return (
        criteria,
        verified,
        contract_errors,
        active_decision,
        decision_with_review,
        decision_strict_binary,
        changed_by_review_toggle,
        toggle_trigger_criteria,
    )


def evaluate_gold_label(
    label: GoldRecordLabel, bsa_cutoff: int
) -> tuple[Decision, dict[CriterionKey, CriterionStatus]]:
    """Compute exact reference Decision and per-criterion statuses at a given BSA cutoff."""
    c2 = label.c2_latest_bsa
    if c2.status_override is not None:
        c2_status: CriterionStatus = c2.status_override
    elif c2.value_min is not None and c2.value_max is not None:
        if c2.value_min >= bsa_cutoff:
            c2_status = "Passed"
        elif c2.value_max < bsa_cutoff:
            c2_status = "Failed"
        else:
            c2_status = "Unresolved"
    else:
        c2_status = "Unresolved"

    statuses: dict[CriterionKey, CriterionStatus] = {
        "active_plaque_psoriasis": label.c1_active_plaque_psoriasis,
        "current_bsa": c2_status,
        "prior_topical_failure": label.c3_prior_topical_failure,
        "no_prior_biologic": label.c4_no_prior_biologic,
    }
    vals = statuses.values()
    if "Failed" in vals:
        decision: Decision = "Exclude"
    elif "Unresolved" in vals:
        decision = "Review"
    else:
        decision = "Match"
    return decision, statuses
