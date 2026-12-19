"""Stage 4: End-to-end orchestration combining extraction, context classification, baseline, and rules."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from backend.baseline import run_baseline
from backend.classifier import ContextClassifier, SklearnContextClassifier
from backend.extractor import extract_candidates
from backend.rules import evaluate_criteria, format_bsa_finding
from backend.schemas import (
    BaselineResult,
    CompareCellKey,
    ContractError,
    CriterionKey,
    CriterionResult,
    Decision,
    EvidenceFinding,
    ParsedPatientRecord,
    get_compare_cell,
)

_FINDINGS_CACHE: dict[
    tuple[str, tuple[tuple[str, str, str], ...], int, str], list[EvidenceFinding]
] = {}


@dataclass
class PipelineOutput:
    """Complete evaluated output for a single ParsedPatientRecord."""

    record: ParsedPatientRecord
    baseline: BaselineResult
    criteria: list[CriterionResult]
    findings: list[EvidenceFinding]
    contract_errors: list[ContractError]
    decision: Decision
    decision_with_review: Decision
    decision_strict_binary: Decision
    changed_by_review_toggle: bool
    toggle_trigger_criteria: list[CriterionKey]
    compare_cell: CompareCellKey
    compare_cell_label: str
    latest_bsa_display: str | None


@lru_cache(maxsize=1)
def get_classifier() -> SklearnContextClassifier:
    """Load and cache the default local scikit-learn context classifier artifact."""
    return SklearnContextClassifier()


def clear_pipeline_cache() -> None:
    """Clear cached classifier and any cached findings."""
    get_classifier.cache_clear()
    _FINDINGS_CACHE.clear()


def extract_and_classify(
    record: ParsedPatientRecord,
    classifier: ContextClassifier | None = None,
    use_cache: bool = False,
) -> list[EvidenceFinding]:
    """Run Stage 1 candidate extraction and Stage 2 context classification."""
    clf: ContextClassifier = classifier if classifier is not None else get_classifier()
    cache_key: tuple[str, tuple[tuple[str, str, str], ...], int, str] | None = None
    if use_cache:
        notes_sig = tuple((n.id, n.date, n.text) for n in record.notes)
        cache_key = (record.patient_id, notes_sig, id(clf), clf.model_version)
        cached = _FINDINGS_CACHE.get(cache_key)
        if cached is not None:
            return list(cached)

    candidates = extract_candidates(record)
    if not candidates:
        findings: list[EvidenceFinding] = []
    else:
        preds = clf.predict(candidates)
        findings = [
            EvidenceFinding(
                finding_id=cand.span_id,
                patient_id=cand.patient_id,
                source_id=cand.source_id,
                source_date=cand.source_date,
                char_start=cand.char_start,
                char_end=cand.char_end,
                exact_quote=cand.exact_quote,
                criterion=cand.criterion,
                span_type=cand.span_type,
                subject=subject,
                assertion=assertion,
                confidence=confidence,
                value_min=cand.value_min,
                value_max=cand.value_max,
                unit=cand.unit,
                verified=True,
            )
            for cand, (subject, assertion, confidence) in zip(candidates, preds)
        ]

    if cache_key is not None:
        _FINDINGS_CACHE[cache_key] = list(findings)
    return findings


def _compute_latest_bsa_display(
    record: ParsedPatientRecord, verified_findings: list[EvidenceFinding]
) -> str | None:
    latest_ids = {n.id for n in record.notes if n.is_latest}
    if not latest_ids and record.notes:
        max_date = max(n.date for n in record.notes)
        latest_ids = {n.id for n in record.notes if n.date == max_date}

    bsa_valid = [
        f
        for f in verified_findings
        if f.source_id in latest_ids
        and f.span_type == "bsa_measurement"
        and f.subject == "patient"
        and f.assertion == "affirmed"
        and f.value_min is not None
        and f.value_max is not None
    ]
    if not bsa_valid:
        return None
    formatted: list[str] = []
    for f in bsa_valid:
        label = format_bsa_finding(f)
        if label not in formatted:
            formatted.append(label)
    return " / ".join(formatted)


def evaluate_record(
    record: ParsedPatientRecord,
    bsa_cutoff: int = 10,
    review_enabled: bool = True,
    classifier: ContextClassifier | None = None,
    *,
    findings: list[EvidenceFinding] | None = None,
    use_cache: bool = False,
) -> PipelineOutput:
    """Evaluate a ParsedPatientRecord through baseline and the full 3-stage pipeline."""
    baseline = run_baseline(record)
    raw_findings = (
        findings
        if findings is not None
        else extract_and_classify(record, classifier=classifier, use_cache=use_cache)
    )
    (
        criteria,
        verified_findings,
        contract_errors,
        active_decision,
        decision_with_review,
        decision_strict_binary,
        changed_by_review_toggle,
        toggle_trigger_criteria,
    ) = evaluate_criteria(record, raw_findings, bsa_cutoff=bsa_cutoff, review_enabled=review_enabled)

    compare_cell, compare_cell_label = get_compare_cell(baseline.decision, active_decision)
    latest_bsa_display = _compute_latest_bsa_display(record, verified_findings)

    return PipelineOutput(
        record=record,
        baseline=baseline,
        criteria=criteria,
        findings=verified_findings,
        contract_errors=contract_errors,
        decision=active_decision,
        decision_with_review=decision_with_review,
        decision_strict_binary=decision_strict_binary,
        changed_by_review_toggle=changed_by_review_toggle,
        toggle_trigger_criteria=toggle_trigger_criteria,
        compare_cell=compare_cell,
        compare_cell_label=compare_cell_label,
        latest_bsa_display=latest_bsa_display,
    )
