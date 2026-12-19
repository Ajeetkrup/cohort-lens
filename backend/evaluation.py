"""Shared evaluation and review-toggle delta computation for Cohort Lens (Draft 0.5).

Used directly by both the HTTP API (`POST /eval/run`, `GET /cohort`) and the
CLI wrapper (`python -m backend.eval`) so both paths produce bit-exact results
excluding `run_timestamp` and `duration_ms`.

Holdout isolation invariant: `run_evaluation()` scores `dev_60` and `holdout_20`
separately (never pooled) and returns strictly aggregate `SplitMetrics` with
zero `patient_id`s or clinical note text.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from backend.data_loader import (
    load_dev_labels,
    load_dev_records,
    load_holdout_labels,
    load_holdout_records,
)
from backend.pipeline import PipelineOutput, evaluate_record
from backend.rules import evaluate_gold_label
from backend.schemas import (
    COMPARE_CELL_LABELS,
    COMPARE_CELL_ORDER,
    CRITERION_META,
    DATASET_VERSION,
    MODEL_VERSION,
    RULES_VERSION,
    VALID_BSA_CUTOFFS,
    Decision,
    EvalMode,
    EvalRunResponse,
    GoldLabelFile,
    MatrixCellSummary,
    ModeMetrics,
    ParsedPatientRecord,
    ReviewChangedRecord,
    ReviewToggleDelta,
    SplitMetrics,
    StructuredDecision,
    TraceabilityMetrics,
)

CONFUSION_ORDER: tuple[Decision, Decision, Decision] = ("Match", "Exclude", "Review")
CONFUSION_INDEX: dict[Decision, int] = {
    label: idx for idx, label in enumerate(CONFUSION_ORDER)
}

MODE_LABELS: dict[EvalMode, str] = {
    "structured_screen": "Structured screen",
    "chart_strict_binary": "Chart classifier — Strict Binary (review off)",
    "chart_with_review": "Chart classifier — With Review (review on)",
}


def validate_bsa_cutoff(bsa_cutoff: int) -> None:
    """Validate that `bsa_cutoff` is one of the 4 discrete Draft 0.5 cutoffs."""
    if isinstance(bsa_cutoff, bool) or bsa_cutoff not in VALID_BSA_CUTOFFS:
        raise ValueError(
            f"Invalid BSA cutoff {bsa_cutoff!r}; expected one of {list(VALID_BSA_CUTOFFS)}."
        )


def _count_decisions(decisions: Sequence[Decision]) -> dict[Decision, int]:
    counts: dict[Decision, int] = {"Match": 0, "Exclude": 0, "Review": 0}
    for decision in decisions:
        counts[decision] += 1
    return counts


def compute_mode_metrics(
    mode: EvalMode,
    label: str,
    structured_decisions: Sequence[StructuredDecision],
    predicted_decisions: Sequence[Decision],
    gold_decisions: Sequence[Decision],
    bsa_cutoff: int,
) -> ModeMetrics:
    """Compute exact Draft 0.5 aggregate metrics for a single decision mode.

    No patient identifiers or note text are included in the returned model.
    """
    n = len(gold_decisions)
    if len(structured_decisions) != n or len(predicted_decisions) != n:
        raise ValueError(
            "structured_decisions, predicted_decisions, and gold_decisions must "
            f"have equal length (got {len(structured_decisions)}, "
            f"{len(predicted_decisions)}, {n})."
        )

    tp = 0
    fp = 0
    fn = 0
    false_exclusions = 0
    forced_exclusions_of_gold_review = 0
    deferred_count = 0
    screen_match_to_review = 0
    screen_exclude_to_review = 0
    predicted_counts: dict[Decision, int] = {"Match": 0, "Exclude": 0, "Review": 0}
    confusion_matrix: list[list[int]] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    shift_counts: dict[tuple[StructuredDecision, Decision], int] = {}

    for struct_dec, pred_dec, gold_dec in zip(
        structured_decisions, predicted_decisions, gold_decisions
    ):
        predicted_counts[pred_dec] += 1
        confusion_matrix[CONFUSION_INDEX[gold_dec]][CONFUSION_INDEX[pred_dec]] += 1
        shift_key = (struct_dec, pred_dec)
        shift_counts[shift_key] = shift_counts.get(shift_key, 0) + 1

        if pred_dec == "Match" and gold_dec == "Match":
            tp += 1
        elif pred_dec == "Match" and gold_dec in ("Exclude", "Review"):
            fp += 1
        elif pred_dec in ("Exclude", "Review") and gold_dec == "Match":
            fn += 1

        if pred_dec == "Exclude" and gold_dec == "Match":
            false_exclusions += 1
        elif pred_dec == "Exclude" and gold_dec == "Review":
            forced_exclusions_of_gold_review += 1
        elif pred_dec == "Review":
            deferred_count += 1
            if struct_dec == "Match":
                screen_match_to_review += 1
            else:
                screen_exclude_to_review += 1

    match_precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    match_recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    deferred_share = round(deferred_count / n, 4) if n > 0 else 0.0
    review_cap_checked = bsa_cutoff == 10
    review_cap_exceeded = (deferred_share > 0.50) if review_cap_checked else False

    shift_matrix_2x3: list[MatrixCellSummary] = []
    for cell_key, struct_dec, chart_dec in COMPARE_CELL_ORDER:
        count = shift_counts.get((struct_dec, chart_dec), 0)
        shift_matrix_2x3.append(
            MatrixCellSummary(
                key=cell_key,
                label=COMPARE_CELL_LABELS[cell_key],
                structured=struct_dec,
                chart=chart_dec,
                count=count,
                share=round(count / n, 4) if n > 0 else 0.0,
            )
        )

    return ModeMetrics(
        mode=mode,
        label=label,
        tp=tp,
        fp=fp,
        fn=fn,
        match_precision=match_precision,
        match_recall=match_recall,
        predicted_counts=predicted_counts,
        false_matches=fp,
        false_exclusions=false_exclusions,
        forced_exclusions_of_gold_review=forced_exclusions_of_gold_review,
        deferred_count=deferred_count,
        deferred_share=deferred_share,
        screen_match_to_review=screen_match_to_review,
        screen_exclude_to_review=screen_exclude_to_review,
        review_cap_checked=review_cap_checked,
        review_cap_exceeded=review_cap_exceeded,
        confusion_matrix=confusion_matrix,
        confusion_labels=list(CONFUSION_ORDER),
        shift_matrix_2x3=shift_matrix_2x3,
    )


def compute_review_toggle_delta(
    outputs_with_review: Sequence[PipelineOutput],
    outputs_strict_binary: Sequence[PipelineOutput],
    gold_decisions: Sequence[Decision],
    bsa_cutoff: int,
) -> ReviewToggleDelta:
    """Summarize the impact of turning review deferral off (With Review -> Strict Binary).

    Intended strictly for dev-cohort inspection (`/cohort`); never called on
    holdout records for any HTTP response.
    """
    n = len(outputs_with_review)
    if len(outputs_strict_binary) != n or len(gold_decisions) != n:
        raise ValueError(
            "outputs_with_review, outputs_strict_binary, and gold_decisions must "
            f"have equal length (got {n}, {len(outputs_strict_binary)}, "
            f"{len(gold_decisions)})."
        )

    structured_decisions: list[StructuredDecision] = []
    preds_with_review: list[Decision] = []
    preds_strict_binary: list[Decision] = []
    changed_records: list[ReviewChangedRecord] = []

    for out_rev, out_strict, gold_dec in zip(
        outputs_with_review, outputs_strict_binary, gold_decisions
    ):
        patient_id = out_rev.record.patient_id
        if out_strict.record.patient_id != patient_id:
            raise ValueError(
                f"Mismatched patient order: {patient_id!r} vs "
                f"{out_strict.record.patient_id!r}."
            )

        dec_rev = out_rev.decision
        dec_strict = out_strict.decision
        structured_decisions.append(out_rev.baseline.decision)
        preds_with_review.append(dec_rev)
        preds_strict_binary.append(dec_strict)

        if dec_rev != dec_strict:
            trigger_criteria = list(out_rev.toggle_trigger_criteria)
            if not trigger_criteria:
                trigger_criteria = [
                    c.key for c in out_rev.criteria if c.raw_status == "Unresolved"
                ]
            label_by_key = {c.key: c.label for c in out_rev.criteria}
            trigger_labels = [
                label_by_key.get(
                    key,
                    f"Current BSA ≥ {bsa_cutoff}%"
                    if key == "current_bsa"
                    else CRITERION_META[key][1],
                )
                for key in trigger_criteria
            ]
            changed_records.append(
                ReviewChangedRecord(
                    patient_id=patient_id,
                    from_decision=dec_rev,
                    to_decision=dec_strict,
                    gold_decision=gold_dec,
                    trigger_criteria=trigger_criteria,
                    trigger_labels=trigger_labels,
                )
            )

    changed_records.sort(key=lambda item: item.patient_id)

    metrics_rev = compute_mode_metrics(
        mode="chart_with_review",
        label=MODE_LABELS["chart_with_review"],
        structured_decisions=structured_decisions,
        predicted_decisions=preds_with_review,
        gold_decisions=gold_decisions,
        bsa_cutoff=bsa_cutoff,
    )
    metrics_strict = compute_mode_metrics(
        mode="chart_strict_binary",
        label=MODE_LABELS["chart_strict_binary"],
        structured_decisions=structured_decisions,
        predicted_decisions=preds_strict_binary,
        gold_decisions=gold_decisions,
        bsa_cutoff=bsa_cutoff,
    )

    review_to_exclude_count = sum(
        1
        for rec in changed_records
        if rec.from_decision == "Review" and rec.to_decision == "Exclude"
    )

    return ReviewToggleDelta(
        changed_count=len(changed_records),
        changed_patient_ids=[rec.patient_id for rec in changed_records],
        review_to_exclude_count=review_to_exclude_count,
        match_count_with_review=metrics_rev.predicted_counts["Match"],
        match_count_strict_binary=metrics_strict.predicted_counts["Match"],
        match_precision_with_review=metrics_rev.match_precision,
        match_precision_strict_binary=metrics_strict.match_precision,
        match_recall_with_review=metrics_rev.match_recall,
        match_recall_strict_binary=metrics_strict.match_recall,
        false_exclusions_delta=(
            metrics_strict.false_exclusions - metrics_rev.false_exclusions
        ),
        forced_exclusions_of_gold_review_delta=(
            metrics_strict.forced_exclusions_of_gold_review
            - metrics_rev.forced_exclusions_of_gold_review
        ),
        review_workload_delta=round(
            metrics_strict.deferred_share - metrics_rev.deferred_share, 4
        ),
        changed_records=changed_records,
    )


def _evaluate_record_live(
    record: ParsedPatientRecord, bsa_cutoff: int
) -> PipelineOutput:
    """Invoke `evaluate_record` live, bypassing the findings cache."""
    return evaluate_record(
        record,
        bsa_cutoff=bsa_cutoff,
        review_enabled=True,
        use_cache=False,
    )


def _score_split(
    split_name: Literal["dev_60", "holdout_20"],
    label_prefix: str,
    records: Sequence[ParsedPatientRecord],
    gold_file: GoldLabelFile,
    bsa_cutoff: int,
) -> SplitMetrics:
    """Score one split in complete isolation and return aggregate metrics only."""
    sorted_records = sorted(records, key=lambda rec: rec.patient_id)
    n = len(sorted_records)

    structured_decisions: list[StructuredDecision] = []
    strict_decisions: list[Decision] = []
    review_decisions: list[Decision] = []
    gold_decisions: list[Decision] = []
    verified_spans = 0
    contract_errors = 0

    for record in sorted_records:
        gold_label = gold_file.records.get(record.patient_id)
        if gold_label is None:
            raise KeyError(
                f"Missing gold label for split {split_name!r} record index "
                f"{len(gold_decisions)}."
            )
        gold_dec, _ = evaluate_gold_label(gold_label, bsa_cutoff)
        output = _evaluate_record_live(record, bsa_cutoff)

        structured_decisions.append(output.baseline.decision)
        strict_decisions.append(output.decision_strict_binary)
        review_decisions.append(output.decision_with_review)
        gold_decisions.append(gold_dec)

        verified_spans += sum(1 for finding in output.findings if finding.verified)
        contract_errors += len(output.contract_errors)

    reference_counts = _count_decisions(gold_decisions)
    gold_review_share = round(reference_counts["Review"] / n, 4) if n > 0 else 0.0

    structured_as_decision: list[Decision] = list(structured_decisions)
    modes: dict[EvalMode, ModeMetrics] = {
        "structured_screen": compute_mode_metrics(
            mode="structured_screen",
            label=MODE_LABELS["structured_screen"],
            structured_decisions=structured_decisions,
            predicted_decisions=structured_as_decision,
            gold_decisions=gold_decisions,
            bsa_cutoff=bsa_cutoff,
        ),
        "chart_strict_binary": compute_mode_metrics(
            mode="chart_strict_binary",
            label=MODE_LABELS["chart_strict_binary"],
            structured_decisions=structured_decisions,
            predicted_decisions=strict_decisions,
            gold_decisions=gold_decisions,
            bsa_cutoff=bsa_cutoff,
        ),
        "chart_with_review": compute_mode_metrics(
            mode="chart_with_review",
            label=MODE_LABELS["chart_with_review"],
            structured_decisions=structured_decisions,
            predicted_decisions=review_decisions,
            gold_decisions=gold_decisions,
            bsa_cutoff=bsa_cutoff,
        ),
    }

    total_spans = verified_spans + contract_errors
    verification_rate = (
        round(verified_spans / total_spans, 4) if total_spans > 0 else 1.0
    )

    return SplitMetrics(
        split_name=split_name,
        label=f"{label_prefix} (n={n})",
        n=n,
        reference_counts=reference_counts,
        gold_review_share=gold_review_share,
        modes=modes,
        traceability=TraceabilityMetrics(
            total_spans=total_spans,
            verified_spans=verified_spans,
            contract_errors=contract_errors,
            verification_rate=verification_rate,
        ),
    )


def run_evaluation(bsa_cutoff: int = 10) -> EvalRunResponse:
    """Execute deterministic live evaluation on `dev_60` and `holdout_20` separately."""
    validate_bsa_cutoff(bsa_cutoff)
    t0 = time.perf_counter()

    dev_metrics = _score_split(
        split_name="dev_60",
        label_prefix="Development",
        records=load_dev_records(),
        gold_file=load_dev_labels(),
        bsa_cutoff=bsa_cutoff,
    )
    holdout_metrics = _score_split(
        split_name="holdout_20",
        label_prefix="Holdout",
        records=load_holdout_records(),
        gold_file=load_holdout_labels(),
        bsa_cutoff=bsa_cutoff,
    )

    t1 = time.perf_counter()
    return EvalRunResponse(
        bsa_cutoff=bsa_cutoff,
        dataset_version=DATASET_VERSION,
        model_version=MODEL_VERSION,
        rules_version=RULES_VERSION,
        run_timestamp=datetime.now(timezone.utc).isoformat(),
        duration_ms=round((t1 - t0) * 1000.0, 2),
        dev=dev_metrics,
        holdout=holdout_metrics,
    )


def deterministic_payload(result: EvalRunResponse) -> dict[str, Any]:
    """Return the evaluation payload without wall-clock `run_timestamp`/`duration_ms`."""
    return result.model_dump(exclude={"run_timestamp", "duration_ms"})
