"""FastAPI backend for Cohort Lens (Draft 0.5).

Exposes read-only inspection endpoints over the synthetic `dev_60` cohort plus
a live aggregate-only `POST /eval/run` endpoint scoring `dev_60` and locked
`holdout_20` separately.
"""

from __future__ import annotations

import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BeforeValidator

from backend.data_loader import (
    DATA_DIR,
    PROJECT_ROOT,
    load_dev_labels,
    load_dev_record_by_id,
    load_dev_records,
)
from backend.evaluation import compute_review_toggle_delta, run_evaluation
from backend.pipeline import (
    PipelineOutput,
    evaluate_record,
    extract_and_classify,
    get_classifier,
)
from backend.rules import evaluate_gold_label
from backend.schemas import (
    COMPARE_CELL_LABELS,
    COMPARE_CELL_ORDER,
    DATASET_VERSION,
    MODEL_VERSION,
    RULES_VERSION,
    VALID_BSA_CUTOFFS,
    CohortRecordSummary,
    CohortResponse,
    Decision,
    EvalRunResponse,
    HealthResponse,
    MatrixCell,
    ParsedPatientRecord,
    RecordDetail,
    StructuredDecision,
)

logger = logging.getLogger(__name__)

def _coerce_bsa_cutoff(value: object) -> object:
    """Coerce integer query strings (e.g. ``"10"``) before ``Literal`` validation."""
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"[+-]?\d+", stripped):
            return int(stripped)
    return value


BsaCutoff = Annotated[Literal[5, 10, 15, 20], BeforeValidator(_coerce_bsa_cutoff)]

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
RESERVED_API_PREFIXES = frozenset(
    {"health", "cohort", "records", "eval", "docs", "redoc", "openapi.json"}
)

_SCENARIO_HINT_OVERRIDES: dict[str, str] = {
    "direct_negation": "Direct negation",
    "diagnostic_uncertainty": "Diagnostic uncertainty",
    "unbilled_office_samples": "Unbilled office samples",
    "claim_note_biologic_conflict": "Claim vs. note conflict",
    "family_history_only": "Family history only",
    "resolved_historical_disease": "Resolved disease (BSA 0%)",
    "topical_fill_no_failure": "Topical fill, no failure",
    "bsa_exact_cutoff_10": "BSA exact cutoff (10%)",
    "added_non_l40_0_code": "Added (non-L40.0 code)",
    "matched_multi_note_worsening": "Multi-note worsening BSA",
}

_ACRONYM_TOKENS: dict[str, str] = {
    "bsa": "BSA",
    "bio": "biologic",
    "eie": "entered-in-error",
    "l40.0": "L40.0",
    "l40.9": "L40.9",
    "icd": "ICD",
    "fhir": "FHIR",
    "pa": "PA",
    "vs": "vs.",
}


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get("COHORT_LENS_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or [
        item.strip() for item in DEFAULT_CORS_ORIGINS.split(",") if item.strip()
    ]


def _format_scenario_hint(scenario_tag: str | None) -> str | None:
    if not scenario_tag:
        return None
    normalized = scenario_tag.strip().lower()
    if normalized in _SCENARIO_HINT_OVERRIDES:
        return _SCENARIO_HINT_OVERRIDES[normalized]
    normalized = re.sub(
        r"(?:^|_)l40_(\d)(?=_|$)",
        lambda m: f"{'_' if m.group(0).startswith('_') else ''}l40.{m.group(1)}",
        normalized,
    )
    normalized = re.sub(
        r"(?:^|_)(\d+)_(\d+)$",
        lambda m: f"_{m.group(1)}–{m.group(2)}%",
        normalized,
    )
    normalized = re.sub(
        r"(?:^|_)(\d+)$",
        lambda m: f"_{m.group(1)}%",
        normalized,
    )
    parts = [part for part in re.split(r"[_\-\s]+", normalized) if part]
    if not parts:
        return None
    rendered = [
        _ACRONYM_TOKENS.get(part, part.upper() if re.fullmatch(r"c[1-4]", part) else part)
        for part in parts
    ]
    text = " ".join(rendered)
    return text[0].upper() + text[1:]


def _evaluate_both_modes(
    record: ParsedPatientRecord, bsa_cutoff: int
) -> tuple[PipelineOutput, PipelineOutput]:
    """Extract and classify a dev record once, then evaluate both review modes."""
    raw_findings = extract_and_classify(record, use_cache=False)
    out_rev = evaluate_record(
        record,
        bsa_cutoff=bsa_cutoff,
        review_enabled=True,
        findings=raw_findings,
    )
    out_strict = evaluate_record(
        record,
        bsa_cutoff=bsa_cutoff,
        review_enabled=False,
        findings=raw_findings,
    )
    return out_rev, out_strict


def _is_holdout_available() -> bool:
    holdout_dir = DATA_DIR / "holdout_20"
    labels_path = DATA_DIR / "labels_holdout.json"
    return (
        holdout_dir.is_dir()
        and labels_path.is_file()
        and any(holdout_dir.glob("PAT-HOLD-*.json"))
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm dev records, labels, and classifier artifact at server startup."""
    try:
        get_classifier()
        load_dev_records()
        load_dev_labels()
    except Exception as exc:  # pragma: no cover - surfaced by request handlers if missing
        logger.warning("Startup warmup skipped due to initialization error: %s", exc)
    yield


app = FastAPI(
    title="Cohort Lens API",
    version="0.5.0",
    description=(
        "Synthetic FHIR R4 psoriasis cohort review prototype (Draft 0.5). "
        "Inspection endpoints serve `dev_60` only; `POST /eval/run` returns "
        "strictly aggregate metrics for `dev_60` and locked `holdout_20`."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Return service health, pinned artifact versions, and cohort availability."""
    return HealthResponse(
        status="ok",
        dataset_version=DATASET_VERSION,
        model_version=MODEL_VERSION,
        rules_version=RULES_VERSION,
        dev_count=len(load_dev_records()),
        valid_bsa_cutoffs=list(VALID_BSA_CUTOFFS),
        holdout_available=_is_holdout_available(),
    )


@app.get("/cohort", response_model=CohortResponse, tags=["cohort"])
def get_cohort(bsa: BsaCutoff = 10, review: bool = True) -> CohortResponse:
    """Evaluate and return the `dev_60` cohort matrix, delta, and record summaries."""
    dev_records = load_dev_records()
    dev_labels = load_dev_labels()

    outputs_with_review: list[PipelineOutput] = []
    outputs_strict_binary: list[PipelineOutput] = []
    gold_decisions: list[Decision] = []
    summaries: list[CohortRecordSummary] = []

    structured_counts: dict[StructuredDecision, int] = {"Match": 0, "Exclude": 0}
    chart_counts: dict[Decision, int] = {"Match": 0, "Exclude": 0, "Review": 0}
    cell_patient_ids: dict[tuple[StructuredDecision, Decision], list[str]] = {
        (struct_dec, chart_dec): [] for _, struct_dec, chart_dec in COMPARE_CELL_ORDER
    }

    for record in dev_records:
        gold_label = dev_labels.records[record.patient_id]
        gold_dec, _ = evaluate_gold_label(gold_label, bsa)

        out_rev, out_strict = _evaluate_both_modes(record, bsa)
        active = out_rev if review else out_strict

        outputs_with_review.append(out_rev)
        outputs_strict_binary.append(out_strict)
        gold_decisions.append(gold_dec)

        structured_dec = active.baseline.decision
        chart_dec = active.decision
        structured_counts[structured_dec] += 1
        chart_counts[chart_dec] += 1
        cell_patient_ids[(structured_dec, chart_dec)].append(record.patient_id)

        primary_codes = list(dict.fromkeys(cond.code for cond in record.conditions))
        latest_note_date = record.notes[0].date if record.notes else ""

        summaries.append(
            CohortRecordSummary(
                patient_id=record.patient_id,
                full_name=record.full_name,
                age=record.age,
                gender=record.gender,
                active_l40_0=active.baseline.has_active_l40_0,
                primary_codes=primary_codes,
                completed_topical_fills=active.baseline.completed_topical_count,
                completed_biologic_fills=active.baseline.completed_biologic_count,
                dispense_history_complete=record.dispense_history_complete,
                note_count=len(record.notes),
                latest_note_date=latest_note_date,
                structured_decision=structured_dec,
                chart_decision=chart_dec,
                chart_decision_with_review=active.decision_with_review,
                chart_decision_strict_binary=active.decision_strict_binary,
                compare_cell=active.compare_cell,
                compare_cell_label=active.compare_cell_label,
                changed_by_review_toggle=active.changed_by_review_toggle,
                toggle_trigger_criteria=list(active.toggle_trigger_criteria),
                criteria_statuses={
                    c.key: c.effective_status for c in active.criteria
                },
                criteria_raw_statuses={c.key: c.raw_status for c in active.criteria},
                latest_bsa_display=active.latest_bsa_display,
                scenario_hint=_format_scenario_hint(gold_label.scenario_tag),
                gold_decision=gold_dec,
            )
        )

    total_count = len(dev_records)
    matrix: list[MatrixCell] = []
    for cell_key, struct_dec, chart_dec in COMPARE_CELL_ORDER:
        pids = cell_patient_ids[(struct_dec, chart_dec)]
        matrix.append(
            MatrixCell(
                key=cell_key,
                label=COMPARE_CELL_LABELS[cell_key],
                structured=struct_dec,
                chart=chart_dec,
                count=len(pids),
                share=round(len(pids) / total_count, 4) if total_count > 0 else 0.0,
                patient_ids=pids,
            )
        )

    delta = compute_review_toggle_delta(
        outputs_with_review=outputs_with_review,
        outputs_strict_binary=outputs_strict_binary,
        gold_decisions=gold_decisions,
        bsa_cutoff=bsa,
    )

    return CohortResponse(
        bsa_cutoff=bsa,
        review_enabled=review,
        dataset_version=DATASET_VERSION,
        model_version=MODEL_VERSION,
        rules_version=RULES_VERSION,
        total_count=total_count,
        structured_counts=structured_counts,
        chart_counts=chart_counts,
        matrix=matrix,
        review_toggle_delta=delta,
        records=summaries,
    )


@app.get("/records/{patient_id}", response_model=RecordDetail, tags=["records"])
def get_record(
    patient_id: str, bsa: BsaCutoff = 10, review: bool = True
) -> RecordDetail:
    """Return full evidence detail for a single `dev_60` record.

    Holdout IDs (`PAT-HOLD-*`) return the exact same HTTP 404 payload as
    unknown identifiers.
    """
    if patient_id.upper().startswith("PAT-HOLD-"):
        raise HTTPException(status_code=404, detail="Record not found")

    record = load_dev_record_by_id(patient_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")

    gold_label = load_dev_labels().records[record.patient_id]
    gold_dec, gold_criteria = evaluate_gold_label(gold_label, bsa)
    output = evaluate_record(record, bsa_cutoff=bsa, review_enabled=review)

    return RecordDetail(
        patient_id=record.patient_id,
        full_name=record.full_name,
        birth_date=record.birth_date,
        age=record.age,
        gender=record.gender,
        bsa_cutoff=bsa,
        review_enabled=review,
        dispense_history_complete=record.dispense_history_complete,
        conditions=record.conditions,
        dispenses=record.dispenses,
        notes=record.notes,
        structured_decision=output.baseline.decision,
        structured_reasons=output.baseline.reasons,
        chart_decision=output.decision,
        chart_decision_with_review=output.decision_with_review,
        chart_decision_strict_binary=output.decision_strict_binary,
        compare_cell=output.compare_cell,
        compare_cell_label=output.compare_cell_label,
        changed_by_review_toggle=output.changed_by_review_toggle,
        toggle_trigger_criteria=list(output.toggle_trigger_criteria),
        criteria=output.criteria,
        findings=output.findings,
        contract_errors=output.contract_errors,
        gold_decision=gold_dec,
        gold_criteria=gold_criteria,
    )


@app.post("/eval/run", response_model=EvalRunResponse, tags=["evaluation"])
def post_eval_run(bsa: BsaCutoff = 10) -> EvalRunResponse:
    """Run live deterministic evaluation on `dev_60` and `holdout_20` separately."""
    result = run_evaluation(bsa_cutoff=bsa)
    holdout_serialized = result.holdout.model_dump_json()
    if "PAT-HOLD" in holdout_serialized.upper():
        logger.error("Defense-in-depth holdout isolation check failed.")
        raise HTTPException(status_code=500, detail="Holdout isolation check failed")
    return result


def _mount_frontend_if_built(application: FastAPI, dist_dir: Path) -> None:
    """Serve built Vite SPA assets when `frontend/dist` exists (single-container deploy)."""
    if not dist_dir.is_dir():
        return

    resolved_dist = dist_dir.resolve()
    assets_dir = resolved_dist / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    index_file = resolved_dist / "index.html"

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        first_segment = full_path.strip("/").split("/", 1)[0]
        if first_segment in RESERVED_API_PREFIXES:
            raise HTTPException(status_code=404, detail="Not found")

        if full_path:
            candidate = (resolved_dist / full_path).resolve()
            if candidate.is_relative_to(resolved_dist) and candidate.is_file():
                return FileResponse(candidate)

        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="Not found")


_mount_frontend_if_built(app, PROJECT_ROOT / "frontend" / "dist")
