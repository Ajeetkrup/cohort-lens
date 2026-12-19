"""FHIR R4 bundle parser and split-isolated dataset loaders for Cohort Lens."""

import base64
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from backend.schemas import (
    DISPENSE_COMPLETE_EXT_URL,
    MED_CLASS_EXT_URL,
    GoldLabelFile,
    MedicationClass,
    ParsedCondition,
    ParsedDispense,
    ParsedNote,
    ParsedPatientRecord,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEV_DIR = DATA_DIR / "dev_60"
HOLDOUT_DIR = DATA_DIR / "holdout_20"
DEV_LABELS_PATH = DATA_DIR / "labels_dev.json"
HOLDOUT_LABELS_PATH = DATA_DIR / "labels_holdout.json"
REFERENCE_DATE = date(2026, 12, 1)


def _find_extension(extensions: list[dict[str, Any]] | None, url: str) -> dict[str, Any] | None:
    if not extensions:
        return None
    for ext in extensions:
        if isinstance(ext, dict) and ext.get("url") == url:
            return ext
    return None


def _extract_coding_code(codeable: dict[str, Any] | None) -> str | None:
    if not isinstance(codeable, dict):
        return None
    codings = codeable.get("coding")
    if isinstance(codings, list) and codings:
        first = codings[0]
        if isinstance(first, dict) and first.get("code") is not None:
            return str(first["code"])
    return None


def _compute_age(birth_date_str: str, ref_date: date = REFERENCE_DATE) -> int:
    born = date.fromisoformat(birth_date_str[:10])
    return (
        ref_date.year
        - born.year
        - ((ref_date.month, ref_date.day) < (born.month, born.day))
    )


def _extract_full_name(patient: dict[str, Any]) -> str:
    names = patient.get("name")
    if isinstance(names, list) and names:
        primary = names[0]
        if isinstance(primary, dict):
            if primary.get("text"):
                return str(primary["text"]).strip()
            parts: list[str] = []
            given = primary.get("given")
            if isinstance(given, list):
                parts.extend(str(g).strip() for g in given if str(g).strip())
            family = primary.get("family")
            if family:
                parts.append(str(family).strip())
            if parts:
                return " ".join(parts)
    return str(patient.get("id", "Unknown"))


def _decode_note_text(doc: dict[str, Any]) -> str:
    content = doc.get("content")
    if not isinstance(content, list) or not content:
        raise ValueError(f"DocumentReference {doc.get('id')} is missing content[0].")
    attachment = content[0].get("attachment")
    if not isinstance(attachment, dict) or "data" not in attachment:
        raise ValueError(
            f"DocumentReference {doc.get('id')} is missing content[0].attachment.data."
        )
    raw_bytes = base64.b64decode(attachment["data"])
    decoded = raw_bytes.decode("utf-8")
    return decoded.replace("\r\n", "\n").replace("\r", "\n")


def parse_fhir_bundle(bundle: dict[str, Any]) -> ParsedPatientRecord:
    """Parse a single FHIR R4 Bundle dict into a validated ParsedPatientRecord."""
    if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
        raise ValueError("Expected a FHIR R4 resource with resourceType == 'Bundle'.")

    complete_ext = _find_extension(bundle.get("extension"), DISPENSE_COMPLETE_EXT_URL)
    dispense_history_complete = (
        bool(complete_ext.get("valueBoolean", False)) if complete_ext is not None else False
    )

    patient_resource: dict[str, Any] | None = None
    conditions: list[ParsedCondition] = []
    dispenses: list[ParsedDispense] = []
    notes: list[ParsedNote] = []

    for entry in bundle.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        resource = entry.get("resource")
        if not isinstance(resource, dict):
            continue
        rtype = resource.get("resourceType")

        if rtype == "Patient":
            patient_resource = resource
        elif rtype == "Condition":
            code_obj = resource.get("code") or {}
            codings = code_obj.get("coding") or []
            coding = codings[0] if codings and isinstance(codings[0], dict) else {}
            conditions.append(
                ParsedCondition(
                    id=str(resource["id"]),
                    code=str(coding.get("code", "")),
                    system=str(coding.get("system", "")),
                    display=str(coding.get("display") or code_obj.get("text") or ""),
                    clinical_status=_extract_coding_code(resource.get("clinicalStatus")) or "",
                    verification_status=_extract_coding_code(
                        resource.get("verificationStatus")
                    ),
                    recorded_date=(
                        str(resource["recordedDate"])
                        if resource.get("recordedDate") is not None
                        else None
                    ),
                )
            )
        elif rtype == "MedicationDispense":
            med_obj = resource.get("medicationCodeableConcept") or {}
            med_codings = med_obj.get("coding") or []
            med_coding = (
                med_codings[0]
                if med_codings and isinstance(med_codings[0], dict)
                else {}
            )
            med_name = str(med_obj.get("text") or med_coding.get("display") or "")
            med_ext = _find_extension(resource.get("extension"), MED_CLASS_EXT_URL)
            med_class_raw: str = "other"
            if med_ext is not None:
                med_class_raw = str(
                    med_ext.get("valueCode") or med_ext.get("valueString") or "other"
                )
            med_class: MedicationClass = med_class_raw  # type: ignore[assignment]
            days_supply_obj = resource.get("daysSupply")
            days_supply: int | None = None
            if isinstance(days_supply_obj, dict) and days_supply_obj.get("value") is not None:
                days_supply = int(days_supply_obj["value"])
            dispenses.append(
                ParsedDispense(
                    id=str(resource["id"]),
                    medication_name=med_name,
                    medication_class=med_class,
                    status=resource["status"],
                    when_handed_over=(
                        str(resource["whenHandedOver"])
                        if resource.get("whenHandedOver") is not None
                        else None
                    ),
                    days_supply=days_supply,
                )
            )
        elif rtype == "DocumentReference":
            attachment = ((resource.get("content") or [{}])[0]).get("attachment") or {}
            type_obj = resource.get("type") or {}
            type_codings = type_obj.get("coding") or []
            type_display = (
                type_codings[0].get("display")
                if type_codings and isinstance(type_codings[0], dict)
                else None
            )
            title = str(
                resource.get("description")
                or attachment.get("title")
                or type_obj.get("text")
                or type_display
                or "Clinical Note"
            )
            authors = resource.get("author") or []
            author = "Unknown Author"
            if authors and isinstance(authors[0], dict):
                author = str(authors[0].get("display") or authors[0].get("reference") or author)
            notes.append(
                ParsedNote(
                    id=str(resource["id"]),
                    date=str(resource["date"]),
                    title=title,
                    author=author,
                    text=_decode_note_text(resource),
                    is_latest=False,
                )
            )

    if patient_resource is None:
        raise ValueError("FHIR Bundle is missing a Patient resource.")

    notes.sort(key=lambda n: (n.date, n.id), reverse=True)
    if notes:
        max_date = notes[0].date
        notes = [n.model_copy(update={"is_latest": n.date == max_date}) for n in notes]

    birth_date = str(patient_resource["birthDate"])
    patient_id = str(patient_resource["id"])

    return ParsedPatientRecord(
        patient_id=patient_id,
        full_name=_extract_full_name(patient_resource),
        birth_date=birth_date,
        age=_compute_age(birth_date),
        gender=str(patient_resource.get("gender", "unknown")),
        dispense_history_complete=dispense_history_complete,
        conditions=conditions,
        dispenses=dispenses,
        notes=notes,
    )


def _load_bundle_file(path: Path) -> ParsedPatientRecord:
    with path.open("r", encoding="utf-8") as fh:
        return parse_fhir_bundle(json.load(fh))


@lru_cache(maxsize=1)
def _load_dev_records_cached() -> tuple[ParsedPatientRecord, ...]:
    paths = sorted(DEV_DIR.glob("PAT-DEV-*.json"))
    records = [_load_bundle_file(p) for p in paths]
    records.sort(key=lambda r: r.patient_id)
    return tuple(records)


@lru_cache(maxsize=1)
def _load_dev_index_cached() -> dict[str, ParsedPatientRecord]:
    return {rec.patient_id: rec for rec in _load_dev_records_cached()}


@lru_cache(maxsize=1)
def _load_holdout_records_cached() -> tuple[ParsedPatientRecord, ...]:
    paths = sorted(HOLDOUT_DIR.glob("PAT-HOLD-*.json"))
    records = [_load_bundle_file(p) for p in paths]
    records.sort(key=lambda r: r.patient_id)
    return tuple(records)


def load_dev_records() -> list[ParsedPatientRecord]:
    """Load all dev_60 patient records sorted by patient_id."""
    return list(_load_dev_records_cached())


def load_dev_record_by_id(patient_id: str) -> ParsedPatientRecord | None:
    """Return a dev_60 record by ID, or None for holdout/unknown IDs."""
    if not isinstance(patient_id, str) or not patient_id.startswith("PAT-DEV-"):
        return None
    return _load_dev_index_cached().get(patient_id)


def load_holdout_records() -> list[ParsedPatientRecord]:
    """Load all holdout_20 patient records strictly for aggregate evaluation/tests."""
    return list(_load_holdout_records_cached())


@lru_cache(maxsize=1)
def load_dev_labels() -> GoldLabelFile:
    """Load gold reference labels for dev_60."""
    with DEV_LABELS_PATH.open("r", encoding="utf-8") as fh:
        return GoldLabelFile.model_validate(json.load(fh))


@lru_cache(maxsize=1)
def load_holdout_labels() -> GoldLabelFile:
    """Load gold reference labels for holdout_20 (aggregate evaluation/tests only)."""
    with HOLDOUT_LABELS_PATH.open("r", encoding="utf-8") as fh:
        return GoldLabelFile.model_validate(json.load(fh))


def clear_caches() -> None:
    """Clear all LRU caches for records and gold label files."""
    _load_dev_records_cached.cache_clear()
    _load_dev_index_cached.cache_clear()
    _load_holdout_records_cached.cache_clear()
    load_dev_labels.cache_clear()
    load_holdout_labels.cache_clear()
