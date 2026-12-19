"""Dataset integrity, FHIR R4 structure, and split-isolation tests for Cohort Lens."""

from __future__ import annotations

import base64
import json
import re
from collections import Counter
from pathlib import Path

from backend.baseline import run_baseline
from backend.data_loader import (
    DATA_DIR,
    load_dev_labels,
    load_dev_records,
    load_holdout_labels,
    load_holdout_records,
)
from backend.rules import evaluate_gold_label
from backend.schemas import (
    COMPARE_CELL_ORDER,
    DISPENSE_COMPLETE_EXT_URL,
    MED_CLASS_EXT_URL,
    get_compare_cell,
)

DEV_DIR = DATA_DIR / "dev_60"
HOLDOUT_DIR = DATA_DIR / "holdout_20"
TRAIN_CLAUSES_PATH = DATA_DIR / "train_clauses.jsonl"

EXPECTED_DEV_IDS = [f"PAT-DEV-{i:03d}" for i in range(1, 61)]
EXPECTED_HOLD_IDS = [f"PAT-HOLD-{i:03d}" for i in range(1, 21)]
VALID_DISPENSE_STATUSES = {"completed", "cancelled", "entered-in-error"}
VALID_MED_CLASSES = {"topical_psoriasis", "biologic", "other"}


def normalize_sentence(text: str) -> str:
    """Normalize whitespace and casing for verbatim sentence comparison."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def split_normalized_sentences(text: str) -> set[str]:
    """Split a note into normalized non-empty sentences."""
    parts = re.split(r"\n+|(?<=[.!?])\s+", text)
    sentences: set[str] = set()
    for part in parts:
        norm = normalize_sentence(part)
        if norm:
            sentences.add(norm)
    return sentences


def _decode_bundle_note_texts(bundle: dict) -> list[str]:
    texts: list[str] = []
    for entry in bundle.get("entry", []):
        resource = entry.get("resource", {})
        if resource.get("resourceType") == "DocumentReference":
            encoded = resource["content"][0]["attachment"]["data"]
            raw = base64.b64decode(encoded, validate=True)
            texts.append(raw.decode("utf-8"))
    return texts


def _load_raw_bundle(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_valid_fhir_bundle(path: Path, expected_id: str) -> None:
    bundle = _load_raw_bundle(path)
    assert bundle.get("resourceType") == "Bundle", f"{path.name}: missing Bundle resourceType"
    assert isinstance(bundle.get("entry"), list) and bundle["entry"], f"{path.name}: empty entries"

    # Custom Bundle extension: dispense-history-complete with strict boolean valueBoolean
    extensions = bundle.get("extension") or []
    disp_exts = [ext for ext in extensions if ext.get("url") == DISPENSE_COMPLETE_EXT_URL]
    assert len(disp_exts) == 1, f"{path.name}: expected exactly 1 dispense-history-complete extension"
    assert isinstance(disp_exts[0].get("valueBoolean"), bool), (
        f"{path.name}: dispense-history-complete valueBoolean must be bool"
    )

    resources = [entry.get("resource", {}) for entry in bundle["entry"]]
    patients = [r for r in resources if r.get("resourceType") == "Patient"]
    conditions = [r for r in resources if r.get("resourceType") == "Condition"]
    dispenses = [r for r in resources if r.get("resourceType") == "MedicationDispense"]
    docs = [r for r in resources if r.get("resourceType") == "DocumentReference"]

    assert len(patients) == 1, f"{path.name}: expected exactly 1 Patient"
    patient = patients[0]
    assert patient.get("id") == expected_id, f"{path.name}: Patient.id mismatch"
    assert patient.get("name"), f"{path.name}: Patient missing name"
    assert patient.get("birthDate"), f"{path.name}: Patient missing birthDate"
    assert patient.get("gender") in {"male", "female", "other", "unknown"}, (
        f"{path.name}: invalid Patient.gender"
    )

    assert len(conditions) >= 1, f"{path.name}: expected >= 1 Condition"
    for cond in conditions:
        codings = cond.get("code", {}).get("coding", [])
        assert codings, f"{path.name}: Condition missing coding"
        assert codings[0].get("code"), f"{path.name}: Condition missing code"
        assert cond.get("clinicalStatus", {}).get("coding"), (
            f"{path.name}: Condition missing clinicalStatus"
        )

    # MedicationDispense may be empty on edge cases; validate every present entry
    for disp in dispenses:
        assert disp.get("status") in VALID_DISPENSE_STATUSES, (
            f"{path.name}: invalid MedicationDispense status {disp.get('status')!r}"
        )
        med_exts = [
            ext for ext in (disp.get("extension") or []) if ext.get("url") == MED_CLASS_EXT_URL
        ]
        assert len(med_exts) == 1, f"{path.name}: MedicationDispense missing medication-class ext"
        med_cls = med_exts[0].get("valueCode") or med_exts[0].get("valueString")
        assert med_cls in VALID_MED_CLASSES, (
            f"{path.name}: invalid medication-class {med_cls!r}"
        )

    assert 1 <= len(docs) <= 2, f"{path.name}: expected 1 or 2 DocumentReference notes, got {len(docs)}"
    for doc in docs:
        assert doc.get("date"), f"{path.name}: DocumentReference missing date"
        content = doc.get("content") or []
        assert len(content) >= 1, f"{path.name}: DocumentReference missing content"
        attachment = content[0].get("attachment") or {}
        encoded = attachment.get("data")
        assert isinstance(encoded, str) and encoded, f"{path.name}: missing attachment.data"
        decoded_bytes = base64.b64decode(encoded, validate=True)
        decoded_text = decoded_bytes.decode("utf-8")
        assert "\r" not in decoded_text, f"{path.name}: decoded note contains CR (\\r)"
        assert decoded_text.strip(), f"{path.name}: decoded note is blank"


def test_exact_bundle_counts_and_filenames() -> None:
    dev_files = sorted(p.name for p in DEV_DIR.glob("*.json"))
    hold_files = sorted(p.name for p in HOLDOUT_DIR.glob("*.json"))
    assert dev_files == [f"{pid}.json" for pid in EXPECTED_DEV_IDS]
    assert hold_files == [f"{pid}.json" for pid in EXPECTED_HOLD_IDS]


def test_disjoint_patient_ids() -> None:
    dev_ids = {r.patient_id for r in load_dev_records()}
    hold_ids = {r.patient_id for r in load_holdout_records()}
    assert len(dev_ids) == 60
    assert len(hold_ids) == 20
    assert dev_ids == set(EXPECTED_DEV_IDS)
    assert hold_ids == set(EXPECTED_HOLD_IDS)
    assert dev_ids.isdisjoint(hold_ids)


def test_all_dev_bundles_valid_fhir_r4() -> None:
    for pid in EXPECTED_DEV_IDS:
        _assert_valid_fhir_bundle(DEV_DIR / f"{pid}.json", pid)


def test_all_holdout_bundles_valid_fhir_r4() -> None:
    for pid in EXPECTED_HOLD_IDS:
        _assert_valid_fhir_bundle(HOLDOUT_DIR / f"{pid}.json", pid)


def test_gold_labels_match_bundle_ids() -> None:
    dev_labels = load_dev_labels()
    hold_labels = load_holdout_labels()

    assert dev_labels.split == "dev_60"
    assert hold_labels.split == "holdout_20"
    assert set(dev_labels.records.keys()) == set(EXPECTED_DEV_IDS)
    assert set(hold_labels.records.keys()) == set(EXPECTED_HOLD_IDS)

    for pid, label in dev_labels.records.items():
        assert label.patient_id == pid
    for pid, label in hold_labels.records.items():
        assert label.patient_id == pid


def test_gold_review_share_cap_at_default_cutoff() -> None:
    dev_labels = load_dev_labels()
    hold_labels = load_holdout_labels()

    dev_decisions = [evaluate_gold_label(lbl, 10)[0] for lbl in dev_labels.records.values()]
    hold_decisions = [evaluate_gold_label(lbl, 10)[0] for lbl in hold_labels.records.values()]

    dev_review = sum(1 for d in dev_decisions if d == "Review")
    hold_review = sum(1 for d in hold_decisions if d == "Review")

    assert dev_review <= 24, f"Dev gold Review {dev_review}/60 exceeds 40% cap (24)"
    assert hold_review <= 8, f"Holdout gold Review {hold_review}/20 exceeds 40% cap (8)"


def test_dev_all_six_matrix_cells_populated_at_default() -> None:
    records = load_dev_records()
    labels = load_dev_labels().records
    cell_counts: Counter[str] = Counter()

    for rec in records:
        structured = run_baseline(rec).decision
        gold_decision, _ = evaluate_gold_label(labels[rec.patient_id], 10)
        cell_key, _ = get_compare_cell(structured, gold_decision)
        cell_counts[cell_key] += 1

    expected_keys = [key for key, _, _ in COMPARE_CELL_ORDER]
    assert sum(cell_counts.values()) == 60
    missing = [key for key in expected_keys if cell_counts[key] < 1]
    assert not missing, f"Empty gold matrix cell(s) in dev_60 at bsa=10: {missing} ({dict(cell_counts)})"


def test_zero_verbatim_sentence_overlap_across_splits_and_training() -> None:
    dev_sentences: set[str] = set()
    for pid in EXPECTED_DEV_IDS:
        bundle = _load_raw_bundle(DEV_DIR / f"{pid}.json")
        for text in _decode_bundle_note_texts(bundle):
            dev_sentences.update(split_normalized_sentences(text))

    hold_sentences: set[str] = set()
    for pid in EXPECTED_HOLD_IDS:
        bundle = _load_raw_bundle(HOLDOUT_DIR / f"{pid}.json")
        for text in _decode_bundle_note_texts(bundle):
            hold_sentences.update(split_normalized_sentences(text))

    assert dev_sentences, "No sentences extracted from dev_60"
    assert hold_sentences, "No sentences extracted from holdout_20"

    dev_hold_overlap = sorted(dev_sentences & hold_sentences)
    assert not dev_hold_overlap, (
        f"Found {len(dev_hold_overlap)} overlapping sentence(s) between dev_60 and holdout_20: "
        f"{dev_hold_overlap[:10]}"
    )

    assert TRAIN_CLAUSES_PATH.is_file(), f"Missing {TRAIN_CLAUSES_PATH}"
    train_sentences: set[str] = set()
    with TRAIN_CLAUSES_PATH.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            for field in ("sentence", "text", "clause"):
                val = row.get(field)
                if isinstance(val, str) and val.strip():
                    train_sentences.add(normalize_sentence(val))
                    train_sentences.update(split_normalized_sentences(val))
                    if field in ("sentence", "text"):
                        break
            else:
                raise AssertionError(f"train_clauses.jsonl line {line_no} missing text field")

    assert train_sentences, "No sentences extracted from train_clauses.jsonl"

    train_dev_overlap = sorted(train_sentences & dev_sentences)
    assert not train_dev_overlap, (
        f"Found {len(train_dev_overlap)} overlapping sentence(s) between train_clauses and dev_60: "
        f"{train_dev_overlap[:10]}"
    )

    train_hold_overlap = sorted(train_sentences & hold_sentences)
    assert not train_hold_overlap, (
        f"Found {len(train_hold_overlap)} overlapping sentence(s) between train_clauses and holdout_20: "
        f"{train_hold_overlap[:10]}"
    )
