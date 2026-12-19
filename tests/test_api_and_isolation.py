"""FastAPI contract, review-toggle invariance, reproducibility, and strict holdout-isolation tests."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from backend.api import app
from backend.data_loader import PROJECT_ROOT, load_holdout_records
from backend.schemas import COMPARE_CELL_ORDER, VALID_BSA_CUTOFFS


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "PAT-HOLD-" not in resp.text
    assert "PAT-HOLD" not in resp.text

    data = resp.json()
    assert data["status"] == "ok"
    assert data["dev_count"] == 60
    assert data["valid_bsa_cutoffs"] == list(VALID_BSA_CUTOFFS)
    assert data["holdout_available"] is True
    for field in ("dataset_version", "model_version", "rules_version"):
        assert isinstance(data[field], str) and data[field]


@pytest.mark.parametrize("bad_bsa", [0, 7, 25, "abc"])
def test_cohort_rejects_invalid_bsa(client: TestClient, bad_bsa) -> None:
    resp = client.get(f"/cohort?bsa={bad_bsa}")
    assert resp.status_code == 422


def test_cohort_matrix_baseline_invariance_and_cutoff_sensitivity(client: TestClient) -> None:
    expected_cell_keys = [k for k, _, _ in COMPARE_CELL_ORDER]
    baseline_counts_ref = None
    baseline_per_record_ref = None
    chart_counts_by_bsa: dict[int, tuple[int, int, int]] = {}

    for bsa in VALID_BSA_CUTOFFS:
        for review in (True, False):
            resp = client.get(f"/cohort?bsa={bsa}&review={'true' if review else 'false'}")
            assert resp.status_code == 200, resp.text
            data = resp.json()

            assert data["bsa_cutoff"] == bsa
            assert data["review_enabled"] is review
            assert data["total_count"] == 60
            assert len(data["records"]) == 60

            matrix = data["matrix"]
            assert [cell["key"] for cell in matrix] == expected_cell_keys
            assert sum(cell["count"] for cell in matrix) == 60

            match_row_sum = sum(cell["count"] for cell in matrix if cell["structured"] == "Match")
            excl_row_sum = sum(cell["count"] for cell in matrix if cell["structured"] == "Exclude")
            assert match_row_sum == data["structured_counts"]["Match"]
            assert excl_row_sum == data["structured_counts"]["Exclude"]

            per_record_baseline = {
                rec["patient_id"]: rec["structured_decision"] for rec in data["records"]
            }
            if baseline_counts_ref is None:
                baseline_counts_ref = data["structured_counts"]
                baseline_per_record_ref = per_record_baseline
            else:
                assert data["structured_counts"] == baseline_counts_ref
                assert per_record_baseline == baseline_per_record_ref

            if review:
                cc = data["chart_counts"]
                chart_counts_by_bsa[bsa] = (cc["Match"], cc["Exclude"], cc["Review"])

    assert len(set(chart_counts_by_bsa.values())) >= 2, (
        f"Chart counts did not vary across BSA cutoffs: {chart_counts_by_bsa}"
    )


def test_review_toggle_invariant_across_all_cutoffs(client: TestClient) -> None:
    for bsa in VALID_BSA_CUTOFFS:
        r_on = client.get(f"/cohort?bsa={bsa}&review=true").json()
        r_off = client.get(f"/cohort?bsa={bsa}&review=false").json()

        delta = r_on["review_toggle_delta"]
        assert delta["match_count_with_review"] == delta["match_count_strict_binary"]
        assert delta["match_precision_with_review"] == delta["match_precision_strict_binary"]
        assert delta["match_recall_with_review"] == delta["match_recall_strict_binary"]
        assert r_on["chart_counts"]["Match"] == r_off["chart_counts"]["Match"]
        assert r_off["chart_counts"]["Review"] == 0

        on_by_id = {r["patient_id"]: r["chart_decision"] for r in r_on["records"]}
        off_by_id = {r["patient_id"]: r["chart_decision"] for r in r_off["records"]}
        changed_ids = []
        for pid in on_by_id:
            if on_by_id[pid] != off_by_id[pid]:
                assert on_by_id[pid] == "Review" and off_by_id[pid] == "Exclude", (
                    f"{pid} at bsa={bsa}: unexpected transition {on_by_id[pid]} -> {off_by_id[pid]}"
                )
                changed_ids.append(pid)

        assert set(changed_ids) == set(delta["changed_patient_ids"])
        assert delta["changed_count"] == len(changed_ids)
        assert delta["review_to_exclude_count"] == len(changed_ids)


def test_all_dev_records_offsets_and_criteria_verified(client: TestClient) -> None:
    total_findings = 0
    for i in range(1, 61):
        pid = f"PAT-DEV-{i:03d}"
        resp = client.get(f"/records/{pid}")
        assert resp.status_code == 200, f"{pid}: HTTP {resp.status_code}"
        detail = resp.json()

        assert detail["patient_id"] == pid
        assert len(detail["criteria"]) == 4
        assert detail["contract_errors"] == []

        notes_by_id = {n["id"]: n["text"] for n in detail["notes"]}
        for finding in detail["findings"]:
            total_findings += 1
            note_text = notes_by_id[finding["source_id"]]
            start = finding["char_start"]
            end = finding["char_end"]
            assert 0 <= start <= end <= len(note_text), f"{pid}: out-of-bounds offset"
            assert note_text[start:end] == finding["exact_quote"], (
                f"{pid}: offset mismatch for {finding['finding_id']}: "
                f"{note_text[start:end]!r} != {finding['exact_quote']!r}"
            )
            assert finding["verified"] is True

    assert total_findings > 0, "Expected at least one verified finding across dev_60"


def test_holdout_records_return_generic_404(client: TestClient) -> None:
    missing_resp = client.get("/records/PAT-DOES-NOT-EXIST")
    assert missing_resp.status_code == 404
    generic_detail = missing_resp.json()

    for i in range(1, 21):
        pid = f"PAT-HOLD-{i:03d}"
        resp = client.get(f"/records/{pid}")
        assert resp.status_code == 404, f"{pid} returned {resp.status_code}"
        assert resp.json() == generic_detail
        assert pid not in resp.text


@pytest.mark.parametrize("bad_bsa", [0, 7, 25, "abc"])
def test_eval_run_rejects_invalid_bsa(client: TestClient, bad_bsa) -> None:
    resp = client.post(f"/eval/run?bsa={bad_bsa}")
    assert resp.status_code == 422


def test_eval_run_all_cutoffs_caps_and_traceability(client: TestClient) -> None:
    for bsa in VALID_BSA_CUTOFFS:
        resp = client.post(f"/eval/run?bsa={bsa}")
        assert resp.status_code == 200, f"bsa={bsa}: {resp.text}"
        payload = resp.json()
        assert payload["bsa_cutoff"] == bsa
        assert payload["dev"]["n"] == 60
        assert payload["holdout"]["n"] == 20

        for split_key in ("dev", "holdout"):
            split = payload[split_key]
            trace = split["traceability"]
            assert trace["contract_errors"] == 0, f"{split_key} bsa={bsa} had contract errors"
            assert trace["verification_rate"] == 1.0, (
                f"{split_key} bsa={bsa} verification_rate={trace['verification_rate']}"
            )

        if bsa == 10:
            for split_key in ("dev", "holdout"):
                with_rev = payload[split_key]["modes"]["chart_with_review"]
                assert with_rev["review_cap_checked"] is True
                assert with_rev["deferred_share"] <= 0.50, (
                    f"{split_key} deferred_share={with_rev['deferred_share']} exceeds 0.50"
                )
                assert with_rev["review_cap_exceeded"] is False


def test_eval_api_and_cli_bit_exact_reproducibility(client: TestClient) -> None:
    api_resp = client.post("/eval/run?bsa=10")
    assert api_resp.status_code == 200
    api_data = api_resp.json()

    proc = subprocess.run(
        [sys.executable, "-m", "backend.eval", "--bsa", "10", "--json"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    cli_data = json.loads(proc.stdout)

    for key in ("run_timestamp", "duration_ms"):
        assert key in api_data
        assert key in cli_data
        api_data.pop(key)
        cli_data.pop(key)

    assert api_data == cli_data


def test_strict_holdout_isolation_across_all_http_responses(client: TestClient) -> None:
    holdout_records = load_holdout_records()
    holdout_names = {rec.full_name for rec in holdout_records}
    holdout_sentences: set[str] = set()
    for rec in holdout_records:
        for note in rec.notes:
            for part in re.split(r"\n+|(?<=[.!?])\s+", note.text):
                norm = _normalize_ws(part)
                if len(norm) >= 25:
                    holdout_sentences.add(norm)

    responses: list[tuple[str, str]] = [
        ("GET /health", client.get("/health").text),
        ("GET /cohort", client.get("/cohort?bsa=10&review=true").text),
        ("GET /cohort (strict)", client.get("/cohort?bsa=10&review=false").text),
        ("POST /eval/run", client.post("/eval/run?bsa=10").text),
    ]
    for i in range(1, 61):
        pid = f"PAT-DEV-{i:03d}"
        responses.append((f"GET /records/{pid}", client.get(f"/records/{pid}").text))

    for label, body in responses:
        assert "PAT-HOLD" not in body.upper(), f"Leaked PAT-HOLD token in {label}"
        body_norm = _normalize_ws(body)
        for name in holdout_names:
            assert name.lower() not in body_norm, f"Leaked holdout name {name!r} in {label}"
        for sent in holdout_sentences:
            assert sent not in body_norm, f"Leaked holdout sentence {sent!r} in {label}"
