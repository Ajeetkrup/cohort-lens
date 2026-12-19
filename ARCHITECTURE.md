# Cohort Lens — Technical Architecture (Draft 0.5)

> **Non-clinical prototype notice:** Cohort Lens operates exclusively on **100% synthetic** FHIR R4 patient bundles against a **fictional** psoriasis cohort rule. It contains no real Protected Health Information (PHI) and carries **no clinical, diagnostic, or regulatory validity**.

---

## 1. System Overview

Cohort Lens compares a traditional **structured-only baseline screen** (ICD-10-CM `L40.0` + 12-month `MedicationDispense` history) against a deterministic, **3-stage chart-review pipeline** that reads dated dermatology `DocumentReference` clinical notes alongside structured FHIR resources.

```text
FHIR R4 Bundle (dev_60 / holdout_20)
        │
        ├──► Structured Baseline (backend/baseline.py)
        │         └──► StructuredDecision: Match | Exclude  (invariant to BSA cutoff)
        │
        └──► 3-Stage Chart Pipeline (backend/pipeline.py)
                  ├─ Stage 1: backend/extractor.py   ──► list[CandidateSpan] (8 SpanTypes, exact offsets)
                  ├─ Stage 2: backend/classifier.py  ──► (subject, assertion, display-only confidence)
                  └─ Stage 3: backend/rules.py       ──► verify_findings() + 4-criterion rule engine
                                                              │
                                                              ▼
                                                  With Review:   Match | Exclude | Review
                                                  Strict Binary: Match | Exclude
```

All inference runs **locally on CPU** with **zero external network calls**, **zero external model downloads**, and **no randomness at inference time**.

---

## 2. Three-Stage Pipeline & Rule Engine

### Stage 1 — Candidate Span Extraction (`backend/extractor.py`)
* Parses each `ParsedNote.text` (already `\n`-normalized during FHIR decoding) into sentences and local clauses (splitting on `;` and contrast conjunctions such as `but`, `however`, `though`, `although`, `whereas`, `while` so negation or uncertainty in one clause does not bleed into an adjacent clause).
* Emits only the **8 Draft 0.5 `SpanType` literals**:
  * **C1 (`active_plaque_psoriasis`):** `plaque_psoriasis` (sets `explicit_resolved=True` when the local clause explicitly states resolved/cleared/remission disease).
  * **C2 (`current_bsa`):** `bsa_measurement` — parses scalar percentages (e.g., `10%`, `10.0%`, `0%`) and ranges (e.g., `8–12%`, `8-12%`, `8 to 12%`) into `value_min`, `value_max`, and `unit="%"` (ignoring values `> 100`).
  * **C3 (`prior_topical_failure`):** `topical_failure`, `topical_controlled`, `topical_naive`, `topical_mention` (deduplicated within overlapping spans in priority order: `topical_failure > topical_naive > topical_controlled > topical_mention`).
  * **C4 (`no_prior_biologic`):** `biologic_ever_use`, `biologic_current_use` (explicitly distinguishing lifetime exposure/naivete from current ongoing therapy).
* Every `CandidateSpan` slices `exact_quote = note.text[char_start:char_end]` directly from Python `str` indices.

### Stage 2 — Swappable Context Classifier (`backend/classifier.py`)
* Exposes a `ContextClassifier` `Protocol` with `model_version: str`, `predict(candidates: list[CandidateSpan]) -> list[tuple[Subject, Assertion, float]]`, and `predict_one(...)`, allowing future replacement (e.g., with a transformer or structured NER head) without modifying the extractor, rule engine, evaluation harness, or API.
* Default implementation: `SklearnContextClassifier`, loading the versioned joblib artifact `backend/artifacts/context_classifier_v0.5.0.joblib` (and sibling `context_classifier_v0.5.0.meta.json`).
* All custom scikit-learn transformers live inside importable `backend` module code (never inside `scripts/train_classifier.py`) so `joblib.load()` is independent of `__main__`.
* Feature pipeline (`FeatureUnion`):
  1. Word n-gram `TfidfVectorizer` `(1, 3)` on the span-marked clause (`TYPE_<span_type>` prefix + explicit span boundary markers).
  2. Character `char_wb` n-gram `TfidfVectorizer` `(3, 5)` on the span-marked clause.
  3. `RelativePositionCueExtractor` encoding `span_type` one-hot features, clause boundary flags, and relative signed distances / directional indicators to negation, double-negation/uncertainty override (`cannot be ruled out`, `could not be excluded`, etc.), historical, current/affirmed, family-history, and other-subject cues.
* Two `LogisticRegression` heads predict:
  * `subject` ∈ `{"patient", "family", "other"}`
  * `assertion` ∈ `{"affirmed", "negated", "historical", "uncertain"}`
* `confidence = round(min(p_subject_max, p_assertion_max), 4)` (clamped to `[0.0, 1.0]`) is **display-only and uncalibrated**; it is **never** used for thresholding or decision routing.

### Stage 3 — Deterministic Rule Engine (`backend/rules.py`)
1. **Offset Verification Contract (runs first):**
   `verify_findings(record, findings)` verifies every `EvidenceFinding` against the source `ParsedNote`:
   * `source_id` resolves to a note on the record,
   * `0 <= char_start <= char_end <= len(note.text)`, and
   * `note.text[char_start:char_end] == exact_quote`.

   Any failing finding is **discarded**, logged as a warning, and recorded in `contract_errors`. Any criterion with `>= 1` `ContractError` is immediately forced to `raw_status="Unresolved"` with `resolution_state="contract_error"`.

2. **Four-Criterion Evaluation (at discrete BSA cutoff ∈ `{5, 10, 15, 20}`):**
   * **C1 — Active plaque psoriasis** (latest-date note(s) only, `note.is_latest == True`): patient `affirmed` + `negated` on latest date → `Unresolved` (`conflicting_sources`); `affirmed` → `Passed`; `negated` (or affirmed patient `BSA 0%` without affirmed psoriasis) → `Failed`; `uncertain`, bare `historical`, or `family`/`other`-only → `Unresolved` (`uncertain_or_ambiguous`); none → `Unresolved` (`missing_in_chart`).
   * **C2 — Current BSA ≥ cutoff** (latest-date note(s) only; older BSA is **not** carried forward): patient affirmed `bsa_measurement` spans are checked for same-date contradictions (`conflicting_sources`), cutoff-spanning ranges (`value_min < cutoff <= value_max` → `Unresolved`), all `value_min >= cutoff` (`Passed`), or all `value_max < cutoff` (`Failed`). Non-affirmed/non-patient only → `uncertain_or_ambiguous`; absent → `missing_in_chart`.
   * **C3 — Prior topical failure** (all notes, patient subject): `topical_failure` + `topical_naive` → `Unresolved` (`conflicting_sources`); `topical_failure` → `Passed` (takes precedence over later `topical_controlled`); `topical_naive` or `topical_controlled` only → `Failed`; neutral `topical_mention` / uncertain / non-patient → `uncertain_or_ambiguous`; absent → `missing_in_chart`.
   * **C4 — No prior biologic exposure** (all notes + `MedicationDispense` + `dispense-history-complete`, strict precedence):
     1. Completed biologic fill **and** negated `biologic_ever_use` → `Unresolved` (`conflicting_sources`). Negated `biologic_current_use` (e.g., *"not currently on biologics"*) does **not** contest a prior completed fill.
     2. Completed biologic fill **or** affirmed/historical `biologic_ever_use` / `biologic_current_use` (including unbilled office starter samples) → `Failed` (overrides incomplete dispense history).
     3. Incomplete dispense history (`dispense_history_complete == False`) **or** uncertain biologic span → `Unresolved` (closes the incomplete-history dead zone even when a note states biologic-naive).
     4. Otherwise → `Passed`.
   * Note: `cancelled` and `entered-in-error` `MedicationDispense` entries are ignored by both the structured baseline and C4, while still listed in `related_dispense_ids` for reviewer auditability.

3. **Decision Aggregation & Review-Toggle Invariant:**
   * **With Review (3-way):** `"Exclude"` if any criterion has `raw_status == "Failed"`, else `"Review"` if any has `raw_status == "Unresolved"`, else `"Match"`.
   * **Strict Binary (review off):** `"Match"` iff all four criteria have `raw_status == "Passed"`, else `"Exclude"`. Every `Unresolved` criterion is flagged with `mapped_by_review_off=True` and `effective_status="Failed"`.
   * **Invariant:** Toggling review deferral off **never** promotes an `Unresolved` record to `Match` and **never** changes `Match` count, `Match` precision, or `Match` recall. Every record that changes moves strictly `Review → Exclude`.

---

## 3. FHIR R4 Bundle Schema & Custom Extensions

Each patient record is stored as a standalone FHIR R4 `Bundle` (`resourceType: "Bundle"`, `type: "collection"`):

| Resource / Field | Purpose |
| --- | --- |
| `Patient` | Synthetic `id`, `name`, `birthDate`, `gender`. |
| `Condition` | ICD-10-CM (`http://hl7.org/fhir/sid/icd-10-cm`) code, `clinicalStatus`, `verificationStatus`, `recordedDate`. Baseline requires active `L40.0` not `refuted` or `entered-in-error`. |
| `MedicationDispense` | 12-month dispense log (`status` ∈ `completed`, `cancelled`, `entered-in-error`, `whenHandedOver`, `daysSupply`). |
| `DocumentReference` | 1–2 dated clinical notes per bundle; `content[0].attachment.data` is base64-encoded UTF-8 plain text normalized to `\n` line endings. Sorted newest-first by `(date, id)`; all notes sharing the maximum `date` receive `is_latest=True`. |

**Custom Extensions:**
* Bundle extension `https://cohort-lens.example/fhir/StructureDefinition/dispense-history-complete` (`valueBoolean`): indicates whether the 12-month dispense feed is complete (`false` triggers C4 deferral unless overridden by positive exposure).
* `MedicationDispense` extension `https://cohort-lens.example/fhir/StructureDefinition/medication-class` (`valueCode` / `valueString`): `"topical_psoriasis"`, `"biologic"`, or `"other"`.

---

## 4. Dataset Splits & Holdout Isolation

Cohort Lens strictly separates three disjoint synthetic corpora (generated from three distinct template families with fixed seeds and **zero verbatim normalized sentence overlap** across splits):

| Split / Artifact | Path | Count | Template Family | Accessibility |
| --- | --- | ---: | --- | --- |
| Development cohort | `data/dev_60/PAT-DEV-001..060.json` + `data/labels_dev.json` | 60 | Family A (SOAP / progress notes) | Inspectable via `/cohort`, `/records/{id}`, and scored in `/eval/run` |
| Locked holdout cohort | `data/holdout_20/PAT-HOLD-001..020.json` + `data/labels_holdout.json` | 20 | Family B (consultation / referral letters) | **Aggregate-only** via `backend/evaluation.py` (`POST /eval/run`, `python -m backend.eval`) |
| Classifier training clauses | `data/train_clauses.jsonl` | 3,596 | Family C (paraphrased training clauses) | Used solely by `scripts/train_classifier.py` |

**Isolation Controls:**
* `load_dev_record_by_id()` exclusively reads `data/dev_60/` and returns `None` for any `PAT-HOLD-*` or unknown identifier.
* `GET /records/{patient_id}` explicitly masks `PAT-HOLD-*` (case-insensitive) with the identical HTTP `404` payload (`{"detail": "Record not found"}`) returned for unknown IDs.
* `GET /health` checks holdout availability by file presence only, without loading or returning holdout bundle contents.
* `GET /cohort` reads only `load_dev_records()` and `load_dev_labels()`.
* `run_evaluation()` scores `dev_60` and `holdout_20` **separately (never pooled)** and emits `SplitMetrics` using `MatrixCellSummary` (no `patient_ids`, no names, no note text).
* `POST /eval/run` adds a defense-in-depth serialization guard raising HTTP `500` if `"PAT-HOLD"` ever appeared in the serialized `holdout` payload.
* Gold reference `Review` share is capped at `<= 40%` per split at the default `10%` BSA cutoff (`<= 24/60` dev, `<= 8/20` holdout). Predicted deferred share is checked against a `<= 50%` workload cap at the `10%` cutoff (`review_cap_checked = (bsa_cutoff == 10)`).

---

## 5. HTTP API & Evaluation Contract

Implemented in `backend/api.py` (FastAPI `0.5.0`, zero authentication / API keys in Draft 0.5). Both `POST /eval/run` and `python -m backend.eval --json` call the same `backend.evaluation.run_evaluation()` function and yield **bit-exact** JSON once `run_timestamp` and `duration_ms` are excluded.

| Method & Path | Query Params | Response Model | Notes |
| --- | --- | --- | --- |
| `GET /health` | — | `HealthResponse` | Status, `dataset_version`, `model_version`, `rules_version`, `dev_count`, `valid_bsa_cutoffs`, `holdout_available`. |
| `GET /cohort` | `bsa` (`5\|10\|15\|20`, default `10`), `review` (`bool`, default `true`) | `CohortResponse` | `dev_60` only: baseline/chart counts, 6-cell `2 × 3` matrix (with `patient_ids`), `review_toggle_delta`, 60 `CohortRecordSummary` rows. |
| `GET /records/{patient_id}` | `bsa` (`5\|10\|15\|20`, default `10`), `review` (`bool`, default `true`) | `RecordDetail` | `dev_60` only; full conditions, dispenses, notes, 4 criteria, verified findings, `contract_errors`, gold reference. `PAT-HOLD-*` & unknown → `404` (`"Record not found"`). |
| `POST /eval/run` | `bsa` (`5\|10\|15\|20`, default `10`) | `EvalRunResponse` | Live execution over `dev_60` and `holdout_20` separately; aggregate metrics, 3×3 confusion matrices, `2 × 3` shift summaries (no `patient_ids`), traceability counts. |

**Validation & Error Behavior:**
* `BsaCutoff = Annotated[Literal[5, 10, 15, 20], BeforeValidator(_coerce_bsa_cutoff)]` enforces discrete integer cutoffs (coercing integer query strings like `"10"` while rejecting floats, booleans, and out-of-set values) at the FastAPI boundary, exporting OpenAPI `type: integer, enum: [5, 10, 15, 20]`; any other value (e.g., `0`, `7`, `25`, `"10.0"`, `"abc"`) returns HTTP `422 Unprocessable Entity`.
* `0/0` precision or recall denominators serialize as `null` in JSON (rendered as `unavailable` in the UI and CLI).

**CORS & Single-Container Serving:**
* `COHORT_LENS_CORS_ORIGINS` (comma-separated) configures allowed origins; defaults to `http://localhost:5173,http://127.0.0.1:5173` (with `allow_credentials=False`).
* If `frontend/dist` exists at startup, `backend/api.py` mounts `/assets` and serves `index.html` for non-API SPA routes (excluding `/health`, `/cohort`, `/records`, `/eval`, `/docs`, `/redoc`, `/openapi.json`), enabling single-container Docker deployment alongside standard Vite dev proxy usage.

---

## 6. Evaluation Metric Definitions (Draft 0.5)

For each mode (`structured_screen`, `chart_strict_binary`, `chart_with_review`) on a split of size `n`:

* `tp`: `pred == "Match"` and `gold == "Match"`
* `fp` (`false_matches`): `pred == "Match"` and `gold in ("Exclude", "Review")`
* `fn`: `pred in ("Exclude", "Review")` and `gold == "Match"`
* `match_precision`: `round(tp / (tp + fp), 4)` if `tp + fp > 0` else `None`
* `match_recall`: `round(tp / (tp + fn), 4)` if `tp + fn > 0` else `None`
* `false_exclusions`: `pred == "Exclude"` and `gold == "Match"`
* `forced_exclusions_of_gold_review`: `pred == "Exclude"` and `gold == "Review"`
* `deferred_count` / `deferred_share`: count (and `round(count / n, 4)`) where `pred == "Review"`
* `confusion_matrix`: `3 × 3` in order `["Match", "Exclude", "Review"]` (`row = reference`, `col = predicted`)
* `traceability`: `total_spans = verified_spans + contract_errors`; `verification_rate = round(verified_spans / total_spans, 4)` (or `1.0` if `total_spans == 0`)

---

## 7. Pinned Dependency Versions

Exact versions from `requirements.txt` (Python `>= 3.11`; verified on Python `3.12.10`):

<!-- PINNED_DEPS_START -->
| Package | Pinned Version |
| --- | --- |
| `fastapi` | `0.168.3` |
| `uvicorn[standard]` | `0.58.0` |
| `pydantic` | `2.14.4` |
| `scikit-learn` | `1.10.0` |
| `numpy` | `2.5.5` |
| `scipy` | `1.18.1` |
| `joblib` | `1.6.0` |
| `pytest` | `9.2.0` |
| `httpx` | `0.29.0` |
<!-- PINNED_DEPS_END -->

Frontend runtime: React 19 + TypeScript + Material-UI (MUI) 7 + Vite 6 (see `frontend/package.json` and `frontend/package-lock.json`).

---

## 8. Explicitly Deferred Scope (Post-Draft 0.5)

The following capabilities are intentionally excluded from Draft 0.5:
* Real EHR / FHIR server integration, SMART on FHIR, authentication, RBAC, and API keys.
* Real patient data, PHI handling, HIPAA compliance controls, or de-identification pipelines.
* Continuous / arbitrary BSA slider cutoffs (Draft 0.5 restricts to `{5, 10, 15, 20}`%).
* Probability calibration and confidence-based automated thresholding.
* Persistence of reviewer adjudications, audit database, or static saved evaluation snapshots.
* External LLM/API calls, GPU-dependent transformer models, or downloadable model weights.
* Multi-disease cohorts or full clinical trial protocol authoring.
