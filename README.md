# Cohort Lens

**When does a clinical note change who qualifies for a cohort?** Two patients pass the same screen based on diagnosis codes and prescription fills. One note says “Plaque psoriasis was ruled out.” The other says “Plaque psoriasis cannot be ruled out.” Cohort Lens excludes the first record and sends the second to a reviewer.

Explore 60 synthetic psoriasis records and trace each decision to a note, a missing fact, or a conflict between sources.

[Run locally](#run-locally) · [Try a case](#try-a-case) · [How decisions work](#how-decisions-work) · [Evaluation](#evaluation) · [Development](#development)

![Compare view showing how 36 initial matches and 24 exclusions become 18 matches, 17 reviews and 25 exclusions after reading the notes.](docs/images/compare.png)

> **Synthetic data only.** This independent prototype uses a fictional eligibility rule. It has no clinical, diagnostic, or regulatory validity. It does not accept patient uploads or connect to an EHR.

## Run locally

The synthetic FHIR R4 records and trained model are included. Inference runs on CPU without an account, API key, or model download.

With Docker running, build and start the app from the project root.

```sh
docker build -t cohort-lens:0.5.0 .
docker run --rm -p 127.0.0.1:8000:8000 cohort-lens:0.5.0
```

Open [Cohort Lens](http://127.0.0.1:8000/). On your first visit, select **Take a 1-minute tour**. The invitation disappears after 20 seconds. The **? Guide** button stays in the header.

Prefer running Python and Node.js directly? Follow the [development setup](#development).

## Try a case

Keep **BSA ≥ 10%** and **Review on** for these examples. BSA is the percentage of body surface area affected.

1. In **Compare**, select **Removed by notes**. **Records** lists the 13 patients who matched on codes and fills but failed a chart criterion.
2. Open `PAT-DEV-001`. In **Inspector**, select **Active plaque psoriasis**. Read the sentence around the highlighted diagnosis to see why it failed.
3. Select **Compare records** and choose `PAT-DEV-002` as **Record B**. Both records have 14% BSA. Only the first note rules out the diagnosis.
4. Return to **Compare** and open **Did the patient use a biologic?** In `PAT-DEV-003`, the note documents starter samples absent from the fill history. That counts as prior use. In `PAT-DEV-004`, the note denies prior use despite a completed fill. The conflicting evidence requires review.

<details>
<summary>See the two diagnosis notes side by side</summary>

![Inspector comparing the failed diagnosis criterion in PAT-DEV-001 with the unresolved criterion in PAT-DEV-002, including both source sentences.](docs/images/inspector.png)

</details>

## How decisions work

The [structured screen](backend/baseline.py) looks for an active `L40.0` diagnosis, at least one completed topical psoriasis fill, and no completed biologic fills in the 12-month history. It ignores refuted diagnoses and entries marked as errors.

The [chart rules](backend/rules.py) require **all four criteria to pass**. Any failure means **Exclude**. If nothing fails and a criterion remains unresolved, the record goes to **Review**.

| Criterion | Evidence that matters |
| --- | --- |
| Active plaque psoriasis | The latest visit must confirm active disease in the patient. Family history alone leaves this unresolved. |
| Current BSA | Use measurements from the latest visit only. At a 10% cutoff, exactly 10% passes and a range of 8–12% leaves the criterion unresolved. |
| Prior topical failure | A note must document an inadequate response or intolerance. A prescription fill alone leaves the response unknown. |
| No prior biologic use | A pass requires a complete fill history, no completed biologic fills, and no evidence of possible or confirmed exposure. |

Open the **BSA** control to try 5%, 10%, 15%, or 20%. The structured screen stays fixed. **Strict binary** moves every deferred record to **Exclude**. The set of matches, match precision, and match recall stay the same.

### From a note to a decision

The [extractor](backend/extractor.py) locates phrases and measurements. A local [scikit-learn classifier](backend/classifier.py) identifies the subject and labels each finding as affirmed, negated, historical, or uncertain. If a quote fails to match the note at its recorded character offsets, the rules discard it and mark the criterion unresolved.

In **Inspector**, expand **Diagnosis codes & prescription fills** or **Raw span predictions** to audit the inputs. Confidence scores are uncalibrated and never determine eligibility.

## Evaluation

Select **Evaluation → Run evaluation** to score the structured screen and both chart modes. Rerun after changing the BSA cutoff. `POST /eval/run` and the CLI share one [evaluation function](backend/evaluation.py).

### What changed at 10% BSA?

With review enabled, notes changed **36 of 60** development decisions. They added 6 matches, removed 13, and sent 17 records to review. In **Compare → Matrix**, select any of the six counts to see those records.

| Codes and fills | Chart match | Chart review | Chart exclude | Total |
| --- | ---: | ---: | ---: | ---: |
| Match | 12 | 11 | 13 | 36 |
| Exclude | 6 | 6 | 12 | 24 |
| **Total** | **18** | **17** | **25** | **60** |

The matrix shows which decisions changed. **Evaluation** checks those decisions against the reference labels. The table below shows the chart results with review enabled.

| Dataset v0.5.0 | Chart matches | Sent to review | Verified evidence spans |
| --- | ---: | ---: | ---: |
| Development (60 records) | 18 | 17 (28.3%) | 294 / 294 |
| Holdout (20 records) | 6 | 5 (25.0%) | 102 / 102 |

At this cutoff, **strict binary** keeps all 18 development matches but automatically excludes all 17 records labeled for review. Match precision and recall alone hide those exclusions.

The UI, API, and CLI report each dataset separately and expose only aggregate holdout results. The classifier was trained on a separate corpus of 3,596 synthetic clauses. These small, generated datasets cannot establish real-world performance.

## Development

Use **Python 3.12** and **Node.js 22** to match the Docker build. The pinned scientific packages require Python 3.12 or newer. Start both terminals in the project root.

### Terminal 1 · FastAPI

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000
```

### Terminal 2 · React and Vite

```sh
cd frontend
npm ci
npm run dev
```

Open [the development UI](http://127.0.0.1:5173/). If PowerShell blocks `npm.ps1`, use `npm.cmd` in place of `npm`.

- **UI reports offline?** Check [API health](http://127.0.0.1:8000/health). Vite forwards API requests to port 8000. Start FastAPI and select **Retry**.
- **Seeing an older UI on port 8000?** Use port 5173 for live edits. To serve a new build from FastAPI, run `npm run build` in `frontend/` and restart FastAPI.
- **Hosting the frontend separately?** Set `VITE_API_BASE_URL` before building and include the frontend origin in `COHORT_LENS_CORS_ORIGINS` on the server.

### Tests and offline evaluation

From the project root, use the virtual environment’s Python. On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m backend.eval --bsa 10
.\.venv\Scripts\python.exe -m backend.eval --bsa 10 --json
```

To compare CLI and API output, omit `run_timestamp` and `duration_ms`. The remaining metrics should agree for the same cutoff, data, model, and rules.

<details>
<summary>Regenerate the synthetic data and retrain the classifier</summary>

These commands overwrite the generated bundles, labels, training corpus, and model artifacts. Review the [holdout regression procedure](tests/regression/README.md) before changing evaluation data.

```powershell
.\.venv\Scripts\python.exe scripts/generate_data.py
.\.venv\Scripts\python.exe scripts/train_classifier.py
```

</details>

## Reference

- [Architecture](ARCHITECTURE.md) covers rule precedence, FHIR extensions, and metric definitions.
- [Interactive API docs](http://127.0.0.1:8000/docs) let you try `GET /health`, `GET /cohort`, `GET /records/{patient_id}`, and `POST /eval/run` locally.
- [Dockerfile](Dockerfile) and [render.yaml](render.yaml) configure the single-container deployment.
