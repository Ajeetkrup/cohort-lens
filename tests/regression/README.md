# Holdout-Failure Regression Workflow

This directory stores targeted regression tests created when the locked evaluation holdout (`data/holdout_20/`) reveals a systematic failure mode, following **Cohort Lens Draft 0.5, Section 3**.

## Isolation Rules

1. **Never tune directly on `holdout_20`.** Do not copy patient IDs (`PAT-HOLD-*`), patient names, clinical note text, or holdout-specific phrases into `data/dev_60/`, `data/train_clauses.jsonl`, extractor regexes, or this test suite.
2. **Aggregate inspection only.** The web UI (`Evaluation` view), `POST /eval/run`, and `python -m backend.eval` expose aggregate metrics only for `holdout_20`. When a release review detects an unexpected holdout regression (for example, elevated false matches, false exclusions, review-cap breach, or contract errors), categorize the **general linguistic or rule-engine pattern** rather than memorizing a specific bundle.

## Adding a Regression Case

1. Author a **brand-new synthetic test case** in `tests/regression/test_reg_<issue_slug>.py` using freshly phrased clinical wording (zero verbatim normalized sentence overlap with `data/dev_60/`, `data/holdout_20/`, and `data/train_clauses.jsonl`).
2. Construct either a minimal `ParsedPatientRecord` (for full pipeline + rule-engine tests) or explicit `ParsedPatientRecord` + `EvidenceFinding` fixtures (for deterministic rule-engine tests).
3. Assert the exact expected `CriterionStatus`, `ResolutionState`, `Decision` (with review on and off), `ContractError` behavior, and offset verification (`note.text[char_start:char_end] == exact_quote`).
4. Fix the **general** extractor, Template Family C training corpus (`scripts/train_classifier.py`), or rule-engine defect, retrain if the classifier changed, and bump `MODEL_VERSION` / `RULES_VERSION` as appropriate.
5. Re-run `pytest -v` and confirm:
   - All regression, integrity, edge-case, and API/isolation tests pass.
   - Zero verbatim normalized sentence overlap remains across `train_clauses.jsonl`, `dev_60`, and `holdout_20`.
   - `python -m backend.eval --bsa 10 --json` remains bit-exact with `POST /eval/run?bsa=10` (excluding `run_timestamp` and `duration_ms`).

## Versioning & Holdout Retirement

If `holdout_20` is ever inspected at the record level to diagnose a defect, treat that holdout split as retired for unbiased evaluation and regenerate a fresh, disjoint holdout split (Template Family B+) with a bumped `DATASET_VERSION`.
