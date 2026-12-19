"""Generate Template Family C training clauses and train the local context classifier.

Outputs:
- data/train_clauses.jsonl
- backend/artifacts/context_classifier_v0.5.0.joblib
- backend/artifacts/context_classifier_v0.5.0.meta.json

Strictly CPU-only, deterministic (fixed seed), zero external model downloads,
and asserts zero verbatim normalized sentence overlap with dev_60 and holdout_20.
"""

from __future__ import annotations

import base64
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.classifier import (  # noqa: E402
    DEFAULT_META_PATH,
    DEFAULT_MODEL_PATH,
    _locate_span,
    build_feature_union,
    build_head_classifier,
)
from backend.extractor import _clause_is_explicitly_resolved, _split_clauses, split_sentences  # noqa: E402
from backend.schemas import (  # noqa: E402
    DATASET_VERSION,
    MODEL_VERSION,
    Assertion,
    CriterionKey,
    SpanType,
    Subject,
)

TRAIN_JSONL_PATH = PROJECT_ROOT / "data" / "train_clauses.jsonl"
DEV_DIR = PROJECT_ROOT / "data" / "dev_60"
HOLDOUT_DIR = PROJECT_ROOT / "data" / "holdout_20"
SEED = 20260503

_SPAN_TO_CRITERION: dict[SpanType, CriterionKey] = {
    "plaque_psoriasis": "active_plaque_psoriasis",
    "bsa_measurement": "current_bsa",
    "topical_failure": "prior_topical_failure",
    "topical_controlled": "prior_topical_failure",
    "topical_naive": "prior_topical_failure",
    "topical_mention": "prior_topical_failure",
    "biologic_ever_use": "no_prior_biologic",
    "biologic_current_use": "no_prior_biologic",
}

_HERO_FORBIDDEN = {
    "plaque psoriasis was ruled out",
    "plaque psoriasis cannot be ruled out",
    "failed prior adalimumab starter samples from outside clinic",
    "strictly biologic-naive; prior authorization was canceled and never dispensed",
    "plaque psoriasis is resolved; skin clear, bsa 0%",
}

_PLAQUE_TERMS = [
    "plaque psoriasis",
    "psoriasis vulgaris",
    "psoriatic plaques",
    "chronic plaque psoriasis",
    "plaque-type psoriasis",
]
_PLAQUE_ACTIVE_TERMS = [
    "active plaque psoriasis",
    "plaque psoriasis",
    "chronic plaque psoriasis",
    "psoriasis vulgaris",
    "psoriatic plaques",
    "persistent psoriatic plaques",
    "erythematous psoriatic plaques",
]
_SITES = [
    "extensor elbows",
    "bilateral knees",
    "the lower back",
    "scalp margins",
    "the posterior trunk",
    "distal shins",
    "both forearms",
    "the gluteal cleft",
]
_ALT_DX = [
    "nummular dermatitis",
    "seborrheic dermatitis",
    "chronic eczema",
    "lichen simplex chronicus",
    "pityriasis rubra pilaris",
    "tinea corporis",
    "contact dermatitis",
    "subacute cutaneous lupus",
]
_FAMILY_RELS = [
    "mother",
    "father",
    "older sister",
    "younger brother",
    "maternal aunt",
    "paternal uncle",
    "maternal grandmother",
    "paternal grandfather",
    "first-degree sibling",
    "adult daughter",
    "adult son",
    "maternal cousin",
    "twin sister",
    "older brother",
]
_OTHER_RELS = [
    "spouse",
    "husband",
    "wife",
    "domestic partner",
    "roommate",
    "housemate",
    "coworker",
    "office colleague",
    "next-door neighbor",
    "close friend",
    "primary caregiver",
    "household contact",
]
_YEARS = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]
_MONTHS = ["January", "March", "May", "July", "September", "November"]
_TIME_AGO = ["six months ago", "two years ago", "three years ago", "18 months ago", "last autumn", "last winter"]

_TOPICAL_AGENTS = [
    "clobetasol 0.05% ointment",
    "triamcinolone 0.1% cream",
    "betamethasone dipropionate ointment",
    "halobetasol propionate cream",
    "mometasone furoate ointment",
    "fluocinonide 0.05% gel",
    "calcipotriene 0.005% foam",
    "tacrolimus 0.1% ointment",
    "tazarotene 0.1% gel",
    "roflumilast cream",
    "tapinarof cream",
    "high-potency topical steroids",
    "topical corticosteroids",
    "prescription topical therapy",
    "combination clobetasol and calcipotriene",
    "topicals",
    "triamcinolone cream and betamethasone ointment",
    "mid-potency topical steroids",
]

_BIO_AGENTS = [
    "adalimumab",
    "Humira",
    "etanercept",
    "Enbrel",
    "infliximab",
    "Remicade",
    "certolizumab pegol",
    "ustekinumab",
    "Stelara",
    "secukinumab",
    "Cosentyx",
    "ixekizumab",
    "Taltz",
    "brodalumab",
    "guselkumab",
    "Tremfya",
    "risankizumab",
    "Skyrizi",
    "tildrakizumab",
    "Ilumya",
    "bimekizumab",
    "Bimzelx",
    "TNF inhibitor therapy",
    "IL-17 inhibitor therapy",
    "IL-23 inhibitor therapy",
    "systemic biologic therapy",
    "biologic agents",
    "biologic therapy",
    "biologics",
]
_BIO_DRUGS = [
    "adalimumab",
    "Humira",
    "etanercept",
    "Enbrel",
    "infliximab",
    "ustekinumab",
    "Stelara",
    "secukinumab",
    "Cosentyx",
    "ixekizumab",
    "Taltz",
    "guselkumab",
    "Tremfya",
    "risankizumab",
    "Skyrizi",
    "tildrakizumab",
    "bimekizumab",
    "certolizumab",
    "brodalumab",
]
_BSA_SCALARS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "10.0", "11", "12", "13", "14", "15", "16", "18", "20", "22", "25", "28", "32"]
_BSA_RANGES = [
    ("3", "5", "3–5%"),
    ("5", "8", "5–8%"),
    ("6", "9", "6-9%"),
    ("8", "12", "8–12%"),
    ("8", "12", "8 to 12%"),
    ("9", "11", "9%–11%"),
    ("10", "14", "10–14%"),
    ("12", "15", "12–15%"),
    ("12", "15", "12% to 15%"),
    ("14", "18", "14-18%"),
    ("15", "20", "15–20%"),
    ("16", "22", "16 to 22%"),
    ("20", "25", "20–25%"),
]
_OUTSIDE_VENUES = [
    "a prior outside practice",
    "an external dermatology office",
    "a community clinic",
    "a separate specialty center",
    "an earlier clinic",
    "another provider's office",
]
_SAMPLE_NOUNS = [
    "starter samples",
    "office samples",
    "clinic samples",
    "sample pens",
    "sample injections",
    "sample doses",
]


def normalize_sentence(text: str) -> str:
    """Canonical normalization for overlap checks (lowercase, whitespace, dashes, punctuation)."""
    t = text.strip().lower()
    t = (
        t.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    t = re.sub(r"\s+", " ", t)
    t = t.strip(" \t\r\n.,;:!?()[]\"'-")
    return t


def normalize_alnum(text: str) -> str:
    t = normalize_sentence(text)
    t = re.sub(r"[^a-z0-9%]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _extract_bundle_sentences(bundle_dir: Path) -> tuple[set[str], set[str]]:
    """Collect normalized sentences from all DocumentReference notes in a bundle directory."""
    norm_exact: set[str] = set()
    norm_fuzzy: set[str] = set()
    if not bundle_dir.is_dir():
        return norm_exact, norm_fuzzy
    for path in sorted(bundle_dir.glob("*.json")):
        bundle = json.loads(path.read_text(encoding="utf-8"))
        for entry in bundle.get("entry", []):
            res = entry.get("resource", {})
            if res.get("resourceType") != "DocumentReference":
                continue
            for content in res.get("content", []):
                b64 = content.get("attachment", {}).get("data", "")
                if not b64:
                    continue
                text = base64.b64decode(b64).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
                for _s, _e, sent in split_sentences(text):
                    ns = normalize_sentence(sent)
                    if ns:
                        norm_exact.add(ns)
                    na = normalize_alnum(sent)
                    if na:
                        norm_fuzzy.add(na)
                for chunk in re.split(r"[\n.!?]+", text):
                    ns = normalize_sentence(chunk)
                    if ns:
                        norm_exact.add(ns)
    return norm_exact, norm_fuzzy


def _make_record(
    sentence: str,
    quote: str,
    span_type: SpanType,
    subject: Subject,
    assertion: Assertion,
    *,
    value_min: float | None = None,
    value_max: float | None = None,
    explicit_resolved: bool | None = None,
    quote_occurrence: int = 0,
) -> dict[str, Any]:
    # Locate requested occurrence of quote in sentence (case-insensitive fallback).
    pos = -1
    start_from = 0
    for _ in range(quote_occurrence + 1):
        pos = sentence.find(quote, start_from)
        if pos == -1:
            pos = sentence.lower().find(quote.lower(), start_from)
            if pos == -1:
                raise ValueError(f"Quote {quote!r} not found in sentence {sentence!r}")
        start_from = pos + 1
    actual_quote = sentence[pos : pos + len(quote)]
    s_start, s_end = pos, pos + len(actual_quote)

    clauses = _split_clauses(sentence, 0, 0)
    chosen = clauses[0]
    for ci in clauses:
        if ci.clause_start <= s_start and s_end <= ci.clause_end:
            chosen = ci
            break
    else:
        for ci in clauses:
            if s_start < ci.clause_end and ci.clause_start < s_end:
                chosen = ci
                break

    c_start, c_end = _locate_span(chosen.clause, actual_quote, s_start - chosen.clause_start)
    if explicit_resolved is None:
        exp_res = bool(span_type == "plaque_psoriasis" and _clause_is_explicitly_resolved(chosen.clause))
    else:
        exp_res = explicit_resolved

    is_zero_bsa = bool(
        span_type == "bsa_measurement" and value_max is not None and value_max == 0.0
    )
    return {
        "sentence": sentence,
        "clause": chosen.clause,
        "exact_quote": actual_quote,
        "criterion": _SPAN_TO_CRITERION[span_type],
        "span_type": span_type,
        "subject": subject,
        "assertion": assertion,
        "value_min": value_min,
        "value_max": value_max,
        "explicit_resolved": exp_res,
        "is_zero_bsa": is_zero_bsa,
        "span_start_in_clause": c_start,
        "span_end_in_clause": c_end,
        "span_start_in_sentence": s_start,
        "span_end_in_sentence": s_end,
        "clause_pos_in_sentence": chosen.clause_start,
    }


def _build_corpus(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str, str, str]] = set()

    def add(
        sentence: str,
        quote: str,
        span_type: SpanType,
        subject: Subject,
        assertion: Assertion,
        **kwargs: Any,
    ) -> None:
        ns = normalize_sentence(sentence)
        if ns in _HERO_FORBIDDEN:
            return
        key = (ns, quote.lower(), span_type, subject, assertion)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        rows.append(_make_record(sentence, quote, span_type, subject, assertion, **kwargs))

    def sample_templates(
        templates: list[str],
        count: int,
        span_type: SpanType,
        subject: Subject,
        assertion: Assertion,
        quote_fn: Any,
        ctx_fn: Any,
        **extra: Any,
    ) -> None:
        attempts = 0
        added = 0
        while added < count and attempts < count * 8:
            attempts += 1
            tpl = rng.choice(templates)
            ctx = ctx_fn()
            sent = tpl.format(**ctx)
            sent = sent[0].upper() + sent[1:]
            q = quote_fn(ctx, sent)
            if not q:
                continue
            before = len(rows)
            add(sent, q, span_type, subject, assertion, **extra)
            if len(rows) > before:
                added += 1

    # ------------------------------------------------------------------
    # 1. plaque_psoriasis
    # ------------------------------------------------------------------
    pp_aff_tpls = [
        "Registry intake records {term} involving {site} at this encounter.",
        "Cutaneous examination confirms {term} distributed over {site}.",
        "Patient presents today with flaring {term} on {site}.",
        "Skin inspection demonstrates well-demarcated {term} across {site}.",
        "Ongoing {term} remains evident on {site} during exam.",
        "Established diagnosis of {term} is actively symptomatic on {site}.",
        "Clinical summary shows {term} persisting over {site}.",
        "Vignette note confirms {term} with thick silvery scale on {site}.",
        "Patient exhibits worsening {term} affecting {site} today.",
        "Physical exam reveals {term} on {site} requiring systemic review.",
        "Dermatology entry documents {term} that has not resolved on {site}.",
        "Encounter confirms unresolved {term} over {site}.",
        "Patient continues to display {term} on {site}; lesions are not clear.",
        "Chart states {term} remains active and not clearly improved on {site}.",
        "Assessment lists confirmed {term} across {site} and trunk.",
        "Today's dermatologic review reveals {term} on {site}.",
        "Visible {term} observed across {site} with moderate erythema.",
        "Patient carries active {term} on {site} per current inspection.",
        "Intake summary: {term} is present on {site} today.",
        "Examined skin shows persistent {term} involving {site}.",
    ]
    sample_templates(
        pp_aff_tpls,
        210,
        "plaque_psoriasis",
        "patient",
        "affirmed",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_ACTIVE_TERMS), "site": rng.choice(_SITES)},
        explicit_resolved=False,
    )

    # Contrastive patient-affirmed with family/other in adjacent clause.
    pp_aff_contrast_tpls = [
        "Although {rel} deals with {alt}, patient exhibits active {term} on {site}.",
        "{rel} has {alt}; patient demonstrates confirmed {term} over {site}.",
        "Patient presents with active {term} on {site}; {rel} remains unaffected.",
        "{orel} recently had {alt}, whereas patient shows ongoing {term} on {site}.",
        "While {orel} manages {alt}, patient carries active {term} over {site}.",
        "Family history includes {alt}; on exam patient has {term} on {site}.",
    ]
    sample_templates(
        pp_aff_contrast_tpls,
        55,
        "plaque_psoriasis",
        "patient",
        "affirmed",
        lambda c, _s: c["term"],
        lambda: {
            "term": rng.choice(_PLAQUE_ACTIVE_TERMS),
            "site": rng.choice(_SITES),
            "rel": rng.choice(_FAMILY_RELS),
            "orel": rng.choice(_OTHER_RELS),
            "alt": rng.choice(_ALT_DX),
        },
        explicit_resolved=False,
    )

    # plaque_psoriasis: patient / negated (ruled out + direct negation + resolved)
    pp_neg_ro_tpls = [
        "{term} was ruled out following punch biopsy showing {alt}.",
        "{term} was excluded after dermatology pathology confirmed {alt}.",
        "{term} has been ruled out on clinical and histologic review.",
        "{term} is ruled out; eruption represents {alt}.",
        "{term} was definitively ruled out by the consulting dermatologist.",
        "{term} was formally excluded prior to registry screening.",
        "{term} was reliably ruled out based on biopsy of {site}.",
        "Pathology review: {term} was ruled out in favor of {alt}.",
        "{term} was clearly excluded during today's cutaneous exam.",
        "{term} was refuted and reclassified as {alt}.",
        "{term} was ruled out on skin evaluation.",
        "{term} has been excluded clinically.",
        "Psoriasis vulgaris was ruled out after {alt} was identified.",
        "Psoriatic plaques were ruled out on close inspection of {site}.",
        "Chronic plaque psoriasis was ruled out at specialist review.",
    ]
    sample_templates(
        pp_neg_ro_tpls,
        105,
        "plaque_psoriasis",
        "patient",
        "negated",
        lambda c, s: (
            "Psoriasis vulgaris"
            if s.startswith("Psoriasis vulgaris was ruled")
            else (
                "Psoriatic plaques"
                if s.startswith("Psoriatic plaques were ruled")
                else ("Chronic plaque psoriasis" if s.startswith("Chronic plaque psoriasis was") else c["term"])
            )
        ),
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "site": rng.choice(_SITES), "alt": rng.choice(_ALT_DX)},
        explicit_resolved=False,
    )

    pp_neg_direct_tpls = [
        "Patient denies any {term} on {site} or elsewhere.",
        "Skin exam shows no evidence of {term} across {site}.",
        "There are no active {term} visible on inspection today.",
        "Patient does not have {term}; findings match {alt}.",
        "Evaluation is negative for {term} across all body sites.",
        "Full-body check is free of {term} and scaly lesions.",
        "Cutaneous review notes absence of {term} over {site}.",
        "Patient presents without {term}; rash reflects {alt}.",
        "No signs of {term} were detected on {site}.",
        "No {term} present on today's dermatologic assessment.",
        "Patient never had {term} according to biopsy records.",
        "Exam confirms patient lacks {term} over {site}.",
    ]
    sample_templates(
        pp_neg_direct_tpls,
        95,
        "plaque_psoriasis",
        "patient",
        "negated",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "site": rng.choice(_SITES), "alt": rng.choice(_ALT_DX)},
        explicit_resolved=False,
    )

    pp_neg_res_tpls = [
        "{term} has resolved completely following prior phototherapy.",
        "Previously noted {term} is now completely resolved with clear skin.",
        "{term} remains in complete remission with no residual plaques.",
        "{term} is in full remission at this follow-up review.",
        "Patient's {term} cleared completely earlier this year.",
        "{term} achieved total clearance on examination today.",
        "Complete resolution of {term} is documented on {site}.",
        "{term} is fully cleared; no residual disease remains.",
        "Prior {term} has cleared with intact skin over {site}.",
        "Follow-up confirms {term} is resolved and skin remains clear.",
        "Psoriasis vulgaris is resolved; skin appears completely clear today.",
        "Chronic plaque psoriasis is resolved; skin clear on exam.",
        "{term} shows complete skin clearance with zero active lesions.",
    ]
    sample_templates(
        pp_neg_res_tpls,
        95,
        "plaque_psoriasis",
        "patient",
        "negated",
        lambda c, s: (
            "Psoriasis vulgaris"
            if s.startswith("Psoriasis vulgaris is resolved")
            else ("Chronic plaque psoriasis" if s.startswith("Chronic plaque psoriasis is resolved") else c["term"])
        ),
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "site": rng.choice(_SITES)},
        explicit_resolved=True,
    )
    # Standalone skin-clear spans (in psoriasis context).
    clear_tpls = [
        "Follow-up for prior psoriasis: {clr} across {site} today.",
        "At psoriasis review, {clr} with no remaining scale.",
        "Dermatology note regarding psoriasis states {clr} on exam.",
        "Since stopping therapy for psoriasis, {clr} everywhere.",
    ]
    sample_templates(
        clear_tpls,
        30,
        "plaque_psoriasis",
        "patient",
        "negated",
        lambda c, _s: c["clr"],
        lambda: {
            "clr": rng.choice(["skin is completely clear", "skin remains clear", "skin clear", "complete skin clearance", "complete remission"]),
            "site": rng.choice(_SITES),
        },
        explicit_resolved=True,
    )

    # plaque_psoriasis: patient / uncertain (double-negation + standard uncertainty)
    pp_unc_dn_tpls = [
        "{term} cannot be ruled out without a confirmatory skin biopsy.",
        "{term} can not be ruled out at this clinical visit.",
        "{term} could not be ruled out based on visual inspection alone.",
        "{term} cannot be excluded pending dermatopathology results.",
        "{term} could not be excluded during today's screening.",
        "Clinician cannot rule out {term} over {site}.",
        "Reviewer is unable to rule out {term} versus {alt}.",
        "Evaluator is unable to exclude {term} at this time.",
        "{term} has not been ruled out on current records.",
        "{term} has not been excluded yet; awaiting biopsy.",
        "{term} is not definitively ruled out given overlapping features.",
        "{term} cannot definitively be excluded from the differential.",
        "{term} remains difficult to rule out clinically.",
        "{term} cannot be ruled out based on {site} morphology.",
        "Psoriasis vulgaris cannot be ruled out at follow-up.",
        "Psoriatic plaques cannot be excluded without histology.",
        "Chronic plaque psoriasis cannot be ruled out pending review.",
    ]
    sample_templates(
        pp_unc_dn_tpls,
        125,
        "plaque_psoriasis",
        "patient",
        "uncertain",
        lambda c, s: (
            "Psoriasis vulgaris"
            if s.startswith("Psoriasis vulgaris cannot")
            else (
                "Psoriatic plaques"
                if s.startswith("Psoriatic plaques cannot")
                else ("Chronic plaque psoriasis" if s.startswith("Chronic plaque psoriasis cannot") else c["term"])
            )
        ),
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "site": rng.choice(_SITES), "alt": rng.choice(_ALT_DX)},
        explicit_resolved=False,
    )

    pp_unc_std_tpls = [
        "Possible {term} noted on {site}; biopsy pending.",
        "Lesions on {site} may represent {term} rather than {alt}.",
        "Differential diagnosis includes {term} and {alt}.",
        "Eruption might be {term}; clinical picture remains equivocal.",
        "Suspected {term} over {site}, though diagnosis is unconfirmed.",
        "Questionable {term} vs. {alt} on today's skin check.",
        "Uncertain whether rash on {site} reflects {term}.",
        "Unclear if {term} is present; r/o {alt}.",
        "Exam notes {term} versus {alt}, to be determined.",
        "Probable {term} on {site}, pending confirmatory histology.",
        "Borderline features suggestive of {term} over {site}.",
        "Concerning for {term} on {site}; cannot confirm without biopsy.",
        "Rule out {term} at next dermatology appointment.",
        "Working diagnosis: {term} vs {alt} on {site}.",
        "Tentative impression of {term} remains unverified.",
        "Possibly {term} involving {site}, indeterminate findings.",
        "On the differential: {term} on {site}.",
        "Provisional label of {term}; clinician is unsure.",
    ]
    sample_templates(
        pp_unc_std_tpls,
        125,
        "plaque_psoriasis",
        "patient",
        "uncertain",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "site": rng.choice(_SITES), "alt": rng.choice(_ALT_DX)},
        explicit_resolved=False,
    )

    # plaque_psoriasis: patient / historical (bare history without current assessment)
    pp_hist_tpls = [
        "Past medical history includes {term} diagnosed in {yr}.",
        "Chart lists a remote history of {term} from {yr}.",
        "Hx of {term} documented {ago}; no skin exam entered today.",
        "Patient previously carried a diagnosis of {term} in {yr}.",
        "History of {term} noted in prior primary care summary.",
        "Patient formerly experienced {term} during {yr}.",
        "Previously documented {term} on {site} in {mon} {yr}.",
        "Longstanding history of {term} without current status described.",
        "Patient used to have {term} {ago}.",
        "Earlier record from {yr} cited a history of {term}.",
        "PMH notable for {term} recorded {ago}.",
        "Prior {term} mentioned from {yr}; current lesion status omitted.",
        "Historically diagnosed with {term} in {yr}.",
        "Previously noted {term} {ago} per referral summary.",
    ]
    sample_templates(
        pp_hist_tpls,
        160,
        "plaque_psoriasis",
        "patient",
        "historical",
        lambda c, _s: c["term"],
        lambda: {
            "term": rng.choice(_PLAQUE_TERMS),
            "site": rng.choice(_SITES),
            "yr": rng.choice(_YEARS),
            "mon": rng.choice(_MONTHS),
            "ago": rng.choice(_TIME_AGO),
        },
        explicit_resolved=False,
    )

    # plaque_psoriasis: family
    pp_fam_aff_tpls = [
        "Family history: {rel} lives with {term}.",
        "Patient's {rel} carries a diagnosis of {term}.",
        "FHx positive for {term} affecting patient's {rel}.",
        "Patient reports {rel} has active {term}.",
        "Family history is notable for {term} in the {rel}.",
        "{rel} was diagnosed with {term} and follows with dermatology.",
        "Per intake, {rel} currently manages {term}.",
        "Familial predisposition noted: {rel} exhibits {term}.",
        "Patient mentions {rel} develops {term} each winter.",
        "Family hx documents {term} in patient's {rel}.",
        "Maternal family history includes {term}.",
        "Paternal family history is positive for {term}.",
        "{term} runs in the family through the {rel}.",
    ]
    sample_templates(
        pp_fam_aff_tpls,
        145,
        "plaque_psoriasis",
        "family",
        "affirmed",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "rel": rng.choice(_FAMILY_RELS)},
        explicit_resolved=False,
    )
    pp_fam_neg_tpls = [
        "Family history is negative for {term}.",
        "Patient's {rel} has no history of {term}.",
        "Patient denies any family history of {term}.",
        "FHx negative for {term} or other inflammatory dermatoses.",
        "No {term} reported in patient's {rel}.",
        "Family history: {rel} does not have {term}.",
    ]
    sample_templates(
        pp_fam_neg_tpls,
        55,
        "plaque_psoriasis",
        "family",
        "negated",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "rel": rng.choice(_FAMILY_RELS)},
        explicit_resolved=False,
    )
    pp_fam_hist_tpls = [
        "Patient's {rel} had a remote history of {term} in {yr}.",
        "Family history records prior {term} in {rel} {ago}.",
        "Deceased {rel} previously experienced {term}.",
    ]
    sample_templates(
        pp_fam_hist_tpls,
        40,
        "plaque_psoriasis",
        "family",
        "historical",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "rel": rng.choice(_FAMILY_RELS), "yr": rng.choice(_YEARS), "ago": rng.choice(_TIME_AGO)},
        explicit_resolved=False,
    )
    pp_fam_unc_tpls = [
        "Patient is uncertain whether {rel} has {term}.",
        "Possible {term} in patient's {rel}, unconfirmed.",
        "Family history: unclear if {rel} was diagnosed with {term}.",
    ]
    sample_templates(
        pp_fam_unc_tpls,
        25,
        "plaque_psoriasis",
        "family",
        "uncertain",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "rel": rng.choice(_FAMILY_RELS)},
        explicit_resolved=False,
    )

    # plaque_psoriasis: other
    pp_oth_aff_tpls = [
        "Social history: {orel} carries a diagnosis of {term}.",
        "Patient's {orel} has {term} treated with topicals.",
        "Patient reports {orel} recently developed {term}.",
        "{orel} lives with active {term}.",
        "Per patient, {orel} manages chronic {term}.",
        "Patient's {orel} exhibits {term} on the elbows.",
        "Social hx notes {orel} was diagnosed with {term}.",
        "Patient mentions a {orel} who has {term}.",
    ]
    sample_templates(
        pp_oth_aff_tpls,
        125,
        "plaque_psoriasis",
        "other",
        "affirmed",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "orel": rng.choice(_OTHER_RELS)},
        explicit_resolved=False,
    )
    pp_oth_neg_tpls = [
        "Patient's {orel} does not have {term}.",
        "Social history: {orel} is free of {term}.",
        "{orel} has no evidence of {term}.",
    ]
    sample_templates(
        pp_oth_neg_tpls,
        30,
        "plaque_psoriasis",
        "other",
        "negated",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "orel": rng.choice(_OTHER_RELS)},
        explicit_resolved=False,
    )
    pp_oth_hist_tpls = [
        "Patient's former {orel} previously had {term} in {yr}.",
        "Social history notes {orel} had {term} {ago}.",
    ]
    sample_templates(
        pp_oth_hist_tpls,
        25,
        "plaque_psoriasis",
        "other",
        "historical",
        lambda c, _s: c["term"],
        lambda: {"term": rng.choice(_PLAQUE_TERMS), "orel": rng.choice(_OTHER_RELS), "yr": rng.choice(_YEARS), "ago": rng.choice(_TIME_AGO)},
        explicit_resolved=False,
    )

    # ------------------------------------------------------------------
    # 2. bsa_measurement
    # ------------------------------------------------------------------
    bsa_aff_tpls = [
        "Current skin check records {span} across trunk and limbs.",
        "Today's examination estimates {span}.",
        "Measured {span} during the intake visit.",
        "Physical exam documents {span} involving {site}.",
        "Severity index entry: {span} at this encounter.",
        "At present, {span} is observed on cutaneous exam.",
        "Dermatology note lists {span} today.",
        "Body inspection confirms {span} overall.",
        "Registry abstract records {span}.",
        "Affected area calculation yields {span}.",
        "Active skin involvement corresponds to {span}.",
        "Current severity remains at {span}.",
    ]
    for _ in range(220):
        is_rng = rng.random() < 0.35
        if is_rng:
            v1_s, v2_s, rtxt = rng.choice(_BSA_RANGES)
            v1, v2 = float(v1_s), float(v2_s)
            span = rng.choice([
                f"BSA {rtxt}",
                f"BSA of {rtxt}",
                f"body surface area {rtxt}",
                f"affected BSA {rtxt}",
                f"involved surface area of {rtxt}",
                f"BSA estimated at {rtxt}",
                f"BSA is {rtxt}",
            ])
        else:
            v_s = rng.choice(_BSA_SCALARS)
            v1 = v2 = float(v_s)
            span = rng.choice([
                f"BSA {v_s}%",
                f"BSA: {v_s}%",
                f"BSA is {v_s}%",
                f"BSA of {v_s}%",
                f"body surface area {v_s}%",
                f"affected BSA is {v_s}%",
                f"BSA approx. {v_s} percent",
                f"BSA ~{v_s}%",
                f"current BSA {v_s}%",
                f"{v_s}% BSA",
            ])
        sent = rng.choice(bsa_aff_tpls).format(span=span, site=rng.choice(_SITES))
        add(sent, span, "bsa_measurement", "patient", "affirmed", value_min=v1, value_max=v2)

    # Zero BSA (affirmed!)
    bsa_zero_tpls = [
        "Complete skin clearance documented; {span} at follow-up.",
        "Psoriasis vulgaris is fully resolved; skin clear, {span}.",
        "Examination confirms no residual scale and {span}.",
        "Current cutaneous check measures {span} overall.",
        "Today's dermatologic abstract records {span}.",
        "Resolved eruption with intact skin; {span}.",
        "Following remission, {span} is confirmed on exam.",
        "Skin remains completely clear; {span} today.",
    ]
    for _ in range(70):
        span = rng.choice(["BSA 0%", "BSA: 0%", "BSA is 0%", "body surface area 0%", "affected BSA 0%", "BSA 0.0%"])
        sent = rng.choice(bsa_zero_tpls).format(span=span)
        add(sent, span, "bsa_measurement", "patient", "affirmed", value_min=0.0, value_max=0.0)
        if "Psoriasis vulgaris" in sent:
            add(sent, "Psoriasis vulgaris", "plaque_psoriasis", "patient", "negated", explicit_resolved=True)

    # Paired historical vs current BSA in same sentence
    paired_bsa_tpls = [
        "Previously {s1}, today {s2}.",
        "At the prior visit {s1}; currently {s2}.",
        "Six months ago {s1}, now {s2}.",
        "In {yr} {s1}; on exam today {s2}.",
        "Baseline {s1}; at this visit {s2}.",
        "Earlier {s1}, whereas today {s2}.",
        "Last year {s1}; at present {s2}.",
    ]
    for _ in range(65):
        v1_s, v2_s = rng.sample(_BSA_SCALARS, 2)
        s1 = rng.choice([f"BSA was {v1_s}%", f"BSA measured {v1_s}%", f"BSA {v1_s}%"])
        s2 = rng.choice([f"BSA is {v2_s}%", f"BSA measures {v2_s}%", f"BSA {v2_s}%"])
        sent = rng.choice(paired_bsa_tpls).format(s1=s1, s2=s2, yr=rng.choice(_YEARS))
        add(sent, s1, "bsa_measurement", "patient", "historical", value_min=float(v1_s), value_max=float(v1_s))
        add(sent, s2, "bsa_measurement", "patient", "affirmed", value_min=float(v2_s), value_max=float(v2_s))

    # Change BSA sentences ("BSA decreased from X% to Y%")
    change_tpls = [
        "BSA decreased from {v1}% to {v2}% at this encounter.",
        "BSA improved from {v1}% last visit to {v2}% today.",
        "BSA rose from {v1}% to {v2}% over three months.",
        "BSA increased from {v1}% earlier to {v2}% currently.",
        "Body surface area dropped from {v1}% to {v2}%.",
    ]
    for _ in range(45):
        v1_s, v2_s = rng.sample(_BSA_SCALARS, 2)
        sent = rng.choice(change_tpls).format(v1=v1_s, v2=v2_s)
        add(sent, f"{v1_s}%", "bsa_measurement", "patient", "historical", value_min=float(v1_s), value_max=float(v1_s))
        add(sent, f"{v2_s}%", "bsa_measurement", "patient", "affirmed", value_min=float(v2_s), value_max=float(v2_s))

    # Standalone historical BSA
    bsa_hist_tpls = [
        "Previously documented {span} in {mon} {yr}.",
        "At the prior visit in {yr}, {span} was noted.",
        "Baseline {span} recorded {ago}.",
        "Earlier clinic note logged {span} before therapy.",
        "In {yr}, affected {span} was recorded.",
        "Historical chart excerpt lists {span} {ago}.",
        "Last year's consultation noted {span}.",
        "Prior {span} documented {ago}; omitted on exam today.",
    ]
    for _ in range(110):
        v_s = rng.choice(_BSA_SCALARS)
        span = rng.choice([f"BSA {v_s}%", f"BSA of {v_s}%", f"BSA was {v_s}%", f"body surface area {v_s}%"])
        sent = rng.choice(bsa_hist_tpls).format(span=span, yr=rng.choice(_YEARS), mon=rng.choice(_MONTHS), ago=rng.choice(_TIME_AGO))
        add(sent, span, "bsa_measurement", "patient", "historical", value_min=float(v_s), value_max=float(v_s))

    # Uncertain / negated / non-patient BSA
    bsa_unc_tpls = [
        "Uncertain estimate: possibly {span}, pending full-body exam.",
        "Clinician is unsure whether {span} accurately reflects involvement.",
        "Questionable {span}; measurement remains unclear.",
        "Suspected {span}, unconfirmed without complete inspection.",
        "Severity is unclear and may be {span}.",
    ]
    for _ in range(55):
        v_s = rng.choice(_BSA_SCALARS)
        span = rng.choice([f"BSA {v_s}%", f"BSA of {v_s}%", f"body surface area {v_s}%"])
        sent = rng.choice(bsa_unc_tpls).format(span=span)
        add(sent, span, "bsa_measurement", "patient", "uncertain", value_min=float(v_s), value_max=float(v_s))

    for _ in range(25):
        v_s = rng.choice(_BSA_SCALARS)
        span = f"BSA {v_s}%"
        sent = rng.choice([
            f"Patient does not have {span} involvement on exam.",
            f"No {span} skin coverage is present today.",
        ])
        add(sent, span, "bsa_measurement", "patient", "negated", value_min=float(v_s), value_max=float(v_s))

    for _ in range(25):
        v_s = rng.choice(_BSA_SCALARS)
        span = f"BSA {v_s}%"
        if rng.random() < 0.5:
            sent = f"Patient's {rng.choice(_FAMILY_RELS)} reportedly has {span}."
            add(sent, span, "bsa_measurement", "family", "affirmed", value_min=float(v_s), value_max=float(v_s))
        else:
            sent = f"Patient's {rng.choice(_OTHER_RELS)} reportedly has {span}."
            add(sent, span, "bsa_measurement", "other", "affirmed", value_min=float(v_s), value_max=float(v_s))

    # ------------------------------------------------------------------
    # 3. topical_failure
    # ------------------------------------------------------------------
    tf_phrases = [
        "failed {ag}",
        "inadequate response to {ag}",
        "refractory to {ag}",
        "unresponsive to {ag}",
        "insufficient relief from {ag}",
        "persisted despite {ag}",
        "progressed on {ag}",
        "did not respond to {ag}",
        "not responding to {ag}",
        "intolerant of {ag}",
        "breakthrough on {ag}",
        "poor response to {ag}",
        "no meaningful improvement with {ag}",
        "uncontrolled despite {ag}",
        "{ag} failed to control plaques",
        "{ag} proved ineffective",
        "{ag} provided inadequate relief",
    ]
    tf_aff_tpls = [
        "Disease status: patient currently {ph} despite adherence.",
        "Clinical note records {ph} over the past eight weeks.",
        "At this visit, plaques remain active after {ph}.",
        "Registry summary documents {ph} with ongoing scaling.",
        "Patient reports {ph} and seeks escalation.",
        "Treatment review confirms {ph}.",
    ]
    for _ in range(150):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = rng.choice(tf_phrases).format(ag=ag)
        sent = rng.choice(tf_aff_tpls).format(ph=ph)
        add(sent, ph, "topical_failure", "patient", "affirmed")

    tf_hist_tpls = [
        "Previously, patient {ph} in {yr}.",
        "Prior treatment history: {ph} {ago}.",
        "In {yr}, chart documented {ph} after a six-week trial.",
        "Patient has a past history of {ph}.",
        "Earlier regimen notes {ph} at {venue}.",
        "Historically, patient {ph}.",
    ]
    for _ in range(125):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = rng.choice(tf_phrases).format(ag=ag)
        sent = rng.choice(tf_hist_tpls).format(ph=ph, yr=rng.choice(_YEARS), ago=rng.choice(_TIME_AGO), venue=rng.choice(_OUTSIDE_VENUES))
        add(sent, ph, "topical_failure", "patient", "historical")

    for _ in range(28):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = f"failed {ag}"
        sent = rng.choice([
            f"Patient has not {ph} thus far.",
            f"Chart confirms patient never {ph}.",
            f"Reviewer notes patient has not previously {ph}.",
        ])
        add(sent, ph, "topical_failure", "patient", "negated")

    for _ in range(28):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = rng.choice([f"failed {ag}", f"inadequate response to {ag}"])
        sent = rng.choice([
            f"Unclear whether patient truly {ph}.",
            f"Possible {ph}, pending adherence verification.",
            f"Uncertain if patient {ph} due to short trial.",
        ])
        add(sent, ph, "topical_failure", "patient", "uncertain")

    for _ in range(20):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = f"failed {ag}"
        if rng.random() < 0.5:
            add(f"Patient's {rng.choice(_FAMILY_RELS)} previously {ph}.", ph, "topical_failure", "family", "historical")
        else:
            add(f"Patient's {rng.choice(_OTHER_RELS)} {ph}.", ph, "topical_failure", "other", "affirmed")

    # ------------------------------------------------------------------
    # 4. topical_controlled
    # ------------------------------------------------------------------
    tc_phrases = [
        "well-controlled on {ag}",
        "controlled on {ag}",
        "good response to {ag}",
        "cleared well with {ag}",
        "responding well to {ag}",
        "maintained on {ag}",
        "managed effectively with {ag}",
        "improved significantly on {ag}",
        "stable on {ag}",
        "adequately controlled with {ag}",
    ]
    tc_aff_tpls = [
        "Current skin disease is {ph} at this follow-up.",
        "Treatment summary shows plaques remain {ph}.",
        "Patient reports being {ph} with minimal itch.",
        "Assessment indicates psoriasis is {ph} today.",
        "Condition stays {ph} without need for systemic therapy.",
    ]
    for _ in range(115):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = rng.choice(tc_phrases).format(ag=ag)
        sent = rng.choice(tc_aff_tpls).format(ph=ph)
        add(sent, ph, "topical_controlled", "patient", "affirmed")

    tc_hist_tpls = [
        "Previously, disease was {ph} in {yr}.",
        "In {yr}, patient remained {ph} for several months.",
        "Historically, plaques were {ph} {ago}.",
    ]
    for _ in range(60):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = rng.choice(tc_phrases).format(ag=ag)
        sent = rng.choice(tc_hist_tpls).format(ph=ph, yr=rng.choice(_YEARS), ago=rng.choice(_TIME_AGO))
        add(sent, ph, "topical_controlled", "patient", "historical")

    for _ in range(25):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = f"controlled on {ag}"
        add(
            rng.choice([f"Patient is no longer {ph}.", f"Plaques are no longer {ph} today."]),
            ph,
            "topical_controlled",
            "patient",
            "negated",
        )

    for _ in range(20):
        ag = rng.choice(_TOPICAL_AGENTS)
        ph = f"well-controlled on {ag}"
        add(f"Unclear whether skin remains {ph}.", ph, "topical_controlled", "patient", "uncertain")

    # ------------------------------------------------------------------
    # 5. topical_naive (event subtype = naive -> affirmed/historical!)
    # ------------------------------------------------------------------
    tn_phrases = [
        "topical-naive",
        "topical naive",
        "never used {ag}",
        "no prior {ag}",
        "has not tried {ag}",
        "never tried {ag}",
        "without prior {ag}",
        "naive to {ag}",
        "denies prior {ag}",
    ]
    tn_aff_tpls = [
        "At presentation, patient is {ph}.",
        "Medication reconciliation confirms patient remains {ph}.",
        "Patient reports {ph} for cutaneous lesions.",
        "Intake summary states patient is strictly {ph}.",
        "Chart confirms {ph} at this encounter.",
        "Patient is {ph} and uses only bland emollients.",
    ]
    for _ in range(130):
        ag = rng.choice(["topical therapy", "topicals", "topical steroids", "topical corticosteroids", "clobetasol", "triamcinolone"])
        ph = rng.choice(tn_phrases).format(ag=ag)
        sent = rng.choice(tn_aff_tpls).format(ph=ph)
        add(sent, ph, "topical_naive", "patient", "affirmed")

    for _ in range(30):
        ag = rng.choice(["topical therapy", "topicals", "topical steroids"])
        ph = rng.choice(["topical-naive", f"never tried {ag}"])
        sent = f"Historically, patient remained {ph} until {rng.choice(_YEARS)}."
        add(sent, ph, "topical_naive", "patient", "historical")

    for _ in range(25):
        ph = rng.choice(["topical-naive", "topical naive"])
        sent = rng.choice([f"Patient is not {ph} given prior prescriptions.", f"No longer {ph} per pharmacy records."])
        add(sent, ph, "topical_naive", "patient", "negated")

    for _ in range(20):
        ph = rng.choice(["topical-naive", "topical naive"])
        add(f"Uncertain whether patient is truly {ph}.", ph, "topical_naive", "patient", "uncertain")

    # ------------------------------------------------------------------
    # 6. topical_mention
    # ------------------------------------------------------------------
    tm_aff_tpls = [
        "Medication list includes {ag} applied twice daily.",
        "Patient was prescribed {ag} for focal areas.",
        "Pharmacy refill record shows {ag} dispensed.",
        "Current regimen contains {ag} without response details.",
        "Using {ag} intermittently per patient report.",
        "Ordered {ag} as needed for plaque scaling.",
    ]
    for _ in range(95):
        ag = rng.choice(_TOPICAL_AGENTS)
        add(rng.choice(tm_aff_tpls).format(ag=ag), ag, "topical_mention", "patient", "affirmed")

    tm_hist_tpls = [
        "Previously prescribed {ag} in {yr}; outcome not recorded.",
        "Past medication list mentions {ag} {ago}.",
        "Earlier note cited {ag} without documented efficacy.",
    ]
    for _ in range(50):
        ag = rng.choice(_TOPICAL_AGENTS)
        add(
            rng.choice(tm_hist_tpls).format(ag=ag, yr=rng.choice(_YEARS), ago=rng.choice(_TIME_AGO)),
            ag,
            "topical_mention",
            "patient",
            "historical",
        )

    for _ in range(20):
        ag = rng.choice(_TOPICAL_AGENTS)
        add(f"Unclear whether patient ever applied {ag}.", ag, "topical_mention", "patient", "uncertain")

    # ------------------------------------------------------------------
    # 7. biologic_ever_use
    # ------------------------------------------------------------------
    be_neg_tpls = [
        "Patient is strictly biologic-naive per chart reconciliation.",
        "Completely biologic-naive with zero systemic exposure.",
        "Remains biologic-naive; insurance canceled the request and never filled it.",
        "Confirmed biologic-naive; authorization was cancelled before dispensing.",
        "Biologic naive at registry intake.",
        "Patient is biologic-naive across all outside records.",
        "Patient is naive to {ag}.",
        "Patient has never received {ag} per treatment log.",
        "Has never been treated with {ag} for any indication.",
        "No prior {ag} documented in the medical record.",
        "No history of {ag} exposure.",
        "Patient denies prior {ag}.",
        "Patient denied any previous {ag}.",
        "Without prior {ag} per intake review.",
        "Never tried {ag} or other injectable agents.",
        "Has not previously received {ag}.",
        "Prior authorization for {drug} was canceled and never dispensed.",
        "Order for {drug} was cancelled at the specialty pharmacy and never filled.",
        "Prescription for {drug} was denied by insurance and never started.",
        "Patient declined {drug}; medication was never initiated or picked up.",
        "{drug} request remained unfilled and was never dispensed.",
        "Never used {drug} at any clinic.",
        "No lifetime exposure to {ag}.",
    ]
    for _ in range(185):
        ag = rng.choice(_BIO_AGENTS)
        drug = rng.choice(_BIO_DRUGS)
        tpl = rng.choice(be_neg_tpls)
        sent = tpl.format(ag=ag, drug=drug)
        if "biologic-naive" in sent.lower():
            q = "biologic-naive"
        elif "biologic naive" in sent.lower():
            q = "Biologic naive"
        elif "{drug}" in tpl:
            q = drug
        else:
            # Match extractor-like ever-use phrase when present.
            m = re.search(
                r"(?:naive to|never received|never been treated with|no prior|no history of|"
                r"denies prior|denied any previous|without prior|never tried|has not previously received|"
                r"never used|no lifetime exposure to)\s+" + re.escape(ag),
                sent,
                re.IGNORECASE,
            )
            q = m.group(0) if m else ag
        add(sent, q, "biologic_ever_use", "patient", "negated")

    be_hist_tpls = [
        "Previously failed {drug} {samp} at {venue}.",
        "Failed prior {drug} {samp} from {venue}.",
        "Received prior {drug} {samp} at {venue}.",
        "Given {samp} of {drug} from {venue} in {yr}.",
        "Tried {drug} {samp} {ago} without lasting benefit.",
        "Failed prior {ag} therapy in {yr}.",
        "Previously treated with {ag} for four months.",
        "History of {ag} discontinued in {yr}.",
        "Past use of {ag} documented {ago}.",
        "Prior {ag} exposure at {venue} in {yr}.",
        "Previously on {drug} before transferring care.",
        "Exposed to {ag} during an earlier regimen.",
        "Discontinued {drug} {ago} due to loss of efficacy.",
        "Stopped {drug} in {yr} after inadequate clearance.",
        "Completed a prior trial of {drug} {ago}.",
        "Past exposure to {drug} injections at {venue}.",
        "Failed previous {drug} from {venue}.",
        "Patient was injected with {drug} {samp} in {yr}.",
        "Not currently on biologics; previously received {drug} in {yr}.",
        "Currently off biologic therapy, though failed prior {drug} {ago}.",
    ]
    for _ in range(185):
        ag = rng.choice(_BIO_AGENTS)
        drug = rng.choice(_BIO_DRUGS)
        samp = rng.choice(_SAMPLE_NOUNS)
        tpl = rng.choice(be_hist_tpls)
        sent = tpl.format(
            ag=ag,
            drug=drug,
            samp=samp,
            venue=rng.choice(_OUTSIDE_VENUES),
            yr=rng.choice(_YEARS),
            ago=rng.choice(_TIME_AGO),
        )
        m = re.search(
            r"(?:previously failed|failed prior|failed previous|received prior|previously received|"
            r"previously treated with|history of|past use of|prior|previously on|exposed to|"
            r"discontinued|stopped|tried|past exposure to|given|injected with)\s+"
            + re.escape(drug if "{drug}" in tpl else ag)
            + (r"(?:\s+" + re.escape(samp) + r")?" if "{samp}" in tpl else ""),
            sent,
            re.IGNORECASE,
        )
        q = m.group(0) if m else (drug if "{drug}" in tpl else ag)
        add(sent, q, "biologic_ever_use", "patient", "historical")

    be_aff_tpls = [
        "Patient receives {drug} injections every eight weeks.",
        "Active regimen includes {drug} monotherapy.",
        "Patient is on {drug} for moderate psoriasis.",
        "Treated with {ag} per specialty note.",
        "Takes {drug} subcutaneously at home.",
        "Initiated {drug} today for extensive plaques.",
        "Uses {drug} as systemic management.",
    ]
    for _ in range(75):
        ag = rng.choice(_BIO_AGENTS)
        drug = rng.choice(_BIO_DRUGS)
        tpl = rng.choice(be_aff_tpls)
        sent = tpl.format(ag=ag, drug=drug)
        q = drug if "{drug}" in tpl else ag
        add(sent, q, "biologic_ever_use", "patient", "affirmed")

    be_unc_tpls = [
        "Uncertain whether patient ever received {ag}.",
        "Unclear if patient previously used {ag}.",
        "Patient may have received {drug} {ago}.",
        "Possibly exposed to {drug} at {venue}.",
        "Prior {ag} exposure cannot be ruled out due to incomplete records.",
        "Unsure whether patient was given {drug} {samp}.",
        "Possible prior {ag} trial, unconfirmed by outside office.",
        "Patient cannot recall whether he ever received {ag}.",
        "Patient does not recall if she took {drug} {ago}.",
        "Not known whether patient was previously treated with {ag}.",
        "Unknown if {drug} was ever administered.",
        "Questionable history of {drug} use {ago}.",
    ]
    for _ in range(80):
        ag = rng.choice(_BIO_AGENTS)
        drug = rng.choice(_BIO_DRUGS)
        samp = rng.choice(_SAMPLE_NOUNS)
        tpl = rng.choice(be_unc_tpls)
        sent = tpl.format(ag=ag, drug=drug, samp=samp, venue=rng.choice(_OUTSIDE_VENUES), ago=rng.choice(_TIME_AGO))
        q = drug if "{drug}" in tpl else ag
        add(sent, q, "biologic_ever_use", "patient", "uncertain")

    # ------------------------------------------------------------------
    # 8. biologic_current_use
    # ------------------------------------------------------------------
    bc_neg_phrases = [
        "not currently on {ag}",
        "not presently taking {ag}",
        "not actively receiving {ag}",
        "currently off {ag}",
        "presently off {ag}",
        "currently not on {ag}",
        "currently not receiving {ag}",
        "no current {ag}",
        "no ongoing {ag}",
        "no active therapy with {ag}",
        "no longer currently receiving {ag}",
        "not on {ag} currently",
    ]
    bc_neg_tpls = [
        "Medication review confirms patient is {ph}.",
        "At this visit, patient is {ph}.",
        "Intake summary notes {ph} today.",
        "Patient is {ph} per current medication list.",
        "Currently, {ph}; prior exposure evaluated separately.",
        "Patient is {ph}; previously received {drug} in {yr}.",
        "Although patient tried {drug} {ago}, patient is {ph}.",
        "Patient is {ph}, with history of {drug} in {yr}.",
    ]
    for _ in range(135):
        ag = rng.choice(["biologics", "biologic therapy", "any biologic therapy", "systemic biologic therapy", "biologic agents", rng.choice(_BIO_DRUGS)])
        ph = rng.choice(bc_neg_phrases).format(ag=ag)
        sent = rng.choice(bc_neg_tpls).format(ph=ph, drug=rng.choice(_BIO_DRUGS), yr=rng.choice(_YEARS), ago=rng.choice(_TIME_AGO))
        add(sent, ph, "biologic_current_use", "patient", "negated")

    bc_aff_phrases = [
        "currently on {ag}",
        "currently receiving {ag}",
        "actively receiving {ag}",
        "presently on {ag}",
        "presently taking {ag}",
        "on ongoing {ag}",
        "active therapy with {ag}",
        "continues active {ag}",
        "remains on {ag}",
        "currently maintained on {ag}",
    ]
    bc_aff_tpls = [
        "Patient is {ph} at today's evaluation.",
        "Current medication profile shows patient {ph}.",
        "Registry note confirms patient is {ph}.",
        "At this encounter, patient is {ph} without interruption.",
        "Summary documents patient {ph}.",
    ]
    for _ in range(110):
        ag = rng.choice(["biologic therapy", "systemic biologic therapy", rng.choice(_BIO_DRUGS), rng.choice(_BIO_DRUGS)])
        ph = rng.choice(bc_aff_phrases).format(ag=ag)
        sent = rng.choice(bc_aff_tpls).format(ph=ph)
        add(sent, ph, "biologic_current_use", "patient", "affirmed")

    for _ in range(25):
        ag = rng.choice(["biologic therapy", rng.choice(_BIO_DRUGS)])
        ph = rng.choice([f"currently on {ag}", f"actively receiving {ag}"])
        add(
            rng.choice([f"Unclear whether patient is {ph}.", f"Uncertain if patient is {ph}."]),
            ph,
            "biologic_current_use",
            "patient",
            "uncertain",
        )

    for _ in range(20):
        drug = rng.choice(_BIO_DRUGS)
        ph = f"on ongoing {drug}"
        add(f"Previously in {rng.choice(_YEARS)}, patient was {ph} before stopping.", ph, "biologic_current_use", "patient", "historical")

    # Family / other biologic mentions
    for _ in range(30):
        drug = rng.choice(_BIO_DRUGS)
        if rng.random() < 0.5:
            rel = rng.choice(_FAMILY_RELS)
            if rng.random() < 0.5:
                add(f"Patient's {rel} is currently on {drug} for arthritis.", f"currently on {drug}", "biologic_current_use", "family", "affirmed")
            else:
                add(f"Patient's {rel} previously received {drug} in {rng.choice(_YEARS)}.", f"received {drug}", "biologic_ever_use", "family", "historical")
        else:
            orel = rng.choice(_OTHER_RELS)
            if rng.random() < 0.5:
                add(f"Patient's {orel} is currently on {drug}.", f"currently on {drug}", "biologic_current_use", "other", "affirmed")
            else:
                add(f"Patient's {orel} previously failed {drug}.", f"failed {drug}", "biologic_ever_use", "other", "historical")

    # Deterministic shuffle and ID assignment.
    rng.shuffle(rows)
    for idx, row in enumerate(rows, start=1):
        row["id"] = f"TRN-{idx:04d}"
    return rows


def check_zero_overlap(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Assert zero verbatim normalized sentence overlap with dev_60 and holdout_20."""
    dev_exact, dev_fuzzy = _extract_bundle_sentences(DEV_DIR)
    hold_exact, hold_fuzzy = _extract_bundle_sentences(HOLDOUT_DIR)

    def _simple_split(text: str) -> set[str]:
        return {
            re.sub(r"\s+", " ", p.strip()).lower()
            for p in re.split(r"\n+|(?<=[.!?])\s+", text)
            if p.strip()
        }

    dev_hits = 0
    hold_hits = 0
    for r in rows:
        ns = normalize_sentence(r["sentence"])
        na = normalize_alnum(r["sentence"])
        if ns in dev_exact or (len(na) >= 15 and na in dev_fuzzy):
            dev_hits += 1
        elif any(normalize_sentence(p) in dev_exact for p in _simple_split(r["sentence"])):
            dev_hits += 1
        if ns in hold_exact or (len(na) >= 15 and na in hold_fuzzy):
            hold_hits += 1
        elif any(normalize_sentence(p) in hold_exact for p in _simple_split(r["sentence"])):
            hold_hits += 1

    if dev_hits > 0 or hold_hits > 0:
        raise RuntimeError(
            f"Sentence overlap detected with evaluation splits: dev_hits={dev_hits}, holdout_hits={hold_hits}"
        )
    return {
        "dev_sentences_checked": len(dev_exact),
        "holdout_sentences_checked": len(hold_exact),
        "dev_overlap": dev_hits,
        "holdout_overlap": hold_hits,
    }


def main() -> None:
    rng = random.Random(SEED)
    rows = _build_corpus(rng)
    overlap_info = check_zero_overlap(rows)

    # Write JSONL artifact.
    TRAIN_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAIN_JSONL_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    y_subj = np.array([r["subject"] for r in rows])
    y_assert = np.array([r["assertion"] for r in rows])
    strat_key = np.array([f"{r['subject']}__{r['assertion']}" for r in rows])

    # Tune C strictly via 5-fold StratifiedKFold CV on the training corpus (NEVER on holdout_20).
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_c_subj = 2.0
    best_c_assert = 2.0
    best_f1_subj = -1.0
    best_f1_assert = -1.0
    c_grid = [0.5, 1.0, 2.0, 4.0]

    # Pre-split CV indices (group ultra-rare strata into assertion if count < 5).
    strata_counts = Counter(strat_key)
    safe_strata = np.array(
        [k if strata_counts[k] >= 5 else f"rare__{r['assertion']}" for k, r in zip(strat_key, rows)]
    )
    splits = list(skf.split(rows, safe_strata))

    # Fit shared features per fold once, then evaluate C values cleanly (no leakage across folds).
    fold_mats: list[tuple[Any, Any, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in splits:
        fu = build_feature_union()
        X_tr = fu.fit_transform([rows[i] for i in tr_idx])
        X_va = fu.transform([rows[i] for i in va_idx])
        fold_mats.append((X_tr, X_va, tr_idx, va_idx))

    for c_val in c_grid:
        s_f1s: list[float] = []
        a_f1s: list[float] = []
        for X_tr, X_va, tr_idx, va_idx in fold_mats:
            sc = build_head_classifier(c_val)
            sc.fit(X_tr, y_subj[tr_idx])
            s_pred = sc.predict(X_va)
            s_f1s.append(float(f1_score(y_subj[va_idx], s_pred, average="macro")))

            ac = build_head_classifier(c_val)
            ac.fit(X_tr, y_assert[tr_idx])
            a_pred = ac.predict(X_va)
            a_f1s.append(float(f1_score(y_assert[va_idx], a_pred, average="macro")))
        ms = float(np.mean(s_f1s))
        ma = float(np.mean(a_f1s))
        if ms > best_f1_subj:
            best_f1_subj = ms
            best_c_subj = c_val
        if ma > best_f1_assert:
            best_f1_assert = ma
            best_c_assert = c_val

    # Fit final model on full Template Family C corpus.
    features = build_feature_union()
    X_all = features.fit_transform(rows)

    subject_clf = build_head_classifier(best_c_subj)
    subject_clf.fit(X_all, y_subj)

    assertion_clf = build_head_classifier(best_c_assert)
    assertion_clf.fit(X_all, y_assert)

    train_subj_acc = float(accuracy_score(y_subj, subject_clf.predict(X_all)))
    train_assert_acc = float(accuracy_score(y_assert, assertion_clf.predict(X_all)))

    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_version": MODEL_VERSION,
        "dataset_version": DATASET_VERSION,
        "features": features,
        "subject_clf": subject_clf,
        "assertion_clf": assertion_clf,
    }
    joblib.dump(bundle, DEFAULT_MODEL_PATH, compress=3)

    meta = {
        "model_version": MODEL_VERSION,
        "dataset_version": DATASET_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "num_examples": len(rows),
        "num_features": int(X_all.shape[1]),
        "best_c_subject": best_c_subj,
        "best_c_assertion": best_c_assert,
        "cv5_subject_macro_f1": round(best_f1_subj, 4),
        "cv5_assertion_macro_f1": round(best_f1_assert, 4),
        "train_subject_accuracy": round(train_subj_acc, 4),
        "train_assertion_accuracy": round(train_assert_acc, 4),
        "span_type_counts": dict(sorted(Counter(r["span_type"] for r in rows).items())),
        "subject_counts": dict(sorted(Counter(r["subject"] for r in rows).items())),
        "assertion_counts": dict(sorted(Counter(r["assertion"] for r in rows).items())),
        "overlap_check": overlap_info,
        "artifact_path": str(DEFAULT_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()),
        "train_corpus_path": str(TRAIN_JSONL_PATH.relative_to(PROJECT_ROOT).as_posix()),
    }
    DEFAULT_META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"Trained {MODEL_VERSION} on {len(rows)} clauses ({X_all.shape[1]} features). "
        f"CV5 macro-F1: subject={best_f1_subj:.4f} (C={best_c_subj}), "
        f"assertion={best_f1_assert:.4f} (C={best_c_assert}). "
        f"Overlap: dev={overlap_info['dev_overlap']}, holdout={overlap_info['holdout_overlap']}."
    )
    print(f"Saved: {DEFAULT_MODEL_PATH}")
    print(f"Saved: {DEFAULT_META_PATH}")


if __name__ == "__main__":
    main()
