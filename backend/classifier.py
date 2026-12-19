"""Stage 2: Swappable context classifier (subject + assertion) for Cohort Lens.

All custom scikit-learn Transformer classes live in this importable module so
joblib artifacts unpickle cleanly from any entry point (never from `__main__`).
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from backend.schemas import (
    MODEL_VERSION,
    Assertion,
    CandidateSpan,
    CriterionKey,
    SpanType,
    Subject,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "context_classifier_v0.5.0.joblib"
DEFAULT_META_PATH = ARTIFACTS_DIR / "context_classifier_v0.5.0.meta.json"

SPAN_TYPES: tuple[SpanType, ...] = (
    "plaque_psoriasis",
    "bsa_measurement",
    "topical_failure",
    "topical_controlled",
    "topical_naive",
    "topical_mention",
    "biologic_ever_use",
    "biologic_current_use",
)
CRITERIA: tuple[CriterionKey, ...] = (
    "active_plaque_psoriasis",
    "current_bsa",
    "prior_topical_failure",
    "no_prior_biologic",
)
SUBJECT_CLASSES: tuple[Subject, ...] = ("patient", "family", "other")
ASSERTION_CLASSES: tuple[Assertion, ...] = ("affirmed", "negated", "historical", "uncertain")

_SPAN_TYPE_IDX = {st: i for i, st in enumerate(SPAN_TYPES)}
_CRITERION_IDX = {cr: i for i, cr in enumerate(CRITERIA)}

_TOKEN_RE = re.compile(r"\S+")


def _compile_terms(terms: tuple[str, ...]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    parts: list[str] = []
    for t in ordered:
        # Allow regex fragments already containing metacharacters; otherwise escape.
        if t.startswith("rx:"):
            parts.append(t[3:])
        else:
            escaped = re.escape(t)
            prefix = r"\b" if t[0].isalnum() else ""
            suffix = r"\b" if t[-1].isalnum() else ""
            parts.append(f"{prefix}{escaped}{suffix}")
    return re.compile("(?:" + "|".join(parts) + ")", re.IGNORECASE)


_DOUBLE_NEG_UNCERTAIN_RE = _compile_terms(
    (
        "cannot be ruled out",
        "can not be ruled out",
        "could not be ruled out",
        "cannot definitively be ruled out",
        "cannot be definitively ruled out",
        "cannot rule out",
        "can not rule out",
        "could not rule out",
        "cannot be excluded",
        "can not be excluded",
        "could not be excluded",
        "cannot be definitively excluded",
        "cannot exclude",
        "can not exclude",
        "could not exclude",
        "cannot definitively exclude",
        "unable to rule out",
        "unable to exclude",
        "not yet ruled out",
        "not definitively ruled out",
        "not definitively excluded",
        "not reliably excluded",
        "not ruled out",
        "not excluded",
        "never ruled out",
        "never excluded",
        "hard to rule out",
        "difficult to rule out",
        "hard to exclude",
        "difficult to exclude",
        "impossible to rule out",
        "impossible to exclude",
        "remains to be excluded",
        "remains to be ruled out",
        "has not been ruled out",
        "has not been excluded",
    )
)

# Phrases containing "not"/"no" that represent treatment failure, persistence, or uncertainty
# rather than negation of a disease/exposure span.
_NEG_SUPPRESS_RE = _compile_terms(
    (
        "not responding",
        "did not respond",
        "has not responded",
        "have not responded",
        "did not improve",
        "did not help",
        "did not work",
        "did not clear",
        "did not control",
        "no response",
        "no meaningful response",
        "no significant response",
        "no adequate response",
        "no improvement",
        "no meaningful improvement",
        "no significant improvement",
        "no relief",
        "no meaningful relief",
        "no control",
        "not controlled",
        "not well-controlled",
        "not well controlled",
        "not effective",
        "not helpful",
        "not resolved",
        "not clear",
        "not cleared",
        "not clearly",
        "not confirmed",
        "not certain",
        "not sure",
        "not verified",
        "not documented",
        "not recorded",
        "not mentioned",
        "not only",
        "cannot confirm",
        "unable to confirm",
        "cannot recall",
        "unable to recall",
        "does not recall",
        "did not recall",
        "not known whether",
        "unknown whether",
        "unknown if",
        "no residual",
    )
)

_RULED_OUT_NEG_RE = _compile_terms(
    (
        r"rx:\b(?:was|were|is|are|has\s+been|have\s+been|had\s+been|previously|definitively|formally|clinically|reliably|clearly|conclusively|firmly)\s+(?:ruled\s+out|excluded)\b",
    )
)

_UNCERTAIN_RE = _compile_terms(
    (
        "possible",
        "possibly",
        "probable",
        "probably",
        "suspected",
        "suspect",
        "suspicious",
        "questionable",
        "uncertain",
        "unclear",
        "equivocal",
        "differential includes",
        "on the differential",
        "differential diagnosis",
        "differential",
        "may represent",
        "might represent",
        "could represent",
        "may be",
        "might be",
        "could be",
        "may have",
        "might have",
        "could have",
        "likely",
        "unlikely",
        "versus",
        "vs.",
        "vs",
        "r/o",
        "to be determined",
        "tbd",
        "unsure",
        "unconfirmed",
        "indeterminate",
        "borderline",
        "presumed",
        "potentially",
        "potential",
        "suggestive of",
        "concerning for",
        "cannot confirm",
        "unable to confirm",
        "not confirmed",
        "unverified",
        "in question",
        "not certain",
        "not sure",
        "uncertain whether",
        "unclear whether",
        "unsure whether",
        "uncertain if",
        "unclear if",
        "unsure if",
        "cannot recall",
        "unable to recall",
        "does not recall",
        "did not recall",
        "not known whether",
        "unknown whether",
        "unknown if",
        "recalled possibly",
        "tentative",
        "provisional",
        "working diagnosis",
        "if any",
        "?",
        r"rx:(?<!was\s)(?<!were\s)(?<!is\s)(?<!are\s)(?<!been\s)(?<!be\s)(?<!definitively\s)(?<!previously\s)(?<!already\s)(?<!clearly\s)(?<!formally\s)\brule\s+out\b",
    )
)

_NEGATION_RE = _compile_terms(
    (
        "no",
        "not",
        "never",
        "denied",
        "denies",
        "deny",
        "without",
        "absent",
        "absence of",
        "negative for",
        "negative",
        "naive",
        "naïve",
        "biologic-naive",
        "biologic naive",
        "biologic-naïve",
        "free of",
        "lacks",
        "lacking",
        "no evidence of",
        "no sign of",
        "no signs of",
        "no history of",
        "no prior",
        "no previous",
        "no past",
        "no active",
        "no current",
        "no ongoing",
        "none",
        "neither",
        "nor",
        "currently off",
        "presently off",
        "ruled out",
        "excluded",
        "unremarkable",
        "does not have",
        "do not have",
        "did not have",
        "never had",
        "never received",
        "never used",
        "never tried",
        "never taken",
        "never dispensed",
        "never started",
        "never filled",
        "canceled",
        "cancelled",
        "not dispensed",
        "not filled",
        "not started",
        "not initiated",
        "not on",
        "not taking",
        "not receiving",
        "not using",
        "zero prior",
        "strictly biologic-naive",
        "completely biologic-naive",
        "disproved",
        "refuted",
        "no longer on",
        "no longer receiving",
        "no longer taking",
        "no longer present",
        "no longer has",
    )
)

_RESOLVED_RE = _compile_terms(
    (
        "resolved",
        "resolution of",
        "skin clear",
        "skin is clear",
        "skin remains clear",
        "skin appears clear",
        "completely clear",
        "completely cleared",
        "entirely clear",
        "fully clear",
        "cleared completely",
        "complete remission",
        "in remission",
        "full remission",
        "complete clearance",
        "total clearance",
        "no residual",
        "healed",
        "clear of plaques",
        "clear of psoriasis",
        "has cleared",
        "have cleared",
        "spontaneous resolution",
    )
)
_RESOLVED_SUPPRESS_RE = _compile_terms(
    (
        "unresolved",
        "not resolved",
        "not clear",
        "not cleared",
        "never resolved",
        "never cleared",
        "incompletely cleared",
        "partially cleared",
        "failed to clear",
        "failed to resolve",
        "incomplete remission",
        "partial remission",
    )
)

_CANCELED_RE = _compile_terms(
    (
        "canceled",
        "cancelled",
        "never dispensed",
        "not dispensed",
        "never filled",
        "not filled",
        "never started",
        "never initiated",
        "never picked up",
        "insurance denied",
        "prior auth denied",
        "prior authorization denied",
        "prior authorization was canceled",
        "authorization was canceled",
        "authorization canceled",
        "authorization cancelled",
        "abandoned",
        "unfilled",
        "declined to start",
        "withheld",
    )
)

_HISTORICAL_RE = _compile_terms(
    (
        "history of",
        "hx of",
        "pmh",
        "past medical history",
        "prior",
        "previous",
        "previously",
        "past",
        "former",
        "formerly",
        "last year",
        "years ago",
        "months ago",
        "weeks ago",
        "previously noted",
        "previously documented",
        "previously measured",
        "previously recorded",
        "previously reported",
        "previously treated",
        "previously failed",
        "previously received",
        "previously tried",
        "earlier",
        "used to",
        "remote",
        "remotely",
        "baseline",
        "at baseline",
        "prior visit",
        "last visit",
        "prior note",
        "last month",
        "outside clinic",
        "outside office",
        "outside dermatology",
        "in the past",
        "historically",
        "longstanding",
        "long-standing",
        "decreased from",
        "improved from",
        "down from",
        "up from",
        "increased from",
        "dropped from",
        "rose from",
        "discontinued",
        "stopped",
        "completed in",
        "in 2020",
        "in 2021",
        "in 2022",
        "in 2023",
        "in 2024",
        "in 2025",
        "in 2026",
        r"rx:\bin\s+(?:19|20)\d{2}\b",
    )
)

_CURRENT_AFFIRMED_RE = _compile_terms(
    (
        "active",
        "actively",
        "currently",
        "presently",
        "today",
        "on exam",
        "on examination",
        "physical exam",
        "demonstrates",
        "shows",
        "reveals",
        "displays",
        "exhibits",
        "ongoing",
        "persistent",
        "persisting",
        "acute",
        "current",
        "now",
        "remains",
        "continues",
        "presents with",
        "presenting with",
        "visible",
        "evident",
        "noted today",
        "at this visit",
        "at present",
        "on presentation",
        "confirmed",
        "established",
        "diagnosed with",
        "consistent with",
        "measured today",
        "failed",
        "starter samples",
        "office samples",
        "clinic samples",
        "refractory",
        "unresponsive",
        "inadequate response",
        "intolerant",
        "flaring",
        "worsening",
        "erythematous",
        "well-demarcated",
        "silvery scale",
        "widespread",
    )
)

_CURRENT_TIME_RE = _compile_terms(
    (
        "currently",
        "presently",
        "today",
        "today's",
        "now",
        "at present",
        "at this visit",
        "at today's visit",
        "on exam",
        "on examination",
        "ongoing",
        "actively",
        "this visit",
        "right now",
        "current",
        "is currently",
        "is now",
        "is today",
        "is presently",
        "is actively",
        "remains",
        "continues",
    )
)

_FAMILY_RE = _compile_terms(
    (
        "mother",
        "mom",
        "father",
        "dad",
        "sister",
        "brother",
        "parent",
        "parents",
        "sibling",
        "siblings",
        "aunt",
        "uncle",
        "grandmother",
        "grandfather",
        "grandparent",
        "grandparents",
        "family history",
        "family hx",
        "fhx",
        "maternal",
        "paternal",
        "cousin",
        "daughter",
        "son",
        "relative",
        "relatives",
        "familial",
        "twin",
        "niece",
        "nephew",
        "first-degree",
        "second-degree",
        "runs in the family",
        "family member",
    )
)

_OTHER_SUBJECT_RE = _compile_terms(
    (
        "spouse",
        "husband",
        "wife",
        "partner",
        "roommate",
        "housemate",
        "coworker",
        "co-worker",
        "colleague",
        "neighbor",
        "neighbour",
        "friend",
        "caregiver",
        "caretaker",
        "boyfriend",
        "girlfriend",
        "fiance",
        "fiancée",
        "household contact",
        "close contact",
        "acquaintance",
    )
)

_PATIENT_SUBJECT_RE = _compile_terms(
    (
        "patient",
        "pt",
        "he",
        "she",
        "his",
        "her",
        "they",
        "their",
        "self",
        "personally",
        "on exam",
        "on examination",
        "presents with",
        "demonstrates",
        "denies",
        "denied",
        "reports",
        "reported",
    )
)

_SAMPLE_EXPOSURE_RE = _compile_terms(
    (
        "starter sample",
        "starter samples",
        "office sample",
        "office samples",
        "clinic sample",
        "clinic samples",
        "free sample",
        "free samples",
        "sample injection",
        "sample injections",
        "sample pen",
        "sample dose",
        "received",
        "treated with",
        "exposed to",
        "tried",
        "trialed",
        "previously on",
        "injected",
        "infused",
        "administered",
        "failed prior",
        "failed previous",
        "outside clinic",
        "outside office",
        "given",
        "took",
    )
)

_TOPICAL_POS_EVENT_RE = _compile_terms(
    (
        "failed",
        "inadequate response",
        "refractory",
        "unresponsive",
        "insufficient relief",
        "persisted despite",
        "progressed on",
        "did not respond",
        "not responding",
        "intolerant",
        "breakthrough",
        "ineffective",
        "well-controlled",
        "well controlled",
        "controlled",
        "good response",
        "cleared well",
        "responding well",
        "responded well",
        "maintained",
        "managed effectively",
        "improved significantly",
        "stable",
        "topical-naive",
        "topical naive",
        "never used",
        "never tried",
        "no prior",
        "has not tried",
        "without prior",
        "naive to",
    )
)

_CUE_GROUPS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("double_neg_uncertain", _DOUBLE_NEG_UNCERTAIN_RE),
    ("ruled_out_neg", _RULED_OUT_NEG_RE),
    ("uncertain", _UNCERTAIN_RE),
    ("negation", _NEGATION_RE),
    ("resolved", _RESOLVED_RE),
    ("canceled", _CANCELED_RE),
    ("historical", _HISTORICAL_RE),
    ("current_affirmed", _CURRENT_AFFIRMED_RE),
    ("current_time", _CURRENT_TIME_RE),
    ("family", _FAMILY_RE),
    ("other_subject", _OTHER_SUBJECT_RE),
    ("patient_subject", _PATIENT_SUBJECT_RE),
    ("sample_exposure", _SAMPLE_EXPOSURE_RE),
    ("topical_pos_event", _TOPICAL_POS_EVENT_RE),
)


def _locate_span(container: str, quote: str, hint_start: int | None = None) -> tuple[int, int]:
    """Return (start, end) of `quote` inside `container` using hint when valid."""
    q_len = len(quote)
    if hint_start is not None and 0 <= hint_start and hint_start + q_len <= len(container):
        if container[hint_start : hint_start + q_len] == quote:
            return hint_start, hint_start + q_len
    idx = container.find(quote)
    if idx != -1:
        return idx, idx + q_len
    idx = container.lower().find(quote.lower())
    if idx != -1:
        return idx, idx + q_len
    return 0, min(q_len, len(container))


def candidate_to_feature_dict(span: CandidateSpan) -> dict[str, Any]:
    """Convert a CandidateSpan into a plain dict consumed by feature transformers."""
    sentence = span.sentence or span.clause or span.exact_quote
    clause = span.clause or sentence
    quote = span.exact_quote

    sent_hint = span.char_start - span.sentence_char_start
    s_start, s_end = _locate_span(sentence, quote, sent_hint)

    # Locate the clause occurrence containing the span inside the sentence.
    clause_pos = -1
    search_from = 0
    while True:
        pos = sentence.find(clause, search_from)
        if pos == -1:
            break
        if pos <= s_start and s_end <= pos + len(clause):
            clause_pos = pos
            break
        search_from = pos + 1
    if clause_pos == -1:
        clause_pos = sentence.find(clause)
    if clause_pos == -1:
        clause_pos = 0
        c_start, c_end = _locate_span(clause, quote, None)
    else:
        c_start, c_end = _locate_span(clause, quote, s_start - clause_pos)

    is_zero_bsa = bool(
        span.span_type == "bsa_measurement"
        and span.value_max is not None
        and span.value_max == 0.0
    )
    return {
        "span_type": span.span_type,
        "criterion": span.criterion,
        "sentence": sentence,
        "clause": clause,
        "exact_quote": quote,
        "explicit_resolved": bool(span.explicit_resolved),
        "is_zero_bsa": is_zero_bsa,
        "span_start_in_clause": c_start,
        "span_end_in_clause": c_end,
        "span_start_in_sentence": s_start,
        "span_end_in_sentence": s_end,
        "clause_pos_in_sentence": clause_pos,
    }


def _ensure_dict(item: CandidateSpan | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    return candidate_to_feature_dict(item)


def _overlaps_any(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(start < ie and is_ < end for is_, ie in intervals)


def _token_distance(text: str, a_end: int, b_start: int) -> int:
    if b_start <= a_end:
        return 0
    return len(_TOKEN_RE.findall(text[a_end:b_start]))


def _cue_stats_for_text(
    text: str, span_start: int, span_end: int
) -> dict[str, tuple[float, float, float, float, float, float]]:
    """Compute (has_before, has_inside, has_after, inv_dist_before, inv_dist_after, count_norm)."""
    double_neg_spans = [(m.start(), m.end()) for m in _DOUBLE_NEG_UNCERTAIN_RE.finditer(text)]
    neg_suppress_spans = [(m.start(), m.end()) for m in _NEG_SUPPRESS_RE.finditer(text)]
    resolved_suppress_spans = [(m.start(), m.end()) for m in _RESOLVED_SUPPRESS_RE.finditer(text)]

    stats: dict[str, tuple[float, float, float, float, float, float]] = {}
    for name, rx in _CUE_GROUPS:
        has_b = 0.0
        has_i = 0.0
        has_a = 0.0
        min_db: int | None = None
        min_da: int | None = None
        count = 0

        for m in rx.finditer(text):
            ms, me = m.start(), m.end()
            if name in ("negation", "ruled_out_neg") and _overlaps_any(ms, me, double_neg_spans):
                continue
            if name == "negation" and _overlaps_any(ms, me, neg_suppress_spans):
                continue
            if name == "resolved" and _overlaps_any(ms, me, resolved_suppress_spans):
                continue
            count += 1
            if me <= span_start:
                has_b = 1.0
                d = _token_distance(text, me, span_start)
                if min_db is None or d < min_db:
                    min_db = d
            elif ms >= span_end:
                has_a = 1.0
                d = _token_distance(text, span_end, ms)
                if min_da is None or d < min_da:
                    min_da = d
            else:
                has_i = 1.0

        inv_b = 1.0 / (1.0 + min_db) if min_db is not None else 0.0
        inv_a = 1.0 / (1.0 + min_da) if min_da is not None else 0.0
        stats[name] = (has_b, has_i, has_a, inv_b, inv_a, min(count, 3) / 3.0)
    return stats


class SpanMarkedTextExtractor(BaseEstimator, TransformerMixin):
    """Formats each candidate into a span-marked string for TF-IDF vectorization."""

    def __init__(self, scope: str = "clause") -> None:
        self.scope = scope

    def fit(self, X: Any, y: Any = None) -> "SpanMarkedTextExtractor":
        return self

    def transform(self, X: Any) -> list[str]:
        out: list[str] = []
        for raw in X:
            d = _ensure_dict(raw)
            if self.scope == "sentence":
                text = d["sentence"]
                s = int(d.get("span_start_in_sentence", 0))
                e = int(d.get("span_end_in_sentence", len(d["exact_quote"])))
            else:
                text = d["clause"]
                s = int(d.get("span_start_in_clause", 0))
                e = int(d.get("span_end_in_clause", len(d["exact_quote"])))
            s = max(0, min(s, len(text)))
            e = max(s, min(e, len(text)))
            flags = [f"TYPE_{d['span_type']}", f"CRIT_{d['criterion']}"]
            if d.get("explicit_resolved"):
                flags.append("FLAG_EXPLICIT_RESOLVED")
            if d.get("is_zero_bsa"):
                flags.append("FLAG_ZERO_BSA")
            marked = (
                " ".join(flags)
                + " "
                + text[:s]
                + " SPANSTART "
                + text[s:e]
                + " SPANEND "
                + text[e:]
            )
            out.append(marked)
        return out


class RelativePositionCueExtractor(BaseEstimator, TransformerMixin):
    """Extracts relative-position cue, subtype, and clause-boundary features."""

    def fit(self, X: Any, y: Any = None) -> "RelativePositionCueExtractor":
        return self

    def transform(self, X: Any) -> sparse.csr_matrix:
        rows: list[list[float]] = []
        for raw in X:
            d = _ensure_dict(raw)
            st = d["span_type"]
            cr = d["criterion"]
            sentence = d["sentence"]
            clause = d["clause"]
            cs = int(d.get("span_start_in_clause", 0))
            ce = int(d.get("span_end_in_clause", len(d["exact_quote"])))
            ss = int(d.get("span_start_in_sentence", 0))
            se = int(d.get("span_end_in_sentence", len(d["exact_quote"])))
            cpos = int(d.get("clause_pos_in_sentence", 0))
            explicit_resolved = 1.0 if d.get("explicit_resolved") else 0.0
            is_zero_bsa = 1.0 if d.get("is_zero_bsa") else 0.0

            feats: list[float] = []
            # One-hot span_type & criterion.
            st_vec = [0.0] * len(SPAN_TYPES)
            if st in _SPAN_TYPE_IDX:
                st_vec[_SPAN_TYPE_IDX[st]] = 1.0
            feats.extend(st_vec)

            cr_vec = [0.0] * len(CRITERIA)
            if cr in _CRITERION_IDX:
                cr_vec[_CRITERION_IDX[cr]] = 1.0
            feats.extend(cr_vec)

            feats.append(explicit_resolved)
            feats.append(is_zero_bsa)

            # Clause boundary flags.
            clause_eq_sent = 1.0 if clause.strip() == sentence.strip() else 0.0
            in_first = 1.0 if cpos <= 2 else 0.0
            in_last = 1.0 if (cpos + len(clause)) >= (len(sentence) - 2) else 0.0
            has_semi = 1.0 if ";" in sentence else 0.0
            clause_len_norm = min(len(_TOKEN_RE.findall(clause)), 30) / 30.0
            feats.extend([clause_eq_sent, in_first, in_last, has_semi, clause_len_norm])

            c_stats = _cue_stats_for_text(clause, cs, ce)
            s_stats = _cue_stats_for_text(sentence, ss, se)

            for name, _rx in _CUE_GROUPS:
                feats.extend(c_stats[name])
            # Weaker full-sentence context features (scaled by 0.45).
            for name, _rx in _CUE_GROUPS:
                feats.extend(v * 0.45 for v in s_stats[name])

            def _any(st_map: dict[str, tuple[float, ...]], key: str) -> float:
                t = st_map[key]
                return 1.0 if (t[0] > 0.0 or t[1] > 0.0 or t[2] > 0.0) else 0.0

            def _max_inv(st_map: dict[str, tuple[float, ...]], key: str) -> float:
                t = st_map[key]
                return 1.5 if t[1] > 0.0 else max(t[3], t[4])

            has_dn = _any(c_stats, "double_neg_uncertain")
            has_neg = _any(c_stats, "negation")
            has_ro = _any(c_stats, "ruled_out_neg")
            has_unc = _any(c_stats, "uncertain")
            has_hist = _any(c_stats, "historical")
            has_ctime = _any(c_stats, "current_time")
            has_fam = _any(c_stats, "family")
            has_oth = _any(c_stats, "other_subject")
            has_pt = _any(c_stats, "patient_subject")
            has_samp = _any(c_stats, "sample_exposure")
            has_canc = _any(c_stats, "canceled")

            fam_closer = 1.0 if (has_fam > 0.0 and _max_inv(c_stats, "family") >= _max_inv(c_stats, "patient_subject")) else 0.0
            oth_closer = 1.0 if (has_oth > 0.0 and _max_inv(c_stats, "other_subject") >= _max_inv(c_stats, "patient_subject")) else 0.0

            is_plaque = 1.0 if st == "plaque_psoriasis" else 0.0
            is_bsa = 1.0 if st == "bsa_measurement" else 0.0
            is_bio_ever = 1.0 if st == "biologic_ever_use" else 0.0
            is_bio_curr = 1.0 if st == "biologic_current_use" else 0.0
            is_top_event = 1.0 if st in ("topical_failure", "topical_controlled", "topical_naive") else 0.0

            # General linguistic interaction features.
            feats.extend(
                [
                    is_plaque * explicit_resolved * 2.0,
                    has_dn * 2.5,
                    has_ro * (1.0 - has_dn) * 2.0,
                    has_neg * (1.0 - has_dn) * (1.0 - is_top_event),
                    has_unc * (1.0 - has_ro),
                    is_bio_ever * has_samp * (1.0 - has_neg),
                    is_bio_ever * has_canc * 2.0,
                    is_bio_curr * has_neg * 1.5,
                    is_bio_curr * (1.0 - has_neg) * 1.0,
                    is_bsa * has_hist * (1.0 - has_ctime),
                    is_bsa * has_ctime,
                    is_bsa * is_zero_bsa * 1.5,
                    is_top_event * 1.2,
                    has_fam * (1.0 - has_pt),
                    has_oth * (1.0 - has_pt),
                    fam_closer * 1.8,
                    oth_closer * 1.8,
                    c_stats["family"][0] * 1.2,
                    c_stats["other_subject"][0] * 1.2,
                ]
            )
            rows.append(feats)

        if not rows:
            return sparse.csr_matrix((0, 0), dtype=np.float64)
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float64))


def build_feature_union() -> FeatureUnion:
    """Create the fresh, unfitted FeatureUnion shared by subject & assertion heads."""
    word_pipe = make_pipeline(
        SpanMarkedTextExtractor(scope="clause"),
        TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=2,
            sublinear_tf=True,
            lowercase=True,
            token_pattern=r"(?u)\b\w+(?:[-'/]\w+)*\b",
            max_features=14000,
        ),
    )
    char_pipe = make_pipeline(
        SpanMarkedTextExtractor(scope="clause"),
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            sublinear_tf=True,
            lowercase=True,
            max_features=16000,
        ),
    )
    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_pipe),
            ("char_tfidf", char_pipe),
            ("cues", RelativePositionCueExtractor()),
        ],
        transformer_weights={"word_tfidf": 1.0, "char_tfidf": 0.55, "cues": 1.65},
    )


def build_head_classifier(c_value: float = 2.0) -> LogisticRegression:
    """Create a deterministic multinomial LogisticRegression head."""
    kwargs: dict[str, Any] = {
        "max_iter": 2000,
        "random_state": 42,
        "solver": "lbfgs",
        "class_weight": "balanced",
    }
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        kwargs["alpha"] = 1.0 / c_value
    else:
        kwargs["C"] = c_value
    return LogisticRegression(**kwargs)


@runtime_checkable
class ContextClassifier(Protocol):
    """Swappable context classifier interface (subject + assertion)."""

    model_version: str

    def predict(
        self, candidates: list[CandidateSpan]
    ) -> list[tuple[Subject, Assertion, float]]: ...

    def predict_one(
        self, candidate: CandidateSpan
    ) -> tuple[Subject, Assertion, float]: ...


class SklearnContextClassifier:
    """Local CPU-only scikit-learn TF-IDF + relative-cue LogisticRegression classifier."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        meta_path: Path | str | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self.meta_path = Path(meta_path) if meta_path is not None else DEFAULT_META_PATH

        bundle: dict[str, Any] = joblib.load(self.model_path)
        self.features: FeatureUnion = bundle["features"]
        self.subject_clf: LogisticRegression = bundle["subject_clf"]
        self.assertion_clf: LogisticRegression = bundle["assertion_clf"]
        self.model_version: str = str(bundle.get("model_version", MODEL_VERSION))

        self.metadata: dict[str, Any] = {}
        if self.meta_path.is_file():
            self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def predict(
        self, candidates: list[CandidateSpan]
    ) -> list[tuple[Subject, Assertion, float]]:
        if not candidates:
            return []

        dicts = [candidate_to_feature_dict(c) for c in candidates]
        X = self.features.transform(dicts)

        subj_probs = self.subject_clf.predict_proba(X)
        assert_probs = self.assertion_clf.predict_proba(X)
        subj_classes = self.subject_clf.classes_
        assert_classes = self.assertion_clf.classes_

        results: list[tuple[Subject, Assertion, float]] = []
        for i in range(len(candidates)):
            si = int(np.argmax(subj_probs[i]))
            ai = int(np.argmax(assert_probs[i]))
            subject: Subject = str(subj_classes[si])  # type: ignore[assignment]
            assertion: Assertion = str(assert_classes[ai])  # type: ignore[assignment]
            # Display-only uncalibrated confidence score.
            raw_conf = min(float(subj_probs[i, si]), float(assert_probs[i, ai]))
            confidence = round(max(0.0, min(1.0, raw_conf)), 4)
            results.append((subject, assertion, confidence))
        return results

    def predict_one(
        self, candidate: CandidateSpan
    ) -> tuple[Subject, Assertion, float]:
        return self.predict([candidate])[0]
