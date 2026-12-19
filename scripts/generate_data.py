"""Deterministic synthetic FHIR R4 dataset generator for Cohort Lens (Draft 0.5).

Generates:
- 60 dev bundles: data/dev_60/PAT-DEV-001.json .. PAT-DEV-060.json (Template Family A)
- 20 holdout bundles: data/holdout_20/PAT-HOLD-001.json .. PAT-HOLD-020.json (Template Family B)
- data/labels_dev.json and data/labels_holdout.json

All data is 100% synthetic (no real PHI). Template Family A (concise SOAP progress
notes) and Template Family B (narrative referral/consultation letters) share zero
verbatim normalized sentences, lines, patient names, or clinician names.
"""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.baseline import run_baseline
from backend.data_loader import parse_fhir_bundle
from backend.schemas import (
    COMPARE_CELL_ORDER,
    DATASET_VERSION,
    DISPENSE_COMPLETE_EXT_URL,
    ICD10CM_SYSTEM,
    MED_CLASS_EXT_URL,
    VALID_BSA_CUTOFFS,
    CriterionStatus,
    Decision,
    GoldBSALabel,
    GoldLabelFile,
    GoldRecordLabel,
    get_compare_cell,
)

DEV_SEED = 20260501
HOLDOUT_SEED = 20260599
DATA_DIR = PROJECT_ROOT / "data"
DEV_DIR = DATA_DIR / "dev_60"
HOLDOUT_DIR = DATA_DIR / "holdout_20"
REF_DATE = date(2026, 12, 1)

# Completely disjoint given and family names between dev_60 and holdout_20 (100% synthetic).
DEV_FEMALE_GIVEN = [
    "Hannah", "Miriam", "Tessa", "Priya", "Nadia", "Claire", "Simone", "Lauren",
    "Keiko", "Bridget", "Amara", "Sonia", "Rachel", "Camila", "Ingrid", "Farah",
    "Valerie", "Naomi", "Giselle", "Meera", "Lydia", "Talia", "Maren", "Anika",
    "Phoebe", "Carmen", "Linnea", "Zoya", "Audrey", "Nora", "Estelle", "Kendra",
]
DEV_MALE_GIVEN = [
    "Daniel", "Marcus", "Owen", "Arjun", "Caleb", "Tariq", "Nathan", "Victor",
    "Kenji", "Trevor", "Isaac", "Rohan", "Samuel", "Mateo", "Henrik", "Samir",
    "Grant", "Jonah", "Darius", "Nikhil", "Colin", "Elias", "Bram", "Kieran",
    "Simon", "Hector", "Lukas", "Farid", "Arthur", "Devin", "Wesley", "Gavin",
]
DEV_FAMILY = [
    "Callahan", "Whitaker", "Deshmukh", "Kowalski", "Alvarez", "Mercer", "Nakamura",
    "Benson", "Okafor", "Lindholm", "Castillo", "Sorensen", "Patwardhan", "Galloway",
    "Haddad", "Fletcher", "Vargas", "Halvorsen", "Bhatia", "Redmond", "Cavalier",
    "Dominguez", "Strickland", "Pellegrini", "Kulkarni", "Donovan", "Mendoza",
    "Bergstrom", "Chaudhary", "Langford", "Serrano", "McAllister", "Solberg",
    "Subramanian", "Cunningham", "Delgado", "Nystrom", "Abbasi", "Thornton",
    "Rios", "Sandoval", "Holmberg", "Ranganathan", "Prescott", "Valdez", "Engstrom",
    "Siddiqui", "Harrington", "Ortega", "Albrecht", "Mehta", "Caldwell", "Navarro",
    "Kessler", "Mirza", "Bradford", "Fuentes", "Richter", "Qureshi", "Whitman",
]

HOLDOUT_FEMALE_GIVEN = [
    "Beatrice", "Sylvia", "Fiona", "Kavita", "Yasmin", "Margot", "Denise", "Pauline",
    "Haruka", "Colette", "Leila", "Shreya", "Vivian", "Paloma",
]
HOLDOUT_MALE_GIVEN = [
    "Gregory", "Raymond", "Philip", "Deepak", "Julian", "Karim", "Douglas", "Leonard",
    "Satoshi", "Malcolm", "Adrian", "Pranav", "Kenneth", "Rodrigo",
]
HOLDOUT_FAMILY = [
    "Ashford", "Bramwell", "Chatterjee", "Davenport", "Echeverria", "Fairbanks",
    "Goodwin", "Hawthorne", "Ibarra", "Jorgensen", "Krishnamurthy", "Livingston",
    "Montoya", "Norwood", "Osterberg", "Pendleton", "Quintana", "Rosenfeld",
    "Stoddard", "Takahashi",
]

DEV_AUTHORS = [
    "Dr. Evelyn Brooks, MD",
    "Dr. Martin Cho, MD",
    "Dr. Angela Morales, MD",
    "Dr. Robert Shah, MD",
    "Dr. Heather O'Neil, PA-C",
    "Dr. Steven Park, MD",
]

HOLDOUT_AUTHORS = [
    "Catherine Holloway, MD",
    "Benjamin Tan, MD",
    "Rebecca Goldstein, MD",
    "Thomas Acharya, MD",
]

HOLDOUT_CLINICS = [
    "Northridge Regional Dermatology Associates",
    "Harborview Cutaneous Specialty Group",
    "Cascadia Medical Dermatology Center",
    "Clearwater Academic Skin Institute",
]

TOPICAL_DRUGS = [
    ("clobetasol propionate 0.05% ointment", "197524"),
    ("triamcinolone acetonide 0.1% cream", "198299"),
    ("betamethasone dipropionate 0.05% cream", "197413"),
    ("halobetasol propionate 0.05% ointment", "197748"),
    ("mometasone furoate 0.1% cream", "197995"),
    ("calcipotriene 0.005% ointment", "197425"),
]

BIOLOGIC_DRUGS = {
    "adalimumab": ("adalimumab 40 mg/0.4 mL subcutaneous pen", "1790099"),
    "etanercept": ("etanercept 50 mg/mL subcutaneous injector", "727714"),
    "secukinumab": ("secukinumab 150 mg/mL subcutaneous pen", "1601380"),
    "ixekizumab": ("ixekizumab 80 mg/mL subcutaneous autoinjector", "1744943"),
    "ustekinumab": ("ustekinumab 45 mg/0.5 mL subcutaneous syringe", "884185"),
    "guselkumab": ("guselkumab 100 mg/mL subcutaneous syringe", "1940657"),
    "risankizumab": ("risankizumab 150 mg/mL subcutaneous pen", "2167565"),
    "tildrakizumab": ("tildrakizumab 100 mg/mL subcutaneous syringe", "2044432"),
    "brodalumab": ("brodalumab 210 mg/1.5 mL subcutaneous syringe", "1876366"),
}

OTHER_DRUGS = [
    ("lisinopril 10 mg oral tablet", "314076"),
    ("atorvastatin 20 mg oral tablet", "617310"),
    ("omeprazole 20 mg delayed-release capsule", "198051"),
    ("cetirizine hydrochloride 10 mg oral tablet", "1014678"),
    ("levothyroxine sodium 50 mcg oral tablet", "966222"),
    ("hydroxyzine hydrochloride 25 mg oral tablet", "197804"),
]

CONDITION_DISPLAYS = {
    "L40.0": "Psoriasis vulgaris",
    "L40.4": "Guttate psoriasis",
    "L40.9": "Psoriasis, unspecified",
    "L20.9": "Atopic dermatitis, unspecified",
    "L21.9": "Seborrheic dermatitis, unspecified",
    "L30.0": "Nummular dermatitis",
    "L28.0": "Lichen simplex chronicus",
    "I10": "Essential (primary) hypertension",
    "E78.5": "Hyperlipidemia, unspecified",
    "J30.9": "Allergic rhinitis, unspecified",
}

DEV_SITES = [
    "extensor elbows and knees",
    "lower back and shins",
    "scalp margin and bilateral forearms",
    "lateral trunk and anterior knees",
    "posterior thighs and elbows",
    "sacral region and bilateral calves",
]

HOLDOUT_SITES = [
    "bilateral extensor extremities and lumbosacral skin",
    "upper torso, hairline, and pretibial zones",
    "outer arms, flanks, and infrapatellar surfaces",
    "dorsal forearms, abdomen, and lower legs",
    "interscapular region, elbows, and periumbilical area",
]


@dataclass(frozen=True)
class CondSpec:
    code: str
    clinical_status: str = "active"
    verification_status: str | None = "confirmed"
    recorded_date: str | None = None


@dataclass(frozen=True)
class DispSpec:
    med_class: str  # topical_psoriasis | biologic | other
    status: str = "completed"  # completed | cancelled | entered-in-error
    drug_key: str | None = None  # key into BIOLOGIC_DRUGS or topical index/name
    when: str | None = None
    days_supply: int = 30


@dataclass(frozen=True)
class NoteSpec:
    date: str
    title: str
    text: str
    author: str | None = None


@dataclass(frozen=True)
class CaseSpec:
    patient_id: str
    scenario_tag: str
    dispense_history_complete: bool
    conditions: list[CondSpec]
    dispenses: list[DispSpec]
    notes: list[NoteSpec]
    c1: CriterionStatus
    c2: GoldBSALabel
    c3: CriterionStatus
    c4: CriterionStatus
    gender: str | None = None
    expected_cell_10: str | None = None
    extra_comorbidity: bool = True
    extra_other_med: bool = False


def _fmt_bsa_scalar(val: float) -> str:
    if float(val).is_integer():
        return f"{int(val)}%"
    return f"{val:.1f}%"


def _pick_dev_note_soap(
    idx: int,
    cc: str,
    interval_sentences: list[str],
    exam_sentences: list[str],
    plan: str,
) -> str:
    lines = [
        f"Chief Complaint: {cc}",
        "Interval History: " + " ".join(s for s in interval_sentences if s),
        "Cutaneous Exam: " + " ".join(s for s in exam_sentences if s),
        f"Assessment and Plan: {plan}",
    ]
    return "\n".join(lines)


def _dev_active_c1(idx: int) -> str:
    site = DEV_SITES[idx % len(DEV_SITES)]
    templates = [
        f"Active plaque psoriasis is present over the {site}.",
        f"Exam demonstrates active chronic plaque psoriasis involving the {site}.",
        f"Persistent plaque psoriasis remains active on the {site}.",
        f"Today's visit confirms ongoing active plaque psoriasis along the {site}.",
        f"Well-demarcated erythematous lesions consistent with active plaque psoriasis cover the {site}.",
    ]
    return templates[idx % len(templates)]


def _dev_bsa(idx: int, bsa_str: str) -> str:
    templates = [
        f"Current affected BSA is {bsa_str}.",
        f"Measured BSA today is {bsa_str}.",
        f"Affected BSA equals {bsa_str} on exam.",
        f"Estimated current BSA: {bsa_str}.",
        f"On today's exam, involved BSA is {bsa_str}.",
    ]
    return templates[idx % len(templates)]


def _dev_topical_failure(idx: int, agent: str | None = None) -> str:
    agents = [
        "clobetasol propionate 0.05% ointment",
        "triamcinolone 0.1% cream",
        "betamethasone 0.05% cream",
        "halobetasol 0.05% ointment",
        "calcipotriene 0.005% ointment",
        "mometasone 0.1% cream",
    ]
    drug = agent or agents[idx % len(agents)]
    templates = [
        f"Patient failed prior {drug} with inadequate response.",
        f"Lesions remained refractory despite consistent {drug} use.",
        f"Inadequate response to prior {drug}.",
        f"Skin plaques persisted despite prior {drug} therapy.",
        f"Insufficient relief achieved with prior {drug}.",
    ]
    return templates[idx % len(templates)]


def _dev_bio_naive(idx: int) -> str:
    templates = [
        "Patient is biologic-naive with no prior biologic therapy.",
        "Denies prior biologic exposure or systemic biologic treatment.",
        "No history of biologic therapy; patient remains biologic-naive.",
        "Patient has never received biologic therapy.",
        "Biologic-naive with no prior exposure to biologics.",
    ]
    return templates[idx % len(templates)]


def _dev_plan(idx: int) -> str:
    plans = [
        "Continue bland emollients and gentle skin care; follow up in four weeks.",
        "Reviewed daily moisturizer regimen and trigger avoidance; reassess next month.",
        "Ordered routine baseline labs and scheduled return dermatology visit in six weeks.",
        "Advised lukewarm bathing, fragrance-free ointment, and follow-up visit as planned.",
        "Discussed photoprotection and dry-skin maintenance; return to clinic in four weeks.",
        "Documented eligibility screening updates and arranged follow-up in five weeks.",
    ]
    return plans[idx % len(plans)]


def _dev_cc_active(idx: int) -> str:
    ccs = [
        "Follow-up for chronic skin plaques.",
        "Routine dermatology visit for persistent scaly rash.",
        "Evaluation of ongoing itchy erythematous lesions.",
        "Dermatology return visit for stubborn skin scaling.",
        "Reassessment of chronic hyperkeratotic skin patches.",
    ]
    return ccs[idx % len(ccs)]


def _dev_cc_neutral(idx: int) -> str:
    ccs = [
        "Dermatology evaluation of persistent skin rash.",
        "Follow-up for diagnostic review of pruritic patches.",
        "Clinic visit for chronic scaly skin eruption.",
        "Reassessment of localized dermatitis.",
    ]
    return ccs[idx % len(ccs)]


def _build_holdout_letter(
    idx: int,
    patient_name: str,
    note_date: str,
    author: str,
    clinic: str,
    reason: str,
    narrative: list[str],
    exam: list[str],
    therapeutics: list[str],
    impression: str,
) -> str:
    lines = [
        f"Referral Consultation Letter - {clinic}",
        f"Date of Service: {note_date} | Patient: {patient_name}",
        f"Reason for Referral: {reason}",
        "Clinical Summary: " + " ".join(s for s in narrative if s),
        "Dermatologic Examination: " + " ".join(s for s in exam if s),
        "Treatment Review: " + " ".join(s for s in therapeutics if s),
        f"Impression and Follow-Up: {impression}",
        f"Signed by {author}",
    ]
    return "\n".join(lines)


def _holdout_active_c1(idx: int) -> str:
    site = HOLDOUT_SITES[idx % len(HOLDOUT_SITES)]
    templates = [
        f"Thank you for referring this adult for active plaque psoriasis affecting the {site}.",
        f"Consultation confirmed active psoriasis vulgaris distributed across the {site}.",
        f"We evaluated this patient for ongoing active plaque psoriasis along the {site}.",
        f"Visual inspection showed active chronic plaque psoriasis spanning the {site}.",
    ]
    return templates[idx % len(templates)]


def _holdout_bsa(idx: int, bsa_phrase: str) -> str:
    templates = [
        f"On physical inspection, total body surface area is {bsa_phrase}.",
        f"During today's consultation, estimated body surface area measures {bsa_phrase}.",
        f"Plaque burden involves an affected body surface area of {bsa_phrase}.",
        f"At this encounter, combined body surface area is approximately {bsa_phrase}.",
    ]
    return templates[idx % len(templates)]


def _holdout_topical_failure(idx: int, agent: str | None = None) -> str:
    agents = [
        "clobetasol propionate ointment",
        "halobetasol propionate ointment",
        "betamethasone dipropionate cream",
        "mometasone furoate cream",
        "calcipotriene ointment",
    ]
    drug = agent or agents[idx % len(agents)]
    templates = [
        f"Referring records document inadequate response to {drug}.",
        f"The individual previously failed {drug}, which yielded insufficient relief.",
        f"Cutaneous lesions progressed on {drug} without adequate improvement.",
        f"Prior {drug} proved unresponsive despite adherence.",
    ]
    return templates[idx % len(templates)]


def _holdout_bio_naive(idx: int) -> str:
    templates = [
        "Intake screening establishes that the patient has never received biologic therapy and remains biologic-naive.",
        "Chart reconciliation indicates no prior biologic therapy and no history of biologic exposure.",
        "The referred patient denied prior biologic exposure and has never received any systemic biologic.",
        "According to the intake interview, this individual is strictly biologic-naive with no history of biologic therapy.",
    ]
    return templates[idx % len(templates)]


def _holdout_impression(idx: int) -> str:
    items = [
        "Supportive barrier creams were reinforced and a summary letter was forwarded to the referring office.",
        "We recommended continued gentle moisturizing care and arranged routine outpatient re-evaluation.",
        "Baseline screening parameters were cataloged for coordination with the primary care team.",
        "Conservative skin hydration guidance was provided pending multidisciplinary case review.",
    ]
    return items[idx % len(items)]


def _build_dev_specs() -> list[CaseSpec]:
    specs: list[CaseSpec] = []

    def std_topical(n: int = 1, base_day: str = "2026-09-10") -> list[DispSpec]:
        d0 = date.fromisoformat(base_day)
        out = []
        for i in range(n):
            out.append(
                DispSpec(
                    med_class="topical_psoriasis",
                    status="completed",
                    drug_key=str(i % len(TOPICAL_DRUGS)),
                    when=(d0 - timedelta(days=45 * i)).isoformat(),
                    days_supply=30,
                )
            )
        return out

    def soap(idx: int, cc: str, hx: list[str], ex: list[str], plan: str | None = None) -> str:
        return _pick_dev_note_soap(idx, cc, hx, ex, plan or _dev_plan(idx))

    # ---- HERO CASES PAT-DEV-001 .. PAT-DEV-010 ----

    # PAT-DEV-001: Direct negation -> removed_by_notes
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-001",
            scenario_tag="direct_negation",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0"), CondSpec("L30.0")],
            dispenses=std_topical(1, "2026-08-18"),
            notes=[
                NoteSpec(
                    date="2026-11-28",
                    title="Dermatology Progress Note",
                    text=soap(
                        1,
                        "Follow-up for biopsy review of coin-shaped scaly patches.",
                        [
                            _dev_topical_failure(1, "clobetasol propionate 0.05% ointment"),
                            _dev_bio_naive(1),
                        ],
                        [
                            "Biopsy confirmed nummular dermatitis on the lower legs.",
                            "Plaque psoriasis was ruled out.",
                            "Current affected BSA is 14%.",
                        ],
                        "Updated problem list discussion; continue fragrance-free emollients and follow up in four weeks.",
                    ),
                )
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-002: Diagnostic uncertainty -> review_from_screen_match
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-002",
            scenario_tag="diagnostic_uncertainty",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-08-22"),
            notes=[
                NoteSpec(
                    date="2026-11-28",
                    title="Dermatology Progress Note",
                    text=soap(
                        2,
                        "Evaluation of recurrent erythematous scaly patches.",
                        [
                            _dev_topical_failure(2, "triamcinolone 0.1% cream"),
                            _dev_bio_naive(2),
                        ],
                        [
                            "Ill-defined erythematous patches involve the extensor elbows and knees.",
                            "Plaque psoriasis cannot be ruled out.",
                            "Current affected BSA is 14%.",
                        ],
                        "Scheduled punch biopsy for definitive histopathology; return in three weeks.",
                    ),
                )
            ],
            c1="Unresolved",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-003: Unbilled office samples -> removed_by_notes
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-003",
            scenario_tag="unbilled_office_samples",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-04"),
            notes=[
                NoteSpec(
                    date="2026-11-27",
                    title="Dermatology Progress Note",
                    text=soap(
                        3,
                        _dev_cc_active(3),
                        [
                            _dev_topical_failure(3, "betamethasone 0.05% cream"),
                            "Failed prior adalimumab starter samples from outside clinic.",
                        ],
                        [
                            _dev_active_c1(3),
                            "Measured BSA today is 15%.",
                        ],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-004: Claim-vs-note biologic conflict -> review_from_screen_exclude
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-004",
            scenario_tag="claim_note_biologic_conflict",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-07-15")
            + [DispSpec("biologic", "completed", "adalimumab", "2026-09-12", 28)],
            notes=[
                NoteSpec(
                    date="2026-11-27",
                    title="Dermatology Progress Note",
                    text=soap(
                        4,
                        _dev_cc_active(4),
                        [
                            _dev_topical_failure(4, "halobetasol 0.05% ointment"),
                            "Strictly biologic-naive; prior authorization was canceled and never dispensed.",
                        ],
                        [
                            _dev_active_c1(4),
                            "Measured BSA today is 12%.",
                        ],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Passed",
            c4="Unresolved",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    # PAT-DEV-005: Family history only -> review_from_screen_match
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-005",
            scenario_tag="family_history_only",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-14"),
            notes=[
                NoteSpec(
                    date="2026-11-26",
                    title="Dermatology Progress Note",
                    text=soap(
                        5,
                        _dev_cc_neutral(5),
                        [
                            "Family history is notable because the patient's mother has plaque psoriasis.",
                            _dev_topical_failure(5, "mometasone 0.1% cream"),
                            _dev_bio_naive(5),
                        ],
                        [
                            "Scattered dry scaly patches noted on the forearms and shins without confirmed etiology.",
                            "Current affected BSA is 11%.",
                        ],
                        "Pending dermatopathology confirmation before finalizing diagnosis; return in four weeks.",
                    ),
                )
            ],
            c1="Unresolved",
            c2=GoldBSALabel(value_min=11.0, value_max=11.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-006: Resolved historical disease (2 notes) -> removed_by_notes
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-006",
            scenario_tag="resolved_historical_disease",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-06-20"),
            notes=[
                NoteSpec(
                    date="2026-06-15",
                    title="Dermatology Progress Note",
                    text=soap(
                        60,
                        _dev_cc_active(0),
                        [
                            _dev_topical_failure(0, "triamcinolone 0.1% cream"),
                            _dev_bio_naive(0),
                        ],
                        [
                            "Active plaque psoriasis is present over the extensor elbows and knees.",
                            "Measured BSA today is 12%.",
                        ],
                    ),
                ),
                NoteSpec(
                    date="2026-11-29",
                    title="Dermatology Follow-Up Note",
                    text=soap(
                        6,
                        "Routine skin check after prolonged clinical clearing.",
                        [
                            "No new erythematous flares reported over the past four months.",
                            _dev_bio_naive(6),
                        ],
                        [
                            "Plaque psoriasis is resolved; skin clear, BSA 0%.",
                        ],
                        "Continue daily moisturizer and return in six months for surveillance.",
                    ),
                ),
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=0.0, value_max=0.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-007: Topical fill without documented failure -> review_from_screen_match
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-007",
            scenario_tag="topical_fill_no_failure",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-10-05"),
            notes=[
                NoteSpec(
                    date="2026-11-26",
                    title="Dermatology Progress Note",
                    text=soap(
                        7,
                        _dev_cc_active(7),
                        [
                            "Medication list includes triamcinolone 0.1% cream and clobetasol 0.05% ointment; clinical response awaits documentation.",
                            _dev_bio_naive(7),
                        ],
                        [
                            _dev_active_c1(7),
                            "Current affected BSA is 13%.",
                        ],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=13.0, value_max=13.0),
            c3="Unresolved",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-008: BSA exact cutoff 10.0% -> matched_both
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-008",
            scenario_tag="bsa_exact_cutoff_10",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-25"),
            notes=[
                NoteSpec(
                    date="2026-11-25",
                    title="Dermatology Progress Note",
                    text=soap(
                        8,
                        _dev_cc_active(8),
                        [
                            _dev_topical_failure(8, "clobetasol propionate 0.05% ointment"),
                            _dev_bio_naive(8),
                        ],
                        [
                            _dev_active_c1(8),
                            "Affected BSA is 10% on today's exam.",
                        ],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=10.0, value_max=10.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-DEV-009: Added by notes (L40.9 instead of L40.0) -> added_by_notes
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-009",
            scenario_tag="added_non_l40_0_code",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.9")],
            dispenses=std_topical(1, "2026-08-30"),
            notes=[
                NoteSpec(
                    date="2026-11-25",
                    title="Dermatology Progress Note",
                    text=soap(
                        9,
                        _dev_cc_active(9),
                        [
                            _dev_topical_failure(9, "calcipotriene 0.005% ointment"),
                            _dev_bio_naive(9),
                        ],
                        [
                            _dev_active_c1(9),
                            "Current affected BSA is 18%.",
                        ],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # PAT-DEV-010: Matched in both (2 notes: older 7%, newer 16%) -> matched_both
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-010",
            scenario_tag="matched_multi_note_worsening",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-10-12"),
            notes=[
                NoteSpec(
                    date="2026-07-09",
                    title="Dermatology Progress Note",
                    text=soap(
                        100,
                        _dev_cc_active(1),
                        [
                            _dev_bio_naive(1),
                        ],
                        [
                            "Active plaque psoriasis is present over the lower back and shins.",
                            "Measured BSA today is 7%.",
                        ],
                    ),
                ),
                NoteSpec(
                    date="2026-11-24",
                    title="Dermatology Follow-Up Note",
                    text=soap(
                        10,
                        "Follow-up for worsening cutaneous scaling since July.",
                        [
                            _dev_topical_failure(10, "betamethasone 0.05% cream"),
                            _dev_bio_naive(10),
                        ],
                        [
                            _dev_active_c1(10),
                            "Current affected BSA is 16%.",
                        ],
                    ),
                ),
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=16.0, value_max=16.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # ---- REMAINING matched_both: PAT-DEV-011 .. PAT-DEV-020 (10 records) ----
    matched_scalars = [
        (11, 12.0, "matched_standard_12", "2026-11-23", 1),
        (12, 15.0, "matched_exact_cutoff_15", "2026-11-22", 2),
        (13, 20.0, "matched_exact_cutoff_20", "2026-11-21", 1),
        (15, 25.0, "matched_severe_25", "2026-11-19", 1),
    ]
    for num, bsa_val, tag, ndate, ntop in matched_scalars:
        specs.append(
            CaseSpec(
                patient_id=f"PAT-DEV-{num:03d}",
                scenario_tag=tag,
                dispense_history_complete=True,
                conditions=[CondSpec("L40.0")],
                dispenses=std_topical(ntop, "2026-09-18"),
                notes=[
                    NoteSpec(
                        date=ndate,
                        title="Dermatology Progress Note",
                        text=soap(
                            num,
                            _dev_cc_active(num),
                            [_dev_topical_failure(num), _dev_bio_naive(num)],
                            [_dev_active_c1(num), _dev_bsa(num, _fmt_bsa_scalar(bsa_val))],
                        ),
                    )
                ],
                c1="Passed",
                c2=GoldBSALabel(value_min=bsa_val, value_max=bsa_val),
                c3="Passed",
                c4="Passed",
                expected_cell_10="matched_both",
                extra_other_med=(num % 2 == 1),
            )
        )

    # PAT-DEV-014: 2 notes worsening 18% -> 22%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-014",
            scenario_tag="matched_severe_22",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-10-01"),
            notes=[
                NoteSpec(
                    date="2026-08-03",
                    title="Dermatology Progress Note",
                    text=soap(
                        114,
                        _dev_cc_active(2),
                        [_dev_topical_failure(2), _dev_bio_naive(2)],
                        [_dev_active_c1(2), "Measured BSA today is 18%."],
                    ),
                ),
                NoteSpec(
                    date="2026-11-20",
                    title="Dermatology Follow-Up Note",
                    text=soap(
                        14,
                        "Return visit for expanding body surface involvement.",
                        ["Plaque thickness progressed since August visit.", _dev_bio_naive(14)],
                        [_dev_active_c1(14), _dev_bsa(14, "22%")],
                    ),
                ),
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=22.0, value_max=22.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-DEV-016: Non-spanning passing range 12–15%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-016",
            scenario_tag="matched_range_12_15",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-02"),
            notes=[
                NoteSpec(
                    date="2026-11-18",
                    title="Dermatology Progress Note",
                    text=soap(
                        16,
                        _dev_cc_active(16),
                        [_dev_topical_failure(16), _dev_bio_naive(16)],
                        [_dev_active_c1(16), _dev_bsa(16, "12–15%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=15.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-DEV-017: Cancelled biologic dispense ignored
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-017",
            scenario_tag="matched_cancelled_biologic_ignored",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-09-28")
            + [DispSpec("biologic", "cancelled", "secukinumab", "2026-10-14", 28)],
            notes=[
                NoteSpec(
                    date="2026-11-17",
                    title="Dermatology Progress Note",
                    text=soap(
                        17,
                        _dev_cc_active(17),
                        [_dev_topical_failure(17), _dev_bio_naive(17)],
                        [_dev_active_c1(17), _dev_bsa(17, "14%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-DEV-018: Entered-in-error biologic dispense ignored
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-018",
            scenario_tag="matched_eie_biologic_ignored",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-08-14")
            + [DispSpec("biologic", "entered-in-error", "ustekinumab", "2026-09-19", 28)],
            notes=[
                NoteSpec(
                    date="2026-11-16",
                    title="Dermatology Progress Note",
                    text=soap(
                        18,
                        _dev_cc_active(18),
                        [_dev_topical_failure(18), _dev_bio_naive(18)],
                        [_dev_active_c1(18), _dev_bsa(18, "18%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-DEV-019: Prior topical failure followed by later topical_controlled -> C3 Passed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-019",
            scenario_tag="matched_topical_failure_beats_controlled",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-10-18"),
            notes=[
                NoteSpec(
                    date="2026-05-12",
                    title="Dermatology Progress Note",
                    text=soap(
                        119,
                        _dev_cc_active(3),
                        [
                            "Patient failed prior clobetasol 0.05% ointment with inadequate response.",
                            _dev_bio_naive(3),
                        ],
                        [_dev_active_c1(3), "Measured BSA today is 14%."],
                    ),
                ),
                NoteSpec(
                    date="2026-11-15",
                    title="Dermatology Follow-Up Note",
                    text=soap(
                        19,
                        _dev_cc_active(19),
                        [
                            "Plaques are currently stable on calcipotriene 0.005% ointment maintenance.",
                            _dev_bio_naive(19),
                        ],
                        [_dev_active_c1(19), _dev_bsa(19, "12%")],
                    ),
                ),
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-DEV-020: Decimal BSA 10.0%, no biologic mention in note (C4 structured_only Passed)
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-020",
            scenario_tag="matched_decimal_bsa_structured_c4",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-09"),
            notes=[
                NoteSpec(
                    date="2026-11-14",
                    title="Dermatology Progress Note",
                    text=soap(
                        20,
                        _dev_cc_active(20),
                        [_dev_topical_failure(20)],
                        [_dev_active_c1(20), "Affected BSA equals 10.0% on exam."],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=10.0, value_max=10.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # ---- REMAINING added_by_notes: PAT-DEV-021 .. PAT-DEV-025 (5 records) ----
    # PAT-DEV-021: L40.0 inactive
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-021",
            scenario_tag="added_inactive_l40_0",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="inactive")],
            dispenses=std_topical(1, "2026-09-11"),
            notes=[
                NoteSpec(
                    date="2026-11-23",
                    title="Dermatology Progress Note",
                    text=soap(
                        21,
                        _dev_cc_active(21),
                        [_dev_topical_failure(21), _dev_bio_naive(21)],
                        [_dev_active_c1(21), _dev_bsa(21, "14%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # PAT-DEV-022: L40.0 refuted
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-022",
            scenario_tag="added_refuted_l40_0",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="active", verification_status="refuted")],
            dispenses=std_topical(1, "2026-08-27"),
            notes=[
                NoteSpec(
                    date="2026-11-22",
                    title="Dermatology Progress Note",
                    text=soap(
                        22,
                        _dev_cc_active(22),
                        [_dev_topical_failure(22), _dev_bio_naive(22)],
                        [_dev_active_c1(22), _dev_bsa(22, "15%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # PAT-DEV-023: L40.0 entered-in-error
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-023",
            scenario_tag="added_eie_l40_0",
            dispense_history_complete=True,
            conditions=[
                CondSpec("L40.0", clinical_status="active", verification_status="entered-in-error")
            ],
            dispenses=std_topical(1, "2026-10-03"),
            notes=[
                NoteSpec(
                    date="2026-11-21",
                    title="Dermatology Progress Note",
                    text=soap(
                        23,
                        _dev_cc_active(23),
                        [_dev_topical_failure(23), _dev_bio_naive(23)],
                        [_dev_active_c1(23), _dev_bsa(23, "12%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # PAT-DEV-024: No completed topical fill (cancelled + other med), note shows prior outside topical failure
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-024",
            scenario_tag="added_no_topical_claim",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=[
                DispSpec("topical_psoriasis", "cancelled", "2", "2026-08-19", 30),
                DispSpec("other", "completed", "0", "2026-09-01", 90),
            ],
            notes=[
                NoteSpec(
                    date="2026-11-20",
                    title="Dermatology Progress Note",
                    text=soap(
                        24,
                        _dev_cc_active(24),
                        [
                            "Patient failed prior betamethasone 0.05% cream obtained via cash-pay pharmacy with inadequate response.",
                            _dev_bio_naive(24),
                        ],
                        [_dev_active_c1(24), _dev_bsa(24, "20%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=20.0, value_max=20.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # PAT-DEV-025: L40.0 resolved + L40.9 active + cancelled biologic, range 16–19%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-025",
            scenario_tag="added_resolved_l40_0_flare",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="resolved"), CondSpec("L40.9")],
            dispenses=std_topical(1, "2026-10-08")
            + [DispSpec("biologic", "cancelled", "ixekizumab", "2026-10-20", 28)],
            notes=[
                NoteSpec(
                    date="2026-11-19",
                    title="Dermatology Progress Note",
                    text=soap(
                        25,
                        _dev_cc_active(25),
                        [_dev_topical_failure(25), _dev_bio_naive(25)],
                        [_dev_active_c1(25), _dev_bsa(25, "16–19%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=16.0, value_max=19.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # ---- REMAINING removed_by_notes: PAT-DEV-026 .. PAT-DEV-035 (10 records) ----
    for num, bsa_val, tag, ndate in [
        (26, 4.0, "removed_low_bsa_4", "2026-11-24"),
        (27, 6.0, "removed_low_bsa_6", "2026-11-23"),
        (28, 8.0, "removed_low_bsa_8", "2026-11-22"),
    ]:
        specs.append(
            CaseSpec(
                patient_id=f"PAT-DEV-{num:03d}",
                scenario_tag=tag,
                dispense_history_complete=True,
                conditions=[CondSpec("L40.0")],
                dispenses=std_topical(1, "2026-09-05"),
                notes=[
                    NoteSpec(
                        date=ndate,
                        title="Dermatology Progress Note",
                        text=soap(
                            num,
                            _dev_cc_active(num),
                            [_dev_topical_failure(num), _dev_bio_naive(num)],
                            [_dev_active_c1(num), _dev_bsa(num, _fmt_bsa_scalar(bsa_val))],
                        ),
                    )
                ],
                c1="Passed",
                c2=GoldBSALabel(value_min=bsa_val, value_max=bsa_val),
                c3="Passed",
                c4="Passed",
                expected_cell_10="removed_by_notes",
            )
        )

    # PAT-DEV-029: Non-spanning low range 5–8%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-029",
            scenario_tag="removed_range_5_8",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-12"),
            notes=[
                NoteSpec(
                    date="2026-11-21",
                    title="Dermatology Progress Note",
                    text=soap(
                        29,
                        _dev_cc_active(29),
                        [_dev_topical_failure(29), _dev_bio_naive(29)],
                        [_dev_active_c1(29), _dev_bsa(29, "5–8%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=5.0, value_max=8.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-030: Topical controlled only -> C3 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-030",
            scenario_tag="removed_topical_controlled",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-20"),
            notes=[
                NoteSpec(
                    date="2026-11-20",
                    title="Dermatology Progress Note",
                    text=soap(
                        30,
                        _dev_cc_active(30),
                        [
                            "Symptoms remain well-controlled on triamcinolone 0.1% cream with good response.",
                            _dev_bio_naive(30),
                        ],
                        [_dev_active_c1(30), _dev_bsa(30, "14%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Failed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-031: Topical naive only (despite filled rx) -> C3 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-031",
            scenario_tag="removed_topical_naive",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-10-15"),
            notes=[
                NoteSpec(
                    date="2026-11-19",
                    title="Dermatology Progress Note",
                    text=soap(
                        31,
                        _dev_cc_active(31),
                        [
                            "Patient is topical-naive and has never tried topical steroids.",
                            _dev_bio_naive(31),
                        ],
                        [_dev_active_c1(31), _dev_bsa(31, "12%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Failed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-032: Prior outside biologic (ustekinumab) -> C4 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-032",
            scenario_tag="removed_outside_biologic",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-08-05"),
            notes=[
                NoteSpec(
                    date="2026-11-18",
                    title="Dermatology Progress Note",
                    text=soap(
                        32,
                        _dev_cc_active(32),
                        [
                            _dev_topical_failure(32),
                            "Patient previously received ustekinumab therapy at an outside dermatology clinic in 2024.",
                        ],
                        [_dev_active_c1(32), _dev_bsa(32, "18%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-033: Incomplete dispense history overridden by prior biologic note -> C4 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-033",
            scenario_tag="removed_incomplete_overridden_by_bio",
            dispense_history_complete=False,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-07-22"),
            notes=[
                NoteSpec(
                    date="2026-11-17",
                    title="Dermatology Progress Note",
                    text=soap(
                        33,
                        _dev_cc_active(33),
                        [
                            _dev_topical_failure(33),
                            "Prior etanercept therapy was documented at an outside office in 2023.",
                        ],
                        [_dev_active_c1(33), _dev_bsa(33, "15%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-034: Currently on biologic (note only, 0 fills) -> C4 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-034",
            scenario_tag="removed_current_biologic_note_only",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-01"),
            notes=[
                NoteSpec(
                    date="2026-11-16",
                    title="Dermatology Progress Note",
                    text=soap(
                        34,
                        _dev_cc_active(34),
                        [
                            _dev_topical_failure(34),
                            "Patient is currently receiving guselkumab through a manufacturer assistance program.",
                        ],
                        [_dev_active_c1(34), _dev_bsa(34, "20%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=20.0, value_max=20.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-DEV-035: Direct negation (seborrheic dermatitis) -> C1 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-035",
            scenario_tag="removed_negated_psoriasis_seborrheic",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0"), CondSpec("L21.9")],
            dispenses=std_topical(1, "2026-08-29"),
            notes=[
                NoteSpec(
                    date="2026-11-15",
                    title="Dermatology Progress Note",
                    text=soap(
                        35,
                        _dev_cc_neutral(35),
                        [_dev_topical_failure(35), _dev_bio_naive(35)],
                        [
                            "No evidence of plaque psoriasis on exam today; findings represent seborrheic dermatitis.",
                            _dev_bsa(35, "12%"),
                        ],
                        "Reassured patient regarding seborrheic dermatitis diagnosis; return in eight weeks.",
                    ),
                )
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # ---- excluded_both: PAT-DEV-036 .. PAT-DEV-047 (12 records) ----
    # PAT-DEV-036: Completed bio fill + note confirms prior bio
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-036",
            scenario_tag="excluded_both_bio_confirmed",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-06-11")
            + [DispSpec("biologic", "completed", "etanercept", "2026-08-10", 28)],
            notes=[
                NoteSpec(
                    date="2026-11-24",
                    title="Dermatology Progress Note",
                    text=soap(
                        36,
                        _dev_cc_active(36),
                        [
                            _dev_topical_failure(36),
                            "History of prior etanercept therapy started in August 2026.",
                        ],
                        [_dev_active_c1(36), _dev_bsa(36, "14%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-037: Completed bio fill + negated biologic_current_use -> C4 Failed (does NOT contest prior!)
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-037",
            scenario_tag="excluded_not_currently_on_bio_with_fill",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-05-19")
            + [DispSpec("biologic", "completed", "secukinumab", "2026-07-04", 28)],
            notes=[
                NoteSpec(
                    date="2026-11-23",
                    title="Dermatology Progress Note",
                    text=soap(
                        37,
                        _dev_cc_active(37),
                        [
                            _dev_topical_failure(37),
                            "Patient is not currently on biologic therapy.",
                        ],
                        [_dev_active_c1(37), _dev_bsa(37, "15%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-038: Completed bio fill only, no biologic text in note
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-038",
            scenario_tag="excluded_bio_fill_only",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-04-22")
            + [DispSpec("biologic", "completed", "risankizumab", "2026-06-15", 84)],
            notes=[
                NoteSpec(
                    date="2026-11-22",
                    title="Dermatology Progress Note",
                    text=soap(
                        38,
                        _dev_cc_active(38),
                        [_dev_topical_failure(38)],
                        [_dev_active_c1(38), _dev_bsa(38, "18%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-039: Multiple completed bio fills + current biologic note
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-039",
            scenario_tag="excluded_current_bio_and_fill",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-03-14")
            + [
                DispSpec("biologic", "completed", "adalimumab", "2026-02-10", 28),
                DispSpec("biologic", "completed", "ixekizumab", "2026-10-11", 28),
            ],
            notes=[
                NoteSpec(
                    date="2026-11-21",
                    title="Dermatology Progress Note",
                    text=soap(
                        39,
                        _dev_cc_active(39),
                        [
                            _dev_topical_failure(39),
                            "Patient is currently on ixekizumab after prior adalimumab treatment.",
                        ],
                        [_dev_active_c1(39), _dev_bsa(39, "22%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=22.0, value_max=22.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-040: Incomplete history + completed bio fill -> C4 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-040",
            scenario_tag="excluded_incomplete_with_bio_fill",
            dispense_history_complete=False,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-05-08")
            + [DispSpec("biologic", "completed", "ustekinumab", "2026-08-01", 84)],
            notes=[
                NoteSpec(
                    date="2026-11-20",
                    title="Dermatology Progress Note",
                    text=soap(
                        40,
                        _dev_cc_active(40),
                        [
                            _dev_topical_failure(40),
                            "Previously treated with ustekinumab injections earlier this year.",
                        ],
                        [_dev_active_c1(40), _dev_bsa(40, "12%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-041: L40.0 resolved + note resolved + BSA 0%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-041",
            scenario_tag="excluded_resolved_both",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="resolved")],
            dispenses=std_topical(1, "2026-03-20"),
            notes=[
                NoteSpec(
                    date="2026-11-19",
                    title="Dermatology Progress Note",
                    text=soap(
                        41,
                        "Annual skin surveillance after remission.",
                        [_dev_topical_failure(41), _dev_bio_naive(41)],
                        [
                            "Psoriasis vulgaris has completely resolved and remains in complete remission.",
                            "Affected BSA is 0% today.",
                        ],
                        "No active cutaneous lesions; return in one year or sooner if rash recurs.",
                    ),
                )
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=0.0, value_max=0.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-042: L40.9 + low BSA 6%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-042",
            scenario_tag="excluded_l40_9_low_bsa_6",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.9")],
            dispenses=std_topical(1, "2026-09-07"),
            notes=[
                NoteSpec(
                    date="2026-11-18",
                    title="Dermatology Progress Note",
                    text=soap(
                        42,
                        _dev_cc_active(42),
                        [_dev_topical_failure(42), _dev_bio_naive(42)],
                        [_dev_active_c1(42), _dev_bsa(42, "6%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=6.0, value_max=6.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-043: L40.4 (guttate) + negated plaque psoriasis + BSA 8%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-043",
            scenario_tag="excluded_guttate_not_plaque",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.4")],
            dispenses=std_topical(1, "2026-10-02"),
            notes=[
                NoteSpec(
                    date="2026-11-17",
                    title="Dermatology Progress Note",
                    text=soap(
                        43,
                        "Evaluation of acute small teardrop papules on the trunk.",
                        [_dev_topical_failure(43), _dev_bio_naive(43)],
                        [
                            "No plaque psoriasis is present on exam; eruption is consistent with guttate dermatitis.",
                            _dev_bsa(43, "8%"),
                        ],
                        "Reassured patient regarding post-infectious guttate eruption; return in six weeks.",
                    ),
                )
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=8.0, value_max=8.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-044: L40.0 active, 0 completed topicals, topical_naive
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-044",
            scenario_tag="excluded_topical_naive_no_fill",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=[
                DispSpec("topical_psoriasis", "cancelled", "0", "2026-09-14", 30),
                DispSpec("other", "completed", "1", "2026-08-01", 90),
            ],
            notes=[
                NoteSpec(
                    date="2026-11-16",
                    title="Dermatology Progress Note",
                    text=soap(
                        44,
                        _dev_cc_active(44),
                        [
                            "Patient is topical naive and has no prior topical therapy.",
                            _dev_bio_naive(44),
                        ],
                        [_dev_active_c1(44), _dev_bsa(44, "14%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Failed",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-045: L40.0 inactive + topical_controlled
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-045",
            scenario_tag="excluded_inactive_code_topical_controlled",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="inactive")],
            dispenses=std_topical(1, "2026-09-21"),
            notes=[
                NoteSpec(
                    date="2026-11-15",
                    title="Dermatology Progress Note",
                    text=soap(
                        45,
                        _dev_cc_active(45),
                        [
                            "Disease is controlled on halobetasol 0.05% ointment with good response.",
                            _dev_bio_naive(45),
                        ],
                        [_dev_active_c1(45), _dev_bsa(45, "12%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Failed",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-046: L40.0 refuted + negated plaque psoriasis + topical_mention only (C1 Failed wins -> Exclude)
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-046",
            scenario_tag="excluded_refuted_and_negated",
            dispense_history_complete=True,
            conditions=[
                CondSpec("L40.0", clinical_status="active", verification_status="refuted"),
                CondSpec("L20.9"),
            ],
            dispenses=std_topical(1, "2026-08-11"),
            notes=[
                NoteSpec(
                    date="2026-11-14",
                    title="Dermatology Progress Note",
                    text=soap(
                        46,
                        _dev_cc_neutral(46),
                        [
                            "Pharmacy lists triamcinolone 0.1% cream on file; outcome awaits review.",
                            _dev_bio_naive(46),
                        ],
                        [
                            "Plaque psoriasis is absent on exam; biopsy confirmed atopic dermatitis.",
                            _dev_bsa(46, "10%"),
                        ],
                        "Updated dermatology diagnosis to atopic dermatitis; continue gentle moisturizers.",
                    ),
                )
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=10.0, value_max=10.0),
            c3="Unresolved",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-DEV-047: 0 completed topicals + 1 completed bio + topical_naive + prior bio
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-047",
            scenario_tag="excluded_multiple_failures",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=[
                DispSpec("biologic", "completed", "guselkumab", "2026-09-03", 56),
                DispSpec("other", "completed", "2", "2026-07-15", 90),
            ],
            notes=[
                NoteSpec(
                    date="2026-11-13",
                    title="Dermatology Progress Note",
                    text=soap(
                        47,
                        _dev_cc_active(47),
                        [
                            "Patient has never used topical therapy.",
                            "Patient previously received guselkumab injections at this clinic.",
                        ],
                        [_dev_active_c1(47), _dev_bsa(47, "15%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Failed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # ---- REMAINING review_from_screen_match: PAT-DEV-048 .. PAT-DEV-055 (8 records) ----
    # PAT-DEV-048: subject=other (spouse) -> C1 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-048",
            scenario_tag="review_other_subject_spouse",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-06"),
            notes=[
                NoteSpec(
                    date="2026-11-24",
                    title="Dermatology Progress Note",
                    text=soap(
                        48,
                        _dev_cc_neutral(48),
                        [
                            "Social note: the patient's spouse has plaque psoriasis.",
                            _dev_topical_failure(48),
                            _dev_bio_naive(48),
                        ],
                        [
                            "Chronic scaly patches appear along the forearms and lower legs; etiology remains undocumented.",
                            _dev_bsa(48, "14%"),
                        ],
                        "Advised repeat evaluation with biopsy to clarify rash diagnosis.",
                    ),
                )
            ],
            c1="Unresolved",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-049: Bare historical plaque psoriasis -> C1 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-049",
            scenario_tag="review_bare_historical_c1",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-08-25"),
            notes=[
                NoteSpec(
                    date="2026-11-23",
                    title="Dermatology Progress Note",
                    text=soap(
                        49,
                        _dev_cc_neutral(49),
                        [
                            "Past medical history includes plaque psoriasis in 2018.",
                            _dev_topical_failure(49),
                            _dev_bio_naive(49),
                        ],
                        [
                            "Residual hyperpigmented scaly patches noted across the trunk and shins.",
                            _dev_bsa(49, "15%"),
                        ],
                        "Await prior chart records to determine current disease classification.",
                    ),
                )
            ],
            c1="Unresolved",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-050: Same-date contradictory C1 (2 notes both 2026-11-26) -> C1 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-050",
            scenario_tag="review_same_date_c1_conflict",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-16"),
            notes=[
                NoteSpec(
                    date="2026-11-26",
                    title="Dermatology Progress Note",
                    text=soap(
                        50,
                        _dev_cc_active(50),
                        [_dev_topical_failure(50), _dev_bio_naive(50)],
                        [
                            "Active plaque psoriasis observed on the bilateral knees and scalp.",
                            "Current affected BSA is 16%.",
                        ],
                    ),
                ),
                NoteSpec(
                    date="2026-11-26",
                    title="Dermatopathology Addendum",
                    text=soap(
                        150,
                        "Same-day pathology review addendum.",
                        ["Reviewed punch biopsy specimen submitted from morning encounter."],
                        ["No plaque psoriasis detected on dermatopathology review."],
                        "Flagged discordance between clinical note and pathology addendum for attending reconciliation.",
                    ),
                ),
            ],
            c1="Unresolved",
            c2=GoldBSALabel(value_min=16.0, value_max=16.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-051: BSA spanning range 8–12% -> C2 Unresolved at 10%
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-051",
            scenario_tag="review_bsa_spanning_8_12",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-10-01"),
            notes=[
                NoteSpec(
                    date="2026-11-22",
                    title="Dermatology Progress Note",
                    text=soap(
                        51,
                        _dev_cc_active(51),
                        [_dev_topical_failure(51), _dev_bio_naive(51)],
                        [_dev_active_c1(51), _dev_bsa(51, "8–12%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=8.0, value_max=12.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-052: Multi-note stale BSA omission -> C2 Unresolved (missing_in_chart)
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-052",
            scenario_tag="review_stale_bsa_omitted",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-09-10"),
            notes=[
                NoteSpec(
                    date="2026-07-14",
                    title="Dermatology Progress Note",
                    text=soap(
                        152,
                        _dev_cc_active(4),
                        [_dev_topical_failure(4), _dev_bio_naive(4)],
                        [_dev_active_c1(4), "Measured BSA today is 15%."],
                    ),
                ),
                NoteSpec(
                    date="2026-11-27",
                    title="Dermatology Follow-Up Note",
                    text=soap(
                        52,
                        "Brief telephone-assisted follow-up for persistent plaques.",
                        ["Patient reports ongoing itching and scaling on extremities.", _dev_bio_naive(52)],
                        [_dev_active_c1(52), "Quantitative surface measurement was not recorded at this visit."],
                        "Schedule full-body in-person measurement at next appointment.",
                    ),
                ),
            ],
            c1="Passed",
            c2=GoldBSALabel(status_override="Unresolved"),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-053: Same-date contradictory BSA (6% vs 16%, both 2026-11-25) -> C2 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-053",
            scenario_tag="review_same_date_bsa_conflict",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-03"),
            notes=[
                NoteSpec(
                    date="2026-11-25",
                    title="Morning Dermatology Note",
                    text=soap(
                        53,
                        _dev_cc_active(53),
                        [_dev_topical_failure(53), _dev_bio_naive(53)],
                        ["Active plaque psoriasis is present over the elbows and shins.", "Affected BSA is 6%."],
                    ),
                ),
                NoteSpec(
                    date="2026-11-25",
                    title="Afternoon Attending Addendum",
                    text=soap(
                        153,
                        "Attending co-exam same day.",
                        ["Repeated full cutaneous mapping including scalp and posterior trunk."],
                        ["Active plaque psoriasis confirmed on attending exam.", "Affected BSA is 16%."],
                        "Flagged discrepant same-day surface area estimates for clinical review.",
                    ),
                ),
            ],
            c1="Passed",
            c2=GoldBSALabel(status_override="Unresolved"),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-054: topical_failure vs topical_naive conflict across 2 notes -> C3 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-054",
            scenario_tag="review_topical_failure_vs_naive",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-08-15"),
            notes=[
                NoteSpec(
                    date="2026-06-18",
                    title="Dermatology Intake Note",
                    text=soap(
                        154,
                        _dev_cc_active(0),
                        [
                            "Patient is topical-naive and has never tried topical corticosteroids.",
                            _dev_bio_naive(0),
                        ],
                        [_dev_active_c1(0), "Measured BSA today is 16%."],
                    ),
                ),
                NoteSpec(
                    date="2026-11-22",
                    title="Dermatology Follow-Up Note",
                    text=soap(
                        54,
                        _dev_cc_active(54),
                        [
                            "Patient failed prior clobetasol 0.05% ointment with inadequate response.",
                            _dev_bio_naive(54),
                        ],
                        [_dev_active_c1(54), _dev_bsa(54, "18%")],
                    ),
                ),
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Unresolved",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-DEV-055: Incomplete dispense history + biologic-naive note -> C4 Unresolved (dead-zone closure)
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-055",
            scenario_tag="review_incomplete_history_naive",
            dispense_history_complete=False,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-10-04"),
            notes=[
                NoteSpec(
                    date="2026-11-21",
                    title="Dermatology Progress Note",
                    text=soap(
                        55,
                        _dev_cc_active(55),
                        [_dev_topical_failure(55), _dev_bio_naive(55)],
                        [_dev_active_c1(55), _dev_bsa(55, "20%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=20.0, value_max=20.0),
            c3="Passed",
            c4="Unresolved",
            expected_cell_10="review_from_screen_match",
        )
    )

    # ---- REMAINING review_from_screen_exclude: PAT-DEV-056 .. PAT-DEV-060 (5 records) ----
    # PAT-DEV-056: Claim-vs-note conflict (secukinumab fill)
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-056",
            scenario_tag="review_claim_conflict_secukinumab",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-07-30")
            + [DispSpec("biologic", "completed", "secukinumab", "2026-09-22", 28)],
            notes=[
                NoteSpec(
                    date="2026-11-20",
                    title="Dermatology Progress Note",
                    text=soap(
                        56,
                        _dev_cc_active(56),
                        [
                            _dev_topical_failure(56),
                            "Patient denies prior biologic therapy and is biologic-naive; specialty shipment was refused and never received.",
                        ],
                        [_dev_active_c1(56), _dev_bsa(56, "14%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Unresolved",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    # PAT-DEV-057: L40.9 + incomplete dispense history -> C4 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-057",
            scenario_tag="review_l40_9_incomplete_history",
            dispense_history_complete=False,
            conditions=[CondSpec("L40.9")],
            dispenses=std_topical(1, "2026-09-15"),
            notes=[
                NoteSpec(
                    date="2026-11-19",
                    title="Dermatology Progress Note",
                    text=soap(
                        57,
                        _dev_cc_active(57),
                        [_dev_topical_failure(57), _dev_bio_naive(57)],
                        [_dev_active_c1(57), _dev_bsa(57, "15%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Passed",
            c4="Unresolved",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    # PAT-DEV-058: 0 completed topicals + missing topical evidence in note -> C3 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-058",
            scenario_tag="review_missing_topical_evidence",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=[
                DispSpec("topical_psoriasis", "cancelled", "1", "2026-08-08", 30),
                DispSpec("other", "completed", "3", "2026-09-02", 90),
            ],
            notes=[
                NoteSpec(
                    date="2026-11-18",
                    title="Dermatology Progress Note",
                    text=soap(
                        58,
                        _dev_cc_active(58),
                        [
                            "Patient transferred recently and prior ointment history is unavailable in the chart.",
                            _dev_bio_naive(58),
                        ],
                        [_dev_active_c1(58), _dev_bsa(58, "18%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Unresolved",
            c4="Passed",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    # PAT-DEV-059: L40.0 inactive + missing BSA in single note -> C2 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-059",
            scenario_tag="review_inactive_code_missing_bsa",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="inactive")],
            dispenses=std_topical(1, "2026-09-29"),
            notes=[
                NoteSpec(
                    date="2026-11-17",
                    title="Dermatology Progress Note",
                    text=soap(
                        59,
                        _dev_cc_active(59),
                        [_dev_topical_failure(59), _dev_bio_naive(59)],
                        [
                            _dev_active_c1(59),
                            "Full-body percentage extent was not documented during this brief visit.",
                        ],
                        "Record full-body extent mapping at next in-person appointment.",
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(status_override="Unresolved"),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    # PAT-DEV-060: L40.0 refuted + uncertain biologic exposure -> C4 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-DEV-060",
            scenario_tag="review_uncertain_biologic_exposure",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="active", verification_status="refuted")],
            dispenses=std_topical(1, "2026-08-20"),
            notes=[
                NoteSpec(
                    date="2026-11-16",
                    title="Dermatology Progress Note",
                    text=soap(
                        600,
                        _dev_cc_active(0),
                        [
                            _dev_topical_failure(0),
                            "It is unclear whether the patient ever received prior biologic therapy at an outside clinic.",
                        ],
                        [_dev_active_c1(0), _dev_bsa(0, "12%")],
                    ),
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Passed",
            c4="Unresolved",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    specs.sort(key=lambda s: s.patient_id)
    assert len(specs) == 60, f"Expected 60 dev specs, got {len(specs)}"
    return specs


def _build_holdout_specs(names: list[str]) -> list[CaseSpec]:
    specs: list[CaseSpec] = []

    def std_topical(n: int = 1, base_day: str = "2026-09-12") -> list[DispSpec]:
        d0 = date.fromisoformat(base_day)
        return [
            DispSpec(
                med_class="topical_psoriasis",
                status="completed",
                drug_key=str((i + 1) % len(TOPICAL_DRUGS)),
                when=(d0 - timedelta(days=40 * i)).isoformat(),
                days_supply=30,
            )
            for i in range(n)
        ]

    def letter(
        idx: int,
        ndate: str,
        reason: str,
        narrative: list[str],
        exam: list[str],
        tx: list[str],
        imp: str | None = None,
    ) -> NoteSpec:
        author = HOLDOUT_AUTHORS[idx % len(HOLDOUT_AUTHORS)]
        clinic = HOLDOUT_CLINICS[idx % len(HOLDOUT_CLINICS)]
        pname = names[idx]
        text = _build_holdout_letter(
            idx=idx,
            patient_name=pname,
            note_date=ndate,
            author=author,
            clinic=clinic,
            reason=reason,
            narrative=narrative,
            exam=exam,
            therapeutics=tx,
            impression=imp or _holdout_impression(idx),
        )
        return NoteSpec(
            date=ndate,
            title="Dermatology Consultation Letter",
            text=text,
            author=author,
        )

    # 1..4: matched_both
    # PAT-HOLD-001
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-001",
            scenario_tag="holdout_matched_standard",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-10"),
            notes=[
                letter(
                    0,
                    "2026-11-28",
                    "Specialty evaluation of longstanding cutaneous plaques",
                    [_holdout_active_c1(0)],
                    [_holdout_bsa(0, "14 percent")],
                    [_holdout_topical_failure(0), _holdout_bio_naive(0)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-HOLD-002: exact cutoff 10%
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-002",
            scenario_tag="holdout_matched_exact_10",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-09-24"),
            notes=[
                letter(
                    1,
                    "2026-11-27",
                    "Second opinion regarding chronic extensor scaling",
                    [_holdout_active_c1(1)],
                    [_holdout_bsa(1, "10%")],
                    [_holdout_topical_failure(1), _holdout_bio_naive(1)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=10.0, value_max=10.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-HOLD-003: cancelled biologic ignored + range 12 to 15%
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-003",
            scenario_tag="holdout_matched_cancelled_bio_range",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-08-29")
            + [DispSpec("biologic", "cancelled", "guselkumab", "2026-10-06", 56)],
            notes=[
                letter(
                    2,
                    "2026-11-26",
                    "Outpatient dermatology transfer of care",
                    [_holdout_active_c1(2)],
                    [_holdout_bsa(2, "12 to 15%")],
                    [_holdout_topical_failure(2), _holdout_bio_naive(2)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=12.0, value_max=15.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # PAT-HOLD-004: 2 notes — older failed mometasone (8%), newer stable on calcipotriene (21%) -> failure wins
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-004",
            scenario_tag="holdout_matched_failure_beats_controlled",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(2, "2026-10-14"),
            notes=[
                letter(
                    3,
                    "2026-06-11",
                    "Initial referral for persistent hyperkeratotic lesions",
                    [_holdout_active_c1(3)],
                    [_holdout_bsa(3, "8%")],
                    [
                        "The referred chart documents refractory plaques on mometasone furoate cream.",
                        _holdout_bio_naive(3),
                    ],
                ),
                letter(
                    3,
                    "2026-11-25",
                    "Follow-up consultation for broader cutaneous distribution",
                    [
                        "At this follow-up consultation, active plaque psoriasis remains evident along the dorsal forearms, abdomen, and lower legs."
                    ],
                    ["During today's follow-up, estimated body surface area is 21%."],
                    [
                        "The patient reports symptoms currently remain stable on calcipotriene ointment maintenance.",
                        "Chart review reaffirms no prior biologic therapy since the June visit.",
                    ],
                ),
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=21.0, value_max=21.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="matched_both",
        )
    )

    # 5..6: added_by_notes
    # PAT-HOLD-005: L40.9 active
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-005",
            scenario_tag="holdout_added_l40_9",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.9")],
            dispenses=std_topical(1, "2026-09-02"),
            notes=[
                letter(
                    4,
                    "2026-11-24",
                    "Diagnostic classification of diffuse skin plaques",
                    [_holdout_active_c1(4)],
                    [_holdout_bsa(4, "17%")],
                    [_holdout_topical_failure(4), _holdout_bio_naive(4)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=17.0, value_max=17.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # PAT-HOLD-006: L40.0 inactive + entered-in-error biologic ignored
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-006",
            scenario_tag="holdout_added_inactive_eie_bio",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0", clinical_status="inactive")],
            dispenses=std_topical(1, "2026-08-17")
            + [DispSpec("biologic", "entered-in-error", "etanercept", "2026-09-10", 28)],
            notes=[
                letter(
                    5,
                    "2026-11-23",
                    "Re-establishment of specialty care for widespread scaling",
                    [_holdout_active_c1(5)],
                    [_holdout_bsa(5, "24%")],
                    [_holdout_topical_failure(5), _holdout_bio_naive(5)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=24.0, value_max=24.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="added_by_notes",
        )
    )

    # 7..11: removed_by_notes
    # PAT-HOLD-007: Direct negation
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-007",
            scenario_tag="holdout_removed_negated_c1",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0"), CondSpec("L28.0")],
            dispenses=std_topical(1, "2026-08-22"),
            notes=[
                letter(
                    6,
                    "2026-11-22",
                    "Clarification of thickened pruritic skin patches",
                    [
                        "Our dermatopathology consultation found no evidence of plaque psoriasis, confirming lichen simplex chronicus instead."
                    ],
                    [_holdout_bsa(6, "12%")],
                    [_holdout_topical_failure(6), _holdout_bio_naive(6)],
                    "Diagnostic conclusion supports lichen simplex chronicus with no indication of psoriatic disease.",
                )
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=12.0, value_max=12.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-HOLD-008: Resolved disease + BSA 0%
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-008",
            scenario_tag="holdout_removed_resolved_c1",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-04-14"),
            notes=[
                letter(
                    7,
                    "2026-11-21",
                    "Annual consultation following sustained skin clearing",
                    [
                        "Comprehensive inspection demonstrates that psoriasis vulgaris is in complete remission and fully resolved."
                    ],
                    ["During today's consultation, estimated body surface area is 0%."],
                    [_holdout_topical_failure(7), _holdout_bio_naive(7)],
                    "The patient remains clinically clear with routine annual preventive follow-up advised.",
                )
            ],
            c1="Failed",
            c2=GoldBSALabel(value_min=0.0, value_max=0.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-HOLD-009: Low BSA 6%
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-009",
            scenario_tag="holdout_removed_low_bsa_6",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-19"),
            notes=[
                letter(
                    8,
                    "2026-11-20",
                    "Assessment of localized extensor lesions",
                    [_holdout_active_c1(8)],
                    [_holdout_bsa(8, "6%")],
                    [_holdout_topical_failure(8), _holdout_bio_naive(8)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=6.0, value_max=6.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-HOLD-010: Topical controlled only
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-010",
            scenario_tag="holdout_removed_topical_controlled",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-27"),
            notes=[
                letter(
                    9,
                    "2026-11-19",
                    "Periodic dermatology review of maintenance therapy",
                    [_holdout_active_c1(9)],
                    [_holdout_bsa(9, "15%")],
                    [
                        "Cutaneous symptoms are responding well on triamcinolone acetonide cream and remain well-controlled.",
                        _holdout_bio_naive(9),
                    ],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Failed",
            c4="Passed",
            expected_cell_10="removed_by_notes",
        )
    )

    # PAT-HOLD-011: Prior ustekinumab office samples + incomplete history -> C4 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-011",
            scenario_tag="holdout_removed_office_samples_incomplete",
            dispense_history_complete=False,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-08-08"),
            notes=[
                letter(
                    10,
                    "2026-11-18",
                    "Consultation for ongoing systemic treatment planning",
                    [_holdout_active_c1(10)],
                    [_holdout_bsa(10, "18%")],
                    [
                        _holdout_topical_failure(10),
                        "The referring physician confirmed that the patient previously received ustekinumab office samples before relocating.",
                    ],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="removed_by_notes",
        )
    )

    # 12..15: excluded_both
    # PAT-HOLD-012: Completed bio fill + negated biologic_current_use -> C4 Failed
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-012",
            scenario_tag="holdout_excluded_not_presently_on_bio",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-05-11")
            + [DispSpec("biologic", "completed", "adalimumab", "2026-07-09", 28)],
            notes=[
                letter(
                    11,
                    "2026-11-17",
                    "Specialty consult after lapse in outpatient visits",
                    [_holdout_active_c1(11)],
                    [_holdout_bsa(11, "14%")],
                    [
                        _holdout_topical_failure(11),
                        "At the time of consultation, the patient is not presently taking biologic therapy.",
                    ],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-HOLD-013: Completed tildrakizumab fill + note confirms prior use
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-013",
            scenario_tag="holdout_excluded_bio_confirmed",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-04-04")
            + [DispSpec("biologic", "completed", "tildrakizumab", "2026-08-21", 84)],
            notes=[
                letter(
                    12,
                    "2026-11-16",
                    "Follow-up consultation for refractory cutaneous plaques",
                    [_holdout_active_c1(12)],
                    [_holdout_bsa(12, "19%")],
                    [
                        _holdout_topical_failure(12),
                        "External records verify previous tildrakizumab therapy administered earlier this year.",
                    ],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=19.0, value_max=19.0),
            c3="Passed",
            c4="Failed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-HOLD-014: 0 completed topicals + topical_naive
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-014",
            scenario_tag="holdout_excluded_topical_naive",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=[DispSpec("other", "completed", "4", "2026-08-14", 90)],
            notes=[
                letter(
                    13,
                    "2026-11-15",
                    "Initial specialist evaluation of untreated skin plaques",
                    [_holdout_active_c1(13)],
                    [_holdout_bsa(13, "13%")],
                    [
                        "The referred individual has never tried topical therapy and remains topical-naive.",
                        _holdout_bio_naive(13),
                    ],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=13.0, value_max=13.0),
            c3="Failed",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # PAT-HOLD-015: L40.9 + low non-spanning range 4–7%
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-015",
            scenario_tag="holdout_excluded_l40_9_range_4_7",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.9")],
            dispenses=std_topical(1, "2026-09-08"),
            notes=[
                letter(
                    14,
                    "2026-11-14",
                    "Consultative check of mild patchy scaling",
                    [_holdout_active_c1(14)],
                    [_holdout_bsa(14, "4–7%")],
                    [_holdout_topical_failure(14), _holdout_bio_naive(14)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=4.0, value_max=7.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="excluded_both",
        )
    )

    # 16..18: review_from_screen_match
    # PAT-HOLD-016: Diagnostic uncertainty
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-016",
            scenario_tag="holdout_review_uncertain_c1",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-09-14"),
            notes=[
                letter(
                    15,
                    "2026-11-24",
                    "Diagnostic opinion for ambiguous scaly eruption",
                    [
                        "Based on the referral photographs and limited biopsy, chronic plaque psoriasis cannot be excluded and remains uncertain pending repeat pathology."
                    ],
                    [_holdout_bsa(15, "14%")],
                    [_holdout_topical_failure(15), _holdout_bio_naive(15)],
                    "Diagnostic certainty requires an additional punch biopsy before confirming final classification.",
                )
            ],
            c1="Unresolved",
            c2=GoldBSALabel(value_min=14.0, value_max=14.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-HOLD-017: Spanning BSA range 8 to 12%
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-017",
            scenario_tag="holdout_review_spanning_8_12",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-10-03"),
            notes=[
                letter(
                    16,
                    "2026-11-23",
                    "Referral assessment of borderline plaque extent",
                    [_holdout_active_c1(16)],
                    [_holdout_bsa(16, "8 to 12%")],
                    [_holdout_topical_failure(16), _holdout_bio_naive(16)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=8.0, value_max=12.0),
            c3="Passed",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # PAT-HOLD-018: Topical mention only (no response documented)
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-018",
            scenario_tag="holdout_review_topical_mention",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-10-10"),
            notes=[
                letter(
                    17,
                    "2026-11-22",
                    "Consultation for longitudinal therapy review",
                    [_holdout_active_c1(17)],
                    [_holdout_bsa(17, "16%")],
                    [
                        "The referral medication roster includes triamcinolone acetonide cream; clinical efficacy awaits follow-up evaluation.",
                        _holdout_bio_naive(17),
                    ],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=16.0, value_max=16.0),
            c3="Unresolved",
            c4="Passed",
            expected_cell_10="review_from_screen_match",
        )
    )

    # 19..20: review_from_screen_exclude
    # PAT-HOLD-019: Claim-vs-note conflict (brodalumab fill)
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-019",
            scenario_tag="holdout_review_claim_conflict",
            dispense_history_complete=True,
            conditions=[CondSpec("L40.0")],
            dispenses=std_topical(1, "2026-07-18")
            + [DispSpec("biologic", "completed", "brodalumab", "2026-09-16", 28)],
            notes=[
                letter(
                    18,
                    "2026-11-21",
                    "Medication reconciliation and dermatology consultation",
                    [_holdout_active_c1(18)],
                    [_holdout_bsa(18, "15%")],
                    [
                        _holdout_topical_failure(18),
                        "During today's intake interview, the patient reported having never received any biologic therapy and remains biologic-naive.",
                    ],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=15.0, value_max=15.0),
            c3="Passed",
            c4="Unresolved",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    # PAT-HOLD-020: L40.9 + incomplete dispense history -> C4 Unresolved
    specs.append(
        CaseSpec(
            patient_id="PAT-HOLD-020",
            scenario_tag="holdout_review_incomplete_history",
            dispense_history_complete=False,
            conditions=[CondSpec("L40.9")],
            dispenses=std_topical(1, "2026-09-05"),
            notes=[
                letter(
                    19,
                    "2026-11-20",
                    "Out-of-state transfer consultation",
                    [_holdout_active_c1(19)],
                    [_holdout_bsa(19, "18%")],
                    [_holdout_topical_failure(19), _holdout_bio_naive(19)],
                )
            ],
            c1="Passed",
            c2=GoldBSALabel(value_min=18.0, value_max=18.0),
            c3="Passed",
            c4="Unresolved",
            expected_cell_10="review_from_screen_exclude",
        )
    )

    assert len(specs) == 20, f"Expected 20 holdout specs, got {len(specs)}"
    return specs


def _generate_demographics(
    count: int,
    female_given: list[str],
    male_given: list[str],
    family_names: list[str],
    rng: random.Random,
) -> list[tuple[str, str, str, str, str]]:
    """Return list of (full_name, given, family, gender, birth_date)."""
    fam = list(family_names)
    rng.shuffle(fam)
    fg = list(female_given)
    mg = list(male_given)
    rng.shuffle(fg)
    rng.shuffle(mg)

    out: list[tuple[str, str, str, str, str]] = []
    fi = 0
    mi = 0
    for i in range(count):
        gender = "female" if i % 2 == 0 else "male"
        if gender == "female":
            given = fg[fi % len(fg)]
            fi += 1
        else:
            given = mg[mi % len(mg)]
            mi += 1
        family = fam[i]
        age = rng.randint(24, 76)
        # Keep birth month in Jan..Oct so age is invariant across Nov-Dec 2026.
        month = rng.randint(1, 10)
        day = rng.randint(1, 28)
        birth_year = REF_DATE.year - age
        birth_date = f"{birth_year:04d}-{month:02d}-{day:02d}"
        out.append((f"{given} {family}", given, family, gender, birth_date))
    return out


def _spec_to_bundle(
    spec: CaseSpec,
    demo: tuple[str, str, str, str, str],
    authors: list[str],
    idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    full_name, given, family, gender, birth_date = demo
    if spec.gender:
        gender = spec.gender

    entries: list[dict[str, Any]] = []

    def add_entry(resource: dict[str, Any]) -> None:
        entries.append(
            {
                "fullUrl": f"https://cohort-lens.example/fhir/{resource['resourceType']}/{resource['id']}",
                "resource": resource,
            }
        )

    add_entry(
        {
            "resourceType": "Patient",
            "id": spec.patient_id,
            "name": [
                {
                    "use": "official",
                    "text": full_name,
                    "family": family,
                    "given": [given],
                }
            ],
            "gender": gender,
            "birthDate": birth_date,
        }
    )

    cond_list = list(spec.conditions)
    if spec.extra_comorbidity and idx % 3 == 0:
        extra_code = ["I10", "E78.5", "J30.9"][(idx // 3) % 3]
        if all(c.code != extra_code for c in cond_list):
            cond_list.append(CondSpec(extra_code, recorded_date="2023-04-12"))

    for ci, cond in enumerate(cond_list, start=1):
        rec_date = cond.recorded_date or f"{rng.randint(2019, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        res: dict[str, Any] = {
            "resourceType": "Condition",
            "id": f"COND-{spec.patient_id}-{ci:02d}",
            "clinicalStatus": {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": cond.clinical_status,
                    }
                ]
            },
            "code": {
                "coding": [
                    {
                        "system": ICD10CM_SYSTEM,
                        "code": cond.code,
                        "display": CONDITION_DISPLAYS.get(cond.code, cond.code),
                    }
                ],
                "text": CONDITION_DISPLAYS.get(cond.code, cond.code),
            },
            "subject": {"reference": f"Patient/{spec.patient_id}"},
            "recordedDate": rec_date,
        }
        if cond.verification_status is not None:
            res["verificationStatus"] = {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                        "code": cond.verification_status,
                    }
                ]
            }
        add_entry(res)

    disp_list = list(spec.dispenses)
    if spec.extra_other_med:
        disp_list.append(
            DispSpec("other", "completed", str(idx % len(OTHER_DRUGS)), "2026-08-04", 90)
        )

    for di, disp in enumerate(disp_list, start=1):
        if disp.med_class == "topical_psoriasis":
            t_idx = int(disp.drug_key) if disp.drug_key and disp.drug_key.isdigit() else (idx + di)
            med_name, rx_code = TOPICAL_DRUGS[t_idx % len(TOPICAL_DRUGS)]
        elif disp.med_class == "biologic":
            key = disp.drug_key or "adalimumab"
            med_name, rx_code = BIOLOGIC_DRUGS[key]
        else:
            o_idx = int(disp.drug_key) if disp.drug_key and disp.drug_key.isdigit() else (idx + di)
            med_name, rx_code = OTHER_DRUGS[o_idx % len(OTHER_DRUGS)]

        when = disp.when or "2026-09-15"
        add_entry(
            {
                "resourceType": "MedicationDispense",
                "id": f"DISP-{spec.patient_id}-{di:02d}",
                "extension": [{"url": MED_CLASS_EXT_URL, "valueCode": disp.med_class}],
                "status": disp.status,
                "medicationCodeableConcept": {
                    "coding": [
                        {
                            "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                            "code": rx_code,
                            "display": med_name,
                        }
                    ],
                    "text": med_name,
                },
                "subject": {"reference": f"Patient/{spec.patient_id}"},
                "whenHandedOver": when,
                "daysSupply": {
                    "value": disp.days_supply,
                    "unit": "d",
                    "system": "http://unitsofmeasure.org",
                    "code": "d",
                },
            }
        )

    for ni, note in enumerate(spec.notes, start=1):
        clean_text = note.text.replace("\r\n", "\n").replace("\r", "\n")
        assert "\r" not in clean_text
        assert all(ord(ch) <= 0xFFFF for ch in clean_text), (
            f"Non-BMP char found in {spec.patient_id} note {ni}"
        )
        encoded = base64.b64encode(clean_text.encode("utf-8")).decode("ascii")
        author = note.author or authors[(idx + ni - 1) % len(authors)]
        add_entry(
            {
                "resourceType": "DocumentReference",
                "id": f"NOTE-{spec.patient_id}-{ni:02d}",
                "status": "current",
                "type": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": "11506-3",
                            "display": "Progress note",
                        }
                    ],
                    "text": note.title,
                },
                "subject": {"reference": f"Patient/{spec.patient_id}"},
                "date": note.date,
                "author": [{"display": author}],
                "description": note.title,
                "content": [
                    {
                        "attachment": {
                            "contentType": "text/plain; charset=utf-8",
                            "language": "en",
                            "data": encoded,
                            "title": note.title,
                        }
                    }
                ],
            }
        )

    return {
        "resourceType": "Bundle",
        "id": f"bundle-{spec.patient_id}",
        "type": "collection",
        "extension": [
            {
                "url": DISPENSE_COMPLETE_EXT_URL,
                "valueBoolean": spec.dispense_history_complete,
            }
        ],
        "entry": entries,
    }


def _eval_gold(label: GoldRecordLabel, bsa_cutoff: int) -> Decision:
    b = label.c2_latest_bsa
    if b.status_override is not None:
        c2: CriterionStatus = b.status_override
    elif b.value_min is not None and b.value_max is not None:
        if b.value_min >= bsa_cutoff:
            c2 = "Passed"
        elif b.value_max < bsa_cutoff:
            c2 = "Failed"
        else:
            c2 = "Unresolved"
    else:
        c2 = "Unresolved"

    statuses = (
        label.c1_active_plaque_psoriasis,
        c2,
        label.c3_prior_topical_failure,
        label.c4_no_prior_biologic,
    )
    if "Failed" in statuses:
        return "Exclude"
    if "Unresolved" in statuses:
        return "Review"
    return "Match"


def _normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9%\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_sentences(text: str) -> set[str]:
    parts: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts.append(line)
        for seg in re.split(r"(?<=[.!?])\s+", line):
            if seg.strip():
                parts.append(seg.strip())
        for seg in re.split(r"[.!?]+", line):
            if seg.strip():
                parts.append(seg.strip())
    return {norm for p in parts if (norm := _normalize_text(p)) and len(norm) >= 4}


def _clean_json_dir(directory: Path, pattern: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for existing in directory.glob(pattern):
        existing.unlink()


def generate_all() -> None:
    dev_rng = random.Random(DEV_SEED)
    hold_rng = random.Random(HOLDOUT_SEED)

    # Disjointness sanity checks on name/author pools.
    assert not (set(DEV_FEMALE_GIVEN) & set(HOLDOUT_FEMALE_GIVEN))
    assert not (set(DEV_MALE_GIVEN) & set(HOLDOUT_MALE_GIVEN))
    assert not (set(DEV_FAMILY) & set(HOLDOUT_FAMILY))
    assert not (set(DEV_AUTHORS) & set(HOLDOUT_AUTHORS))

    dev_demos = _generate_demographics(
        60, DEV_FEMALE_GIVEN, DEV_MALE_GIVEN, DEV_FAMILY, dev_rng
    )
    hold_demos = _generate_demographics(
        20, HOLDOUT_FEMALE_GIVEN, HOLDOUT_MALE_GIVEN, HOLDOUT_FAMILY, hold_rng
    )
    assert len({d[0] for d in dev_demos}) == 60
    assert len({d[0] for d in hold_demos}) == 20
    assert not ({d[0] for d in dev_demos} & {d[0] for d in hold_demos})

    dev_specs = _build_dev_specs()
    hold_specs = _build_holdout_specs([d[0] for d in hold_demos])

    _clean_json_dir(DEV_DIR, "*.json")
    _clean_json_dir(HOLDOUT_DIR, "*.json")

    dev_labels: dict[str, GoldRecordLabel] = {}
    hold_labels: dict[str, GoldRecordLabel] = {}
    dev_sentences: set[str] = set()
    hold_sentences: set[str] = set()

    dev_parsed = []
    for idx, (spec, demo) in enumerate(zip(dev_specs, dev_demos, strict=True)):
        bundle = _spec_to_bundle(spec, demo, DEV_AUTHORS, idx, dev_rng)
        out_path = DEV_DIR / f"{spec.patient_id}.json"
        out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        record = parse_fhir_bundle(bundle)
        dev_parsed.append(record)
        for note in record.notes:
            dev_sentences.update(_extract_sentences(note.text))
        label = GoldRecordLabel(
            patient_id=spec.patient_id,
            scenario_tag=spec.scenario_tag,
            c1_active_plaque_psoriasis=spec.c1,
            c2_latest_bsa=spec.c2,
            c3_prior_topical_failure=spec.c3,
            c4_no_prior_biologic=spec.c4,
        )
        dev_labels[spec.patient_id] = label
        if spec.expected_cell_10 is not None:
            cell, _ = get_compare_cell(run_baseline(record).decision, _eval_gold(label, 10))
            assert cell == spec.expected_cell_10, (
                f"{spec.patient_id}: expected cell {spec.expected_cell_10} at 10%, got {cell}"
            )

    hold_parsed = []
    for idx, (spec, demo) in enumerate(zip(hold_specs, hold_demos, strict=True)):
        bundle = _spec_to_bundle(spec, demo, HOLDOUT_AUTHORS, idx, hold_rng)
        out_path = HOLDOUT_DIR / f"{spec.patient_id}.json"
        out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        record = parse_fhir_bundle(bundle)
        hold_parsed.append(record)
        for note in record.notes:
            hold_sentences.update(_extract_sentences(note.text))
        label = GoldRecordLabel(
            patient_id=spec.patient_id,
            scenario_tag=spec.scenario_tag,
            c1_active_plaque_psoriasis=spec.c1,
            c2_latest_bsa=spec.c2,
            c3_prior_topical_failure=spec.c3,
            c4_no_prior_biologic=spec.c4,
        )
        hold_labels[spec.patient_id] = label
        if spec.expected_cell_10 is not None:
            cell, _ = get_compare_cell(run_baseline(record).decision, _eval_gold(label, 10))
            assert cell == spec.expected_cell_10, (
                f"{spec.patient_id}: expected cell {spec.expected_cell_10} at 10%, got {cell}"
            )

    dev_label_file = GoldLabelFile(
        dataset_version=DATASET_VERSION,
        split="dev_60",
        seed=DEV_SEED,
        records=dev_labels,
    )
    hold_label_file = GoldLabelFile(
        dataset_version=DATASET_VERSION,
        split="holdout_20",
        seed=HOLDOUT_SEED,
        records=hold_labels,
    )
    (DATA_DIR / "labels_dev.json").write_text(
        dev_label_file.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "labels_holdout.json").write_text(
        hold_label_file.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    # Verify zero verbatim normalized sentence overlap between dev_60 and holdout_20.
    overlap = sorted(dev_sentences & hold_sentences)
    assert not overlap, f"Found {len(overlap)} overlapping normalized sentences: {overlap[:10]}"

    # Verify no holdout patient name appears anywhere in dev notes.
    all_dev_text = "\n".join(n.text for r in dev_parsed for n in r.notes)
    for d in hold_demos:
        assert d[0] not in all_dev_text, f"Holdout name leaked into dev: {d[0]}"
    assert "PAT-HOLD" not in all_dev_text

    # Verify required hero sentences verbatim.
    dev_by_id = {r.patient_id: r for r in dev_parsed}
    hero_checks = {
        "PAT-DEV-001": "Plaque psoriasis was ruled out.",
        "PAT-DEV-002": "Plaque psoriasis cannot be ruled out.",
        "PAT-DEV-003": "Failed prior adalimumab starter samples from outside clinic.",
        "PAT-DEV-004": "Strictly biologic-naive; prior authorization was canceled and never dispensed.",
        "PAT-DEV-006": "Plaque psoriasis is resolved; skin clear, BSA 0%.",
    }
    for pid, quote in hero_checks.items():
        combined = "\n".join(n.text for n in dev_by_id[pid].notes)
        assert quote in combined, f"Missing required hero quote in {pid}: {quote}"

    # Verify dispense dates within trailing 12 months (2025-12-01 .. 2026-12-01).
    for rec in dev_parsed + hold_parsed:
        for disp in rec.dispenses:
            if disp.when_handed_over:
                d = date.fromisoformat(disp.when_handed_over[:10])
                assert date(2025, 12, 1) <= d <= REF_DATE, (
                    f"{rec.patient_id} dispense date out of range: {d}"
                )

    # Print distributions across all 4 BSA cutoffs & enforce Review <= 40% at 10%.
    for split_name, records, labels in [
        ("dev_60", dev_parsed, dev_labels),
        ("holdout_20", hold_parsed, hold_labels),
    ]:
        print(f"\n=== {split_name} (n={len(records)}) ===")
        for cutoff in VALID_BSA_CUTOFFS:
            cell_counts: Counter[str] = Counter()
            gold_counts: Counter[str] = Counter()
            for rec in records:
                struct_dec = run_baseline(rec).decision
                gold_dec = _eval_gold(labels[rec.patient_id], cutoff)
                cell, _ = get_compare_cell(struct_dec, gold_dec)
                cell_counts[cell] += 1
                gold_counts[gold_dec] += 1
            review_share = gold_counts["Review"] / len(records)
            if cutoff == 10:
                assert review_share <= 0.40, (
                    f"{split_name} gold Review share {review_share:.2%} exceeds 40% at 10%"
                )
                for key, _, _ in COMPARE_CELL_ORDER:
                    assert cell_counts[key] >= 1, (
                        f"{split_name} missing cell {key} at bsa=10"
                    )
            cells_str = ", ".join(
                f"{key}={cell_counts[key]}" for key, _, _ in COMPARE_CELL_ORDER
            )
            print(
                f"  BSA>={cutoff:2d}% | Gold M={gold_counts['Match']:2d} "
                f"E={gold_counts['Exclude']:2d} R={gold_counts['Review']:2d} "
                f"({review_share:5.1%}) | {cells_str}"
            )

    print(
        f"\nOverlap check PASSED: 0 verbatim normalized sentences shared "
        f"(dev={len(dev_sentences)}, holdout={len(hold_sentences)})."
    )


if __name__ == "__main__":
    generate_all()
