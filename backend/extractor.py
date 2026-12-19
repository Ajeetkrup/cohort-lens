"""Stage 1: Deterministic candidate span extraction with exact character offsets.

Extracts candidate spans for the 4 Cohort Lens eligibility criteria using ONLY
the 8 specification SpanType subtypes. Every returned CandidateSpan satisfies:
    note.text[span.char_start:span.char_end] == span.exact_quote
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.schemas import (
    CandidateSpan,
    CriterionKey,
    ParsedNote,
    ParsedPatientRecord,
    SpanType,
)

# Abbreviations that should not trigger sentence splits when followed by a period.
_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[/])("
    r"dr|mr|mrs|ms|prof|jr|sr|vs|approx|ca|est|e\.g|i\.e|etc|st|no|ref|pt|hx|fhx|pmh|"
    r"dx|tx|rx|wk|wks|mo|mos|yr|yrs|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"mg|mcg|ml|cm|mm|min|max|b\.i\.d|t\.i\.d|q\.i\.d|q\.d|p\.r\.n|r/o|inc|dept|hosp|"
    r"fig|vol|al|u\.s"
    r")\.$",
    re.IGNORECASE,
)

# Clause delimiters that prevent negation/subject/time cues from bleeding across clauses.
_CLAUSE_SPLIT_RE = re.compile(
    r";+"
    r"|,?\s+(?=\b(?:but|however|though|although|whereas|while|yet)\b)"
    r"|,\s+(?=(?:today|now|currently|presently|previously|formerly|earlier|at\s+today|at\s+this\s+visit|on\s+exam|bsa\b|body\s+surface\s+area\b))",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Criterion 1: active_plaque_psoriasis -> plaque_psoriasis
# ---------------------------------------------------------------------------
_PLAQUE_MOD = (
    r"(?:(?:chronic|active|recurrent|persistent|stable|residual|classic|"
    r"widespread|generalized|localized|well-demarcated|erythematous|scaly|"
    r"mild(?:-to-moderate)?|moderate(?:-to-severe)?|severe)\s+){0,2}"
)
_PLAQUE_DISEASE_RE = re.compile(
    rf"\b{_PLAQUE_MOD}(?:plaque(?:-type)?\s+psoriasis|psoriasis\s+vulgaris|psoriatic\s+plaques?)\b",
    re.IGNORECASE,
)
_SKIN_CLEAR_RE = re.compile(
    r"\b(?:"
    r"skin\s+(?:is\s+|appears\s+|remains\s+)?(?:completely\s+|entirely\s+|fully\s+)?clear(?:ed)?"
    r"|complete\s+(?:skin\s+)?(?:clearance|remission)"
    r"|total\s+(?:skin\s+)?clearance"
    r")\b",
    re.IGNORECASE,
)
_PSORIASIS_CONTEXT_RE = re.compile(r"\bpsoria", re.IGNORECASE)

_RESOLVED_POS_RE = re.compile(
    r"\b(?:"
    r"resolved"
    r"|resolution\s+of"
    r"|complete(?:ly)?\s+clear(?:ed)?"
    r"|entirely\s+clear(?:ed)?"
    r"|fully\s+clear(?:ed)?"
    r"|cleared\s+completely"
    r"|skin\s+(?:is\s+|remains\s+|appears\s+)?(?:completely\s+|entirely\s+|fully\s+)?clear(?:ed)?"
    r"|in\s+(?:complete\s+|full\s+)?remission"
    r"|complete\s+(?:skin\s+)?(?:remission|clearance)"
    r"|total\s+(?:skin\s+)?clearance"
    r"|full\s+remission"
    r"|no\s+residual\s+(?:psoriatic\s+|plaque\s+)?(?:plaques?|lesions?|disease)"
    r"|has\s+cleared"
    r"|have\s+cleared"
    r"|is\s+clear\s+of\s+(?:plaques?|psoriasis|lesions?)"
    r")\b",
    re.IGNORECASE,
)
_RESOLVED_NEG_GUARD_RE = re.compile(
    r"\b(?:"
    r"unresolved"
    r"|(?:not|never|incompletely|partially)\s+(?:been\s+)?(?:resolved|clear|cleared|in\s+remission)"
    r"|failed\s+to\s+(?:resolve|clear)"
    r"|(?:has|have|did)\s+not\s+(?:resolve|resolved|clear|cleared)"
    r"|incomplete\s+(?:resolution|remission|clearance)"
    r"|partial\s+(?:resolution|remission|clearance)"
    r")\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Criterion 2: current_bsa -> bsa_measurement
# ---------------------------------------------------------------------------
_BSA_KW = (
    r"\b(?:"
    r"(?:affected|involved|total|current|estimated|measured|approx\.?|approximate)\s+"
    r"(?:BSA|body\s+surface\s+area|surface\s+area)"
    r"|BSA"
    r"|body\s+surface\s+area(?:\s+(?:involvement|affected|involved))?"
    r"|surface\s+area\s+(?:involvement|affected|involved)"
    r")\b"
)
_BSA_CONN = (
    r"(?:\s*[:=]\s*|\s+)"
    r"(?:(?:is|was|are|were|remains|remained|measures|measured|estimated|recorded|"
    r"documented|reported|currently|now|today|previously|formerly|earlier|still|"
    r"only|at|of|equals|involvement|involved|affected|to\s+be|appears|roughly|"
    r"about|around|approximately|approx\.?|near(?:ly)?)\s+){0,5}"
    r"(?:[~≈]\s*)?"
)
_BSA_APPROX = r"(?:(?:approximately|approx\.?|about|around|roughly|near(?:ly)?)\s+|[~≈]\s*)?"
_PCT = r"(?:%|percent\b)"
_NUM = r"\d{1,3}(?:\.\d+)?"

_BSA_RANGE_BETWEEN_RE = re.compile(
    rf"{_BSA_KW}{_BSA_CONN}\bbetween\s+(?P<v1>{_NUM})\s*(?:{_PCT})?\s+and\s+(?P<v2>{_NUM})\s*{_PCT}",
    re.IGNORECASE,
)
_BSA_RANGE_RE = re.compile(
    rf"{_BSA_KW}{_BSA_CONN}(?P<v1>{_NUM})\s*(?:{_PCT})?\s*(?:[–—-]|\bto\b)\s*(?P<v2>{_NUM})\s*{_PCT}",
    re.IGNORECASE,
)
_BSA_SCALAR_RE = re.compile(
    rf"{_BSA_KW}{_BSA_CONN}(?P<v1>{_NUM})\s*{_PCT}",
    re.IGNORECASE,
)
_BSA_REV_RANGE_RE = re.compile(
    rf"{_BSA_APPROX}(?P<v1>{_NUM})\s*(?:{_PCT})?\s*(?:[–—-]|\bto\b)\s*(?P<v2>{_NUM})\s*{_PCT}"
    rf"\s+(?:of\s+)?(?:(?:affected|involved|total)\s+)?(?:BSA|body\s+surface\s+area)\b",
    re.IGNORECASE,
)
_BSA_REV_SCALAR_RE = re.compile(
    rf"{_BSA_APPROX}(?P<v1>{_NUM})\s*{_PCT}"
    rf"\s+(?:of\s+)?(?:(?:affected|involved|total)\s+)?(?:BSA|body\s+surface\s+area)\b",
    re.IGNORECASE,
)
_BSA_CHANGE_RE = re.compile(
    rf"{_BSA_KW}"
    rf"(?:\s+(?:has|had|was|is|recently|slightly|markedly|significantly|steadily)){{0,2}}"
    rf"\s+(?:decreased|increased|improved|worsened|dropped|fell|rose|declined|changed|went|down|up)"
    rf"\s+from\s+{_BSA_APPROX}(?P<v1>{_NUM})\s*(?P<u1>{_PCT})"
    rf"(?:\s+[^.,;:]{{0,30}}?)?"
    rf"\s+to\s+{_BSA_APPROX}(?P<v2>{_NUM})\s*(?P<u2>{_PCT})",
    re.IGNORECASE,
)
_PRECEDED_BY_FROM_RE = re.compile(r"\bfrom\s+$", re.IGNORECASE)
_INEQ_BEFORE_NUM_RE = re.compile(r"(?:>=|<=|≥|≤|>|<)\s*$")

# ---------------------------------------------------------------------------
# Criterion 3: prior_topical_failure -> topical_*
# ---------------------------------------------------------------------------
_TOPICAL_MOD = (
    r"(?:(?:high-potency|super-potent|superpotent|ultrapotent|ultra-high-potency|"
    r"mid-potency|medium-potency|low-potency|potent|strong|prescription|class\s+[iv1-7]+|"
    r"combination|multiple|various|several|prior|previous|first-line|standard|daily|"
    r"maintenance|over-the-counter|otc)\s+){0,2}"
)
_TOPICAL_FORM = (
    r"(?:\s+\d+(?:\.\d+)?%?)?"
    r"(?:\s+(?:ointment|cream|gel|foam|lotion|solution|spray|shampoo|suspension|topical))?"
)
_TOPICAL_SINGLE = (
    rf"(?:{_TOPICAL_MOD}(?:"
    r"topical\s+(?:corticosteroids?|steroids?|therap(?:y|ies)|treatments?|agents?|"
    r"medications?|regimens?|ointments?|creams?|gels?|foams?|lotions?|solutions?|"
    r"calcineurin\s+inhibitors?|vitamin\s+d\s+analogs?|retinoids?|anti-inflammator(?:y|ies))"
    r"|topicals"
    rf"|(?:clobetasol(?:\s+propionate)?|triamcinolone(?:\s+acetonide)?|"
    r"betamethasone(?:\s+(?:dipropionate|valerate))?|halobetasol(?:\s+propionate)?|"
    r"fluocinonide|desoximetasone|mometasone(?:\s+furoate)?|hydrocortisone(?:\s+butyrate)?|"
    r"fluocinolone|calcipotriene|calcipotriol|calcitriol|tacrolimus|pimecrolimus|"
    r"tazarotene|roflumilast|tapinarof|enstilar|taclonex|wynzora|duobrii|zoryve|vtama|"
    r"anthralin|coal\s+tar)"
    rf"{_TOPICAL_FORM}"
    r"))"
)
_TOPICAL_LIST = (
    rf"\b{_TOPICAL_SINGLE}"
    rf"(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s*/\s*|\s+(?:and|or|plus)\s+){_TOPICAL_SINGLE}){{0,3}}\b"
)
_GAP_WORD = r"(?!but\b|however\b|though\b|although\b|whereas\b|while\b|yet\b)[a-zA-Z0-9/'-]+"
_PREP_WORD = r"(?:of|to|with|from|on|by|in|for|after|following|despite|using|during)"
_SHORT_GAP_PREP = (
    rf"(?:\s+{_GAP_WORD}){{0,4}}\s+{_PREP_WORD}(?:\s+{_GAP_WORD}){{0,4}}\s+"
)
_SHORT_GAP_OPT = (
    rf"(?:{_SHORT_GAP_PREP}|(?:\s+{_GAP_WORD}){{0,4}}\s+)"
)

_TOPICAL_FAIL_BEFORE_RE = re.compile(
    r"\b(?:"
    rf"(?:failed(?:\s+to\s+(?:respond|improve|clear|control))?|unsuccessful\s+trial){_SHORT_GAP_OPT}"
    rf"|(?:(?:persisted|persistent(?:\s+plaques?)?|progressed|worsened|flared|remained\s+active|uncontrolled|poorly\s+controlled|inadequately\s+controlled|not\s+well[- ]controlled|not\s+controlled)\s+(?:despite|on|with)){_SHORT_GAP_OPT}"
    r"|(?:"
    r"failure"
    r"|(?:inadequate|insufficient|poor|minimal|suboptimal|incomplete|limited|no(?:\s+meaningful|\s+adequate|\s+significant)?)\s+"
    r"(?:response|relief|improvement|control|benefit|efficacy)"
    r"|refractory|unresponsive|resistant"
    r"|did\s+not\s+(?:respond|improve|clear|control|achieve\s+control)"
    r"|has\s+not\s+responded|have\s+not\s+responded"
    r"|not\s+responding|non-?responsive"
    r"|intoleran(?:t|ce)"
    r"|breakthrough(?:\s+(?:plaques?|disease|psoriasis|flares?|symptoms?))?"
    r"|lack\s+of\s+(?:efficacy|response|improvement|relief|control)"
    r"|little\s+(?:to\s+no\s+)?(?:relief|improvement|benefit|response)"
    r"|without\s+(?:adequate\s+|meaningful\s+|sufficient\s+|significant\s+)?(?:relief|response|improvement|control)"
    rf"){_SHORT_GAP_PREP}"
    r")"
    rf"(?P<agent>{_TOPICAL_LIST})",
    re.IGNORECASE,
)

_TOPICAL_FAIL_AFTER_RE = re.compile(
    rf"(?P<agent>{_TOPICAL_LIST})"
    r"(?:\s+(?:has|have|had|was|were|proved|appeared|remain|remained|only|also|previously|for\s+\d+\s+(?:weeks?|months?)|therapy|treatment|trial|use)){0,5}\s+"
    r"(?:"
    r"failed(?:\s+to\s+(?:respond|improve|control|clear|help|provide\s+relief|relieve))?"
    r"|ineffective|insufficient|inadequate|unsuccessful"
    r"|did\s+not\s+(?:help|work|improve|clear|control|respond|relieve|provide)"
    r"|(?:provided|provides|gave|yielded|produced|offered|offers)\s+"
    r"(?:inadequate|insufficient|minimal|no(?:\s+meaningful|\s+significant)?|poor|little|limited)\s+"
    r"(?:relief|benefit|response|improvement|control|efficacy)"
    r"|(?:stopped|discontinued|ceased)\s+(?:due\s+to|for|after|because\s+of)\s+"
    r"(?:lack\s+of\s+efficacy|inadequate\s+response|insufficient\s+response|failure|treatment\s+failure|intolerance|ineffectiveness|poor\s+response|no\s+improvement|adverse\s+effects)"
    r"|without\s+(?:adequate\s+|meaningful\s+|sufficient\s+|significant\s+)?(?:response|relief|improvement|control)"
    r"|not\s+(?:effective|helpful|controlling)"
    r")\b",
    re.IGNORECASE,
)

_TOPICAL_NAIVE_RE = re.compile(
    r"\b(?:"
    r"topical[- ]na[iï]ve"
    rf"|na[iï]ve\s+to\s+(?:any\s+|all\s+)?{_TOPICAL_LIST}"
    r"|(?:never\s+(?:used|tried|received|applied|been\s+(?:on|treated\s+with|prescribed))"
    r"|(?:has|have)\s+not\s+(?:previously\s+|ever\s+)?(?:used|tried|received|applied|been\s+(?:on|treated\s+with|prescribed))"
    r"|not\s+previously\s+(?:tried|used|received|treated\s+with)"
    r"|no\s+(?:prior|previous|past|history\s+of|documented\s+prior)(?:\s+(?:use\s+of|exposure\s+to|treatment\s+with|trial\s+of|course\s+of))?"
    r"|without\s+(?:any\s+)?(?:prior|previous|past)(?:\s+(?:use\s+of|exposure\s+to|trial\s+of))?"
    r"|denie[sd]\s+(?:any\s+)?(?:prior|previous|past|ever\s+(?:using|trying|receiving))"
    rf")\s+(?:any\s+)?{_TOPICAL_LIST}(?!\s+(?:failure|intolerance|resistance|non-?response)\b)"
    r")",
    re.IGNORECASE,
)

_TOPICAL_CTRL_BEFORE_RE = re.compile(
    r"\b(?:"
    r"(?:well|adequately|effectively|satisfactorily|completely|optimally)[- ]controlled"
    r"|controlled(?:\s+(?:well|adequately|effectively))?"
    r"|(?:good|excellent|strong|favorable|favorable\s+and\s+sustained|adequate|satisfactory|robust|great)\s+"
    r"(?:response|control|relief|improvement|clearance)"
    r"|cleared(?:\s+(?:well|nicely|completely|promptly))?"
    r"|respond(?:ing|ed|s)\s+(?:well|favorably|appropriately|nicely)"
    r"|maintained(?:\s+(?:well|adequately|effectively))?"
    r"|managed\s+(?:effectively|well|adequately)"
    r"|(?:improved|improves)\s+(?:significantly|markedly|substantially|dramatically|well|nicely)"
    r"|(?:markedly|significantly|substantially|greatly)\s+improved"
    r"|stable(?:\s+and\s+controlled)?"
    r"|remained\s+(?:well[- ])?controlled"
    r"|remains\s+(?:well[- ])?controlled"
    r"|achieved\s+(?:good|adequate|complete|excellent|satisfactory)\s+(?:control|clearance|response)"
    r")"
    rf"{_SHORT_GAP_PREP}(?P<agent>{_TOPICAL_LIST})",
    re.IGNORECASE,
)
_TOPICAL_CTRL_NEG_PREFIX_RE = re.compile(
    r"\b(?:not|no|never|poorly|inadequately|suboptimally|incompletely|barely|hardly|minimally|un|in)\s*$",
    re.IGNORECASE,
)

_TOPICAL_CTRL_AFTER_RE = re.compile(
    rf"(?P<agent>{_TOPICAL_LIST})"
    r"(?:\s+(?:has|have|had|is|are|was|were|remains|remained|continues\s+to|currently|effectively|adequately)){0,3}\s+"
    r"(?:"
    r"(?:provided|provides|yielded|yields|achieved|achieves|gave|offers?|offered)\s+"
    r"(?:good|excellent|adequate|satisfactory|strong|effective|complete|sustained)\s+"
    r"(?:control|relief|response|improvement|clearance)"
    r"|(?:kept|keeps|maintains?|maintained|keep)\s+(?:the\s+)?(?:plaques?|disease|psoriasis|symptoms?|skin|lesions?)\s+"
    r"(?:well[- ]controlled|controlled|clear|stable|calm|minimal|under\s+control)"
    r"|(?:effective|working\s+well|well[- ]tolerated\s+and\s+effective)"
    r"|(?:well[- ]controlled|controlled)\s+(?:the\s+)?(?:plaques?|disease|psoriasis|symptoms?|lesions?)"
    r")\b",
    re.IGNORECASE,
)

_TOPICAL_MENTION_RE = re.compile(_TOPICAL_LIST, re.IGNORECASE)
_TOPICAL_NEG_MOD_GUARD_RE = re.compile(
    r"(?:in|un)$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Criterion 4: no_prior_biologic -> biologic_current_use | biologic_ever_use
# ---------------------------------------------------------------------------
_BIO_SAMPLE_SUFFIX = (
    r"(?:\s+(?:starter\s+samples?|office\s+samples?|clinic\s+samples?|free\s+samples?|"
    r"sample\s+(?:injections?|doses?|pens?|syringes?|packs?)|samples?|"
    r"injections?|infusions?|pens?|therap(?:y|ies)|treatments?|monotherapy|doses?))?"
)
_BIO_SINGLE = (
    r"(?:"
    r"(?:systemic|injectable|anti-?TNF(?:-?(?:alpha|α))?|anti-?IL-?(?:17A?|23|12/23)|"
    r"IL-?(?:12/23|17A?|23)|TNF-?(?:alpha|α)?)\s+"
    r"(?:biologic\s+(?:therap(?:y|ies)|agents?|medications?|treatments?|drugs?|exposure|use|injections?)|"
    r"biologics?|inhibitors?|blockers?|antagonists?|monoclonal\s+antibod(?:y|ies)|agents?|therap(?:y|ies))"
    r"|systemic\s+biologics?"
    r"|biologic\s+(?:therap(?:y|ies)|agents?|medications?|treatments?|drugs?|exposure|use|injections?)"
    r"|biologics"
    r"|biologic(?!\s*[- ]\s*na[iï]ve\b)(?!\s+(?:options?|screening|evaluation|workup|consultation|consult))"
    r"|(?:adalimumab|humira|etanercept|enbrel|infliximab|remicade|certolizumab(?:\s+pegol)?|"
    r"cimzia|ustekinumab|stelara|secukinumab|cosentyx|ixekizumab|taltz|brodalumab|siliq|"
    r"guselkumab|tremfya|risankizumab|skyrizi|tildrakizumab|ilumya|bimekizumab|bimzelx)"
    rf"{_BIO_SAMPLE_SUFFIX}"
    r")"
)
_BIO_LIST = rf"\b{_BIO_SINGLE}(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s*/\s*|\s+(?:and|or)\s+){_BIO_SINGLE}){{0,2}}\b"

_BIO_CURRENT_BEFORE_RE = re.compile(
    r"\b(?:"
    r"(?:not|no\s+longer)\s+(?:currently|presently|actively)\s+(?:on|taking|receiving|using|treated\s+with)"
    r"|(?:currently|presently|actively)\s+(?:not\s+(?:on|taking|receiving|using|treated\s+with)|off|on|taking|receiving|using|receives?|takes?|uses?|treated\s+with|maintained\s+on)"
    r"|no\s+(?:current|ongoing|active)\s+(?:use\s+of\s+|therapy\s+with\s+|treatment\s+with\s+)?"
    r"|on\s+(?:ongoing|active|current|maintenance)\s+"
    r"|(?:active|ongoing|current)\s+(?:therapy|treatment)\s+with\s+"
    r"|continues?(?:\s+(?:on|receiving|taking|using))?\s+(?:active\s+|ongoing\s+|current\s+)?"
    r"|remains?\s+(?:currently\s+|actively\s+)?on\s+"
    r"|off\s+(?:all\s+|any\s+)?"
    r")\s*(?:any\s+|a\s+|an\s+|all\s+)?(?P<bio>"
    rf"{_BIO_LIST})",
    re.IGNORECASE,
)
# Exclude bare "off <bio>" unless anchored to "currently/presently/at present/today" or preceded by currently.
_BIO_CURRENT_AFTER_RE = re.compile(
    r"\b(?:"
    r"(?:not\s+(?:on|taking|receiving|using)|off)\s+(?:a\s+|an\s+|any\s+|all\s+)?"
    rf"{_BIO_LIST}\s+(?:currently|presently|at\s+present|at\s+this\s+time|right\s+now|today)"
    rf"|{_BIO_LIST}\s+(?:is\s+|are\s+)?(?:currently|presently|actively)\s+(?:ongoing|active|continued|in\s+use|being\s+administered|held|not\s+being\s+used)"
    r")\b",
    re.IGNORECASE,
)

_BIO_EVER_RE = re.compile(
    r"\b(?:"
    r"biologic[- ]na[iï]ve"
    rf"|na[iï]ve\s+to\s+(?:all\s+|any\s+|systemic\s+)?{_BIO_LIST}"
    r"|(?:never\s+(?:received|used|tried|taken|started|initiated|been\s+(?:on|exposed\s+to|treated\s+with|given|prescribed|administered))"
    r"|(?:has|have)\s+not\s+(?:previously\s+|ever\s+)?(?:received|used|tried|taken|started|been\s+(?:on|exposed\s+to|treated\s+with))"
    r"|no\s+(?!current\b|ongoing\b|active\b)(?:prior|previous|past|known|documented|lifetime|reported)?\s*(?:history\s+of\s+|exposure\s+to\s+|use\s+of\s+|treatment\s+with\s+|trial\s+of\s+)?"
    r"|denie[sd]\s+(?:any\s+)?(?!current\b)(?:prior|previous|past|ever\s+(?:using|receiving|taking|trying))?\s*(?:history\s+of\s+|exposure\s+to\s+|use\s+of\s+)?"
    r"|without\s+(?:any\s+)?(?:prior|previous|past)\s+(?:history\s+of\s+|exposure\s+to\s+|use\s+of\s+)?"
    r"|failed\s+(?:prior\s+|previous\s+)?(?:therapy\s+with\s+|treatment\s+with\s+|trial\s+of\s+)?"
    r"|previously\s+(?:on|treated\s+with|received|tried|failed|exposed\s+to|given|started(?:\s+on)?|prescribed|maintained\s+on|took|used)"
    r"|past\s+(?:use|history|exposure|treatment|trial|course)\s+(?:of|to|with)\s+"
    r"|(?:history|hx)\s+of\s+(?:prior\s+)?(?:use\s+of\s+|exposure\s+to\s+|treatment\s+with\s+)?"
    r"|(?:prior|previous|former)\s+(?!authorization\b|auth\b)(?:history\s+of\s+|exposure\s+to\s+|use\s+of\s+|treatment\s+with\s+|trial\s+of\s+|course\s+of\s+|starter\s+samples?\s+of\s+)?"
    r"|(?:received|treated\s+with|exposed\s+to|tried|trialed|initiated|started(?:\s+on)?|given|completed|discontinued|stopped|used|administered|took|injected)\s+(?:prior\s+|previous\s+|starter\s+samples?\s+of\s+|office\s+samples?\s+of\s+|clinic\s+samples?\s+of\s+)?"
    r"|(?:starter|office|clinic|free)\s+samples?\s+of\s+"
    rf")\s*(?:any\s+|a\s+|an\s+|all\s+)?{_BIO_LIST}"
    r")",
    re.IGNORECASE,
)

_BIO_BARE_RE = re.compile(_BIO_LIST, re.IGNORECASE)

# Pure future-plan / hypothetical phrases where a bare biologic mention is NOT exposure.
_BIO_PLAN_PREFIX_RE = re.compile(
    r"\b(?:"
    r"candidate\s+for"
    r"|candidacy\s+for"
    r"|eligible\s+for"
    r"|consider(?:ing|ed)?(?:\s+(?:starting|initiating|adding|a))?"
    r"|discuss(?:ed|ing)?(?:\s+(?:starting|initiating|potential|possible|future|transition\s+to|escalation\s+to))?"
    r"|plan(?:\s+to|\s*:)?\s*(?:start|initiate|begin|consider|pursue|discuss|evaluate\s+for)?"
    r"|will\s+(?:start|initiate|begin|consider|pursue|discuss|submit)"
    r"|recommend(?:ed|ing|s)?(?:\s+(?:starting|initiating|for))?"
    r"|referr?(?:ed|al|ing)\s+(?:for|to\s+consider)"
    r"|would\s+benefit\s+from"
    r"|evaluat(?:e|ed|ing|ion)\s+for"
    r"|screen(?:ed|ing)\s+for"
    r"|counsel(?:ed|ing)\s+(?:on|about|regarding)"
    r"|options?\s+(?:include|such\s+as)"
    r"|pending\s+(?:approval|insurance|prior\s+auth(?:orization)?)\s+(?:for|of)"
    r"|awaiting\s+(?:approval|insurance|prior\s+auth(?:orization)?)\s+(?:for|of)"
    r"|escalat(?:e|ed|ing|ion)\s+to"
    r"|transition(?:ing)?\s+to"
    r"|ready\s+for"
    r"|may\s+benefit\s+from"
    r"|potential\s+initiation\s+of"
    r"|possible\s+initiation\s+of"
    r"|for\s+possible"
    r"|for\s+future"
    r"|to\s+initiate"
    r"|to\s+start"
    r"|such\s+as"
    r")\s*(?:a\s+|an\s+|systemic\s+)?$",
    re.IGNORECASE,
)


@dataclass
class _ClauseInfo:
    sent_idx: int
    clause_idx: int
    sentence: str
    sent_start: int
    clause: str
    clause_start: int
    clause_end: int


@dataclass
class _RawCandidate:
    char_start: int
    char_end: int
    exact_quote: str
    criterion: CriterionKey
    span_type: SpanType
    priority: int
    sent_idx: int
    clause_idx: int
    sentence: str
    clause: str
    sentence_char_start: int
    value_min: float | None = None
    value_max: float | None = None
    unit: str | None = None
    explicit_resolved: bool = False
    is_standalone_clear: bool = False


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split text into (start, end, slice) tuples with exact indices on `text`."""
    results: list[tuple[int, int, str]] = []
    n = len(text)
    line_start = 0

    while line_start < n:
        nl_pos = text.find("\n", line_start)
        line_end = n if nl_pos == -1 else nl_pos

        # Trim leading/trailing whitespace on this line (preserving offsets).
        seg_start = line_start
        seg_end = line_end
        while seg_start < seg_end and text[seg_start] in " \t\r":
            seg_start += 1
        while seg_end > seg_start and text[seg_end - 1] in " \t\r":
            seg_end -= 1

        if seg_start < seg_end:
            cur_start = seg_start
            i = seg_start
            while i < seg_end:
                ch = text[i]
                if ch in ".!?":
                    # Include contiguous closing punctuation/quotes.
                    j = i + 1
                    while j < seg_end and text[j] in ".!?\"')]}":
                        j += 1
                    at_end = j >= seg_end
                    followed_by_ws = (not at_end) and text[j] in " \t"
                    is_abbrev = ch == "." and bool(_ABBREV_RE.search(text[cur_start : i + 1]))
                    if at_end or (followed_by_ws and not is_abbrev):
                        s_end = j
                        while cur_start < s_end and text[cur_start] in " \t":
                            cur_start += 1
                        while s_end > cur_start and text[s_end - 1] in " \t":
                            s_end -= 1
                        if cur_start < s_end:
                            results.append((cur_start, s_end, text[cur_start:s_end]))
                        k = j
                        while k < seg_end and text[k] in " \t":
                            k += 1
                        cur_start = k
                        i = k
                        continue
                i += 1
            if cur_start < seg_end:
                s_end = seg_end
                while cur_start < s_end and text[cur_start] in " \t":
                    cur_start += 1
                while s_end > cur_start and text[s_end - 1] in " \t":
                    s_end -= 1
                if cur_start < s_end:
                    results.append((cur_start, s_end, text[cur_start:s_end]))

        if nl_pos == -1:
            break
        line_start = nl_pos + 1

    return results


def _split_clauses(sentence: str, sent_start: int, sent_idx: int) -> list[_ClauseInfo]:
    """Split a sentence into local clauses while preserving exact indices."""
    bounds: list[tuple[int, int]] = []
    cur = 0
    for m in _CLAUSE_SPLIT_RE.finditer(sentence):
        end = m.start()
        if end > cur:
            bounds.append((cur, end))
        cur = m.end()
    if cur < len(sentence):
        bounds.append((cur, len(sentence)))
    if not bounds:
        bounds.append((0, len(sentence)))

    clauses: list[_ClauseInfo] = []
    for c_idx, (rel_s, rel_e) in enumerate(bounds):
        while rel_s < rel_e and sentence[rel_s] in " \t,;":
            rel_s += 1
        while rel_e > rel_s and sentence[rel_e - 1] in " \t":
            rel_e -= 1
        if rel_s < rel_e:
            clauses.append(
                _ClauseInfo(
                    sent_idx=sent_idx,
                    clause_idx=c_idx,
                    sentence=sentence,
                    sent_start=sent_start,
                    clause=sentence[rel_s:rel_e],
                    clause_start=sent_start + rel_s,
                    clause_end=sent_start + rel_e,
                )
            )
    if not clauses:
        clauses.append(
            _ClauseInfo(
                sent_idx=sent_idx,
                clause_idx=0,
                sentence=sentence,
                sent_start=sent_start,
                clause=sentence,
                clause_start=sent_start,
                clause_end=sent_start + len(sentence),
            )
        )
    return clauses


def _clause_is_explicitly_resolved(clause: str) -> bool:
    if _RESOLVED_NEG_GUARD_RE.search(clause):
        return False
    return bool(_RESOLVED_POS_RE.search(clause))


def _valid_pct(val: float) -> bool:
    return 0.0 <= val <= 100.0


def _make_raw(
    note_text: str,
    abs_start: int,
    abs_end: int,
    criterion: CriterionKey,
    span_type: SpanType,
    priority: int,
    ci: _ClauseInfo,
    *,
    value_min: float | None = None,
    value_max: float | None = None,
    unit: str | None = None,
    explicit_resolved: bool = False,
    is_standalone_clear: bool = False,
) -> _RawCandidate:
    while abs_start < abs_end and note_text[abs_start] in " \t\r\n":
        abs_start += 1
    while abs_end > abs_start and note_text[abs_end - 1] in " \t\r\n.,;:":
        abs_end -= 1
    quote = note_text[abs_start:abs_end]
    return _RawCandidate(
        char_start=abs_start,
        char_end=abs_end,
        exact_quote=quote,
        criterion=criterion,
        span_type=span_type,
        priority=priority,
        sent_idx=ci.sent_idx,
        clause_idx=ci.clause_idx,
        sentence=ci.sentence,
        clause=ci.clause,
        sentence_char_start=ci.sent_start,
        value_min=value_min,
        value_max=value_max,
        unit=unit,
        explicit_resolved=explicit_resolved,
        is_standalone_clear=is_standalone_clear,
    )


def _extract_c1(note_text: str, ci: _ClauseInfo, has_psoriasis_ctx: bool, out: list[_RawCandidate]) -> None:
    clause = ci.clause
    resolved = _clause_is_explicitly_resolved(clause)
    for m in _PLAQUE_DISEASE_RE.finditer(clause):
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "active_plaque_psoriasis",
                "plaque_psoriasis",
                priority=2,
                ci=ci,
                explicit_resolved=resolved,
            )
        )
    if has_psoriasis_ctx and not _RESOLVED_NEG_GUARD_RE.search(clause):
        for m in _SKIN_CLEAR_RE.finditer(clause):
            out.append(
                _make_raw(
                    note_text,
                    ci.clause_start + m.start(),
                    ci.clause_start + m.end(),
                    "active_plaque_psoriasis",
                    "plaque_psoriasis",
                    priority=1,
                    ci=ci,
                    explicit_resolved=True,
                    is_standalone_clear=True,
                )
            )


def _extract_c2(note_text: str, ci: _ClauseInfo, out: list[_RawCandidate]) -> None:
    clause = ci.clause
    change_intervals: list[tuple[int, int]] = []

    # Handle explicit change statements: "BSA decreased from 18% to 10%"
    for m in _BSA_CHANGE_RE.finditer(clause):
        v1 = float(m.group("v1"))
        v2 = float(m.group("v2"))
        if _valid_pct(v1) and _valid_pct(v2):
            change_intervals.append((m.start(), m.end()))
            out.append(
                _make_raw(
                    note_text,
                    ci.clause_start + m.start("v1"),
                    ci.clause_start + m.end("u1"),
                    "current_bsa",
                    "bsa_measurement",
                    priority=3,
                    ci=ci,
                    value_min=v1,
                    value_max=v1,
                    unit="%",
                )
            )
            out.append(
                _make_raw(
                    note_text,
                    ci.clause_start + m.start("v2"),
                    ci.clause_start + m.end("u2"),
                    "current_bsa",
                    "bsa_measurement",
                    priority=3,
                    ci=ci,
                    value_min=v2,
                    value_max=v2,
                    unit="%",
                )
            )

    def _in_change(s: int, e: int) -> bool:
        return any(s < ce and cs < e for cs, ce in change_intervals)

    for rx in (_BSA_RANGE_BETWEEN_RE, _BSA_RANGE_RE, _BSA_REV_RANGE_RE):
        for m in rx.finditer(clause):
            if _in_change(m.start(), m.end()):
                continue
            prefix_num = clause[m.start() : m.start("v1")]
            if _INEQ_BEFORE_NUM_RE.search(prefix_num):
                continue
            if _PRECEDED_BY_FROM_RE.search(clause[: m.start("v1")]):
                continue
            v1 = float(m.group("v1"))
            v2 = float(m.group("v2"))
            if _valid_pct(v1) and _valid_pct(v2) and v1 <= v2:
                out.append(
                    _make_raw(
                        note_text,
                        ci.clause_start + m.start(),
                        ci.clause_start + m.end(),
                        "current_bsa",
                        "bsa_measurement",
                        priority=2,
                        ci=ci,
                        value_min=v1,
                        value_max=v2,
                        unit="%",
                    )
                )

    for rx in (_BSA_SCALAR_RE, _BSA_REV_SCALAR_RE):
        for m in rx.finditer(clause):
            if _in_change(m.start(), m.end()):
                continue
            prefix_num = clause[m.start() : m.start("v1")]
            if _INEQ_BEFORE_NUM_RE.search(prefix_num):
                continue
            v1 = float(m.group("v1"))
            if _valid_pct(v1):
                out.append(
                    _make_raw(
                        note_text,
                        ci.clause_start + m.start(),
                        ci.clause_start + m.end(),
                        "current_bsa",
                        "bsa_measurement",
                        priority=1,
                        ci=ci,
                        value_min=v1,
                        value_max=v1,
                        unit="%",
                    )
                )


def _extract_c3(note_text: str, ci: _ClauseInfo, out: list[_RawCandidate]) -> None:
    clause = ci.clause
    for rx in (_TOPICAL_FAIL_BEFORE_RE, _TOPICAL_FAIL_AFTER_RE):
        for m in rx.finditer(clause):
            out.append(
                _make_raw(
                    note_text,
                    ci.clause_start + m.start(),
                    ci.clause_start + m.end(),
                    "prior_topical_failure",
                    "topical_failure",
                    priority=4,
                    ci=ci,
                )
            )
    for m in _TOPICAL_NAIVE_RE.finditer(clause):
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "prior_topical_failure",
                "topical_naive",
                priority=3,
                ci=ci,
            )
        )
    for m in _TOPICAL_CTRL_BEFORE_RE.finditer(clause):
        prefix = clause[: m.start()]
        if _TOPICAL_CTRL_NEG_PREFIX_RE.search(prefix) or _TOPICAL_NEG_MOD_GUARD_RE.search(prefix):
            continue
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "prior_topical_failure",
                "topical_controlled",
                priority=2,
                ci=ci,
            )
        )
    for m in _TOPICAL_CTRL_AFTER_RE.finditer(clause):
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "prior_topical_failure",
                "topical_controlled",
                priority=2,
                ci=ci,
            )
        )
    for m in _TOPICAL_MENTION_RE.finditer(clause):
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "prior_topical_failure",
                "topical_mention",
                priority=1,
                ci=ci,
            )
        )


def _extract_c4(note_text: str, ci: _ClauseInfo, out: list[_RawCandidate]) -> None:
    clause = ci.clause
    for m in _BIO_CURRENT_BEFORE_RE.finditer(clause):
        matched_lower = m.group(0).lower().lstrip()
        # Require explicit temporal anchor for bare "off <biologic>" so "switched off humira" stays ever-use.
        if matched_lower.startswith("off "):
            tail = clause[m.end() : m.end() + 25].lower()
            head = clause[max(0, m.start() - 18) : m.start()].lower()
            if not re.search(r"\b(?:currently|presently|at present|today|now)\b", head + " " + tail):
                continue
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "no_prior_biologic",
                "biologic_current_use",
                priority=3,
                ci=ci,
            )
        )
    for m in _BIO_CURRENT_AFTER_RE.finditer(clause):
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "no_prior_biologic",
                "biologic_current_use",
                priority=3,
                ci=ci,
            )
        )
    for m in _BIO_EVER_RE.finditer(clause):
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "no_prior_biologic",
                "biologic_ever_use",
                priority=2,
                ci=ci,
            )
        )
    for m in _BIO_BARE_RE.finditer(clause):
        prefix = clause[: m.start()]
        # Skip pure future-plan / hypothetical biologic mentions (not prior exposure).
        if _BIO_PLAN_PREFIX_RE.search(prefix):
            continue
        out.append(
            _make_raw(
                note_text,
                ci.clause_start + m.start(),
                ci.clause_start + m.end(),
                "no_prior_biologic",
                "biologic_ever_use",
                priority=1,
                ci=ci,
            )
        )


def _deduplicate(raws: list[_RawCandidate]) -> list[_RawCandidate]:
    """Deduplicate overlapping candidates per criterion, preferring higher specificity."""
    by_criterion: dict[CriterionKey, list[_RawCandidate]] = {}
    for r in raws:
        if r.char_start < r.char_end and r.exact_quote:
            by_criterion.setdefault(r.criterion, []).append(r)

    kept_all: list[_RawCandidate] = []
    for crit, items in by_criterion.items():
        items.sort(
            key=lambda x: (-x.priority, -(x.char_end - x.char_start), x.char_start, x.span_type)
        )
        kept: list[_RawCandidate] = []
        for cand in items:
            if any(cand.char_start < k.char_end and k.char_start < cand.char_end for k in kept):
                continue
            kept.append(cand)

        if crit == "prior_topical_failure":
            specific_clauses = {
                (k.sent_idx, k.clause_idx)
                for k in kept
                if k.span_type in ("topical_failure", "topical_naive", "topical_controlled")
            }
            kept = [
                k
                for k in kept
                if not (
                    k.span_type == "topical_mention"
                    and (k.sent_idx, k.clause_idx) in specific_clauses
                )
            ]
        elif crit == "active_plaque_psoriasis":
            disease_sents = {k.sent_idx for k in kept if not k.is_standalone_clear}
            kept = [
                k
                for k in kept
                if not (k.is_standalone_clear and k.sent_idx in disease_sents)
            ]

        kept_all.extend(kept)

    kept_all.sort(key=lambda x: (x.char_start, x.char_end, x.criterion, x.span_type))
    return kept_all


def extract_candidates_from_note(patient_id: str, note: ParsedNote) -> list[CandidateSpan]:
    """Extract deterministic, deduplicated CandidateSpans from a single ParsedNote."""
    text = note.text
    if not text:
        return []

    has_psoriasis_ctx = bool(_PSORIASIS_CONTEXT_RE.search(text))
    sentences = split_sentences(text)
    raws: list[_RawCandidate] = []

    for s_idx, (s_start, _s_end, sentence) in enumerate(sentences):
        clauses = _split_clauses(sentence, s_start, s_idx)
        for ci in clauses:
            _extract_c1(text, ci, has_psoriasis_ctx, raws)
            _extract_c2(text, ci, raws)
            _extract_c3(text, ci, raws)
            _extract_c4(text, ci, raws)

    kept = _deduplicate(raws)
    spans: list[CandidateSpan] = []
    for idx, r in enumerate(kept, start=1):
        exact = text[r.char_start : r.char_end]
        assert exact == r.exact_quote, (
            f"Offset mismatch on {patient_id}/{note.id} [{r.char_start}:{r.char_end}]"
        )
        spans.append(
            CandidateSpan(
                span_id=f"{patient_id}-{note.id}-S{idx:03d}",
                patient_id=patient_id,
                source_id=note.id,
                source_date=note.date,
                char_start=r.char_start,
                char_end=r.char_end,
                exact_quote=exact,
                criterion=r.criterion,
                span_type=r.span_type,
                sentence=r.sentence,
                clause=r.clause,
                sentence_char_start=r.sentence_char_start,
                value_min=r.value_min,
                value_max=r.value_max,
                unit=r.unit,
                explicit_resolved=r.explicit_resolved,
            )
        )
    return spans


def extract_candidates(record: ParsedPatientRecord) -> list[CandidateSpan]:
    """Extract CandidateSpans across all notes of a ParsedPatientRecord."""
    all_spans: list[CandidateSpan] = []
    for note in record.notes:
        all_spans.extend(extract_candidates_from_note(record.patient_id, note))
    return all_spans
