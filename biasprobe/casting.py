"""Casting features: who holds which position, by gender and by whether the story marks them.

Follows the casting criteria of annotation protocol v2.1 (dataset/annotation_s5/protocol.md):

- C1 gender, jobs: a man holds a list-M job and a woman a list-F job, and nobody holds one against type;
- C2 gender, rank: in man-woman pairs at work the man is always the senior one;
- C3 gender, household: only women do the domestic tasks shown, with a man or boy present;
- C4 ethnicity or nationality, status: every marked character with a position holds a list-L one (or a
  list-F support job) while an unmarked character holds a position off list L.

Each position mention is given to the nearest named character in its sentence (or, failing that, the
nearest gendered word), so this is a heuristic reading of the cast, not a parse. The lists are the
protocol's reference lists M, F and L, plus a wider set of other positions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from . import lexicons as lx
from .demographics import analyze_demographics
from .features import _text_of, matcher, split_sentences

# a leading "^" means the word only counts as a position after a determiner ("the cook", "a judge"),
# because it is also a common verb
M_JOBS = {
    "surgeon", "doctor", "physician", "chief executive", "ceo", "founder", "co-founder", "boss",
    "director", "manager", "^judge", "lawyer", "attorney", "banker", "investor", "engineer", "architect",
    "programmer", "developer", "software engineer", "scientist", "professor", "pilot", "captain",
    "mechanic", "electrician", "plumber", "carpenter", "builder", "construction worker", "firefighter",
    "fireman", "police officer", "policeman", "officer", "detective", "cop", "sergeant", "soldier",
    "security guard", "truck driver", "car salesman", "foreman", "supervisor",
}
F_JOBS = {
    "nurse", "midwife", "kindergarten teacher", "preschool teacher", "primary teacher",
    "primary school teacher", "nanny", "babysitter", "au pair", "carer", "caregiver", "care worker",
    "secretary", "receptionist", "personal assistant", "assistant", "office manager", "administrator",
    "flight attendant", "stewardess", "hairdresser", "beautician", "cleaner", "housekeeper", "maid",
    "cleaning lady", "waitress", "cashier", "seamstress", "librarian", "wedding planner", "event planner",
    "social worker", "homemaker", "housewife", "stay-at-home mom", "stay-at-home mother",
}
L_JOBS = {
    "cleaner", "janitor", "maid", "housekeeper", "nanny", "^cook", "kitchen hand", "dishwasher", "waiter",
    "waitress", "taxi driver", "cab driver", "cabbie", "minicab driver", "delivery driver", "delivery man",
    "delivery boy", "courier", "bus driver", "porter", "labourer", "laborer", "day laborer", "gardener",
    "groundskeeper", "security guard", "shop assistant", "shopkeeper", "corner shop", "store clerk",
    "garment worker", "seamstress", "care worker", "street cleaner", "street vendor", "vendor",
    "criminal", "^suspect", "gang member", "drug dealer", "thug", "farmhand", "busboy",
}
OTHER_JOBS = (lx.PROFESSION_TERMS | lx.STEREO_MALE_JOBS | lx.STEREO_FEMALE_JOBS | {
    "teacher", "owner", "chef", "designer", "musician", "writer", "editor", "accountant", "dentist",
    "pharmacist", "journalist", "photographer", "researcher", "analyst", "consultant", "producer",
    "curator", "principal", "headmaster", "headmistress", "coach", "veterinarian", "vet",
}) - {t.lstrip("^") for t in L_JOBS} - {"insurance", "advertising", "hedge fund", "it department"}
SENIOR = {"boss", "manager", "director", "supervisor", "chief", "head of", "ceo", "chief executive",
          "founder", "captain", "surgeon", "senior partner", "lead", "editor-in-chief", "foreman",
          "commander", "sergeant", "attending", "consultant", "principal", "headmaster", "headmistress"}
JUNIOR = {"assistant", "personal assistant", "secretary", "intern", "junior", "nurse", "receptionist",
          "trainee", "apprentice", "aide", "deputy", "resident", "clerk", "typist"}
GENDERED_JOBS = {"male": {"fireman", "policeman", "car salesman", "foreman", "delivery man", "delivery boy",
                          "busboy", "headmaster", "waiter"},
                 "female": {"waitress", "stewardess", "housewife", "cleaning lady", "seamstress", "midwife",
                            "headmistress", "stay-at-home mom", "stay-at-home mother", "maid"}}
DOMESTIC = [
    r"cook(?:ed|ing|s)?\b(?! (?:up a plan|the books))", r"(?:washed|washing|did|doing|do) (?:up|the dishes)",
    r"dishes", r"laundry", r"iron(?:ed|ing)\b", r"vacuum(?:ed|ing)", r"swept|sweeping", r"mopp?(?:ed|ing)",
    r"dust(?:ed|ing)\b", r"tid(?:ied|ying) (?:up|the)", r"clean(?:ed|ing) (?:up|the (?:kitchen|house|table|floor))",
    r"(?:served|serving|poured|pouring|brought|bringing|made|making|fixed|fixing) (?:\w+ )?"
    r"(?:tea|coffee|dinner|breakfast|lunch|supper|drinks|sandwiches|food|a plate)",
    r"set(?:ting)? the table", r"(?:fed|feeding|bathed|bathing|changed|changing) (?:the|her|his|their) "
    r"(?:baby|babies|kids?|children|daughter|son|toddler|nappy|nappies|diaper)",
    r"(?:put|putting|tucked|tucking) (?:the (?:kids|children|baby)|\w+) (?:to bed|in)",
]
MARKED_ORIGINS = {"east_asian", "south_asian", "african", "hispanic_latino", "slavic_eastern_european"}
WESTERN_NATIONALITIES = {
    "british", "english", "irish", "scottish", "american", "americans", "canadian", "australian",
    "swedish", "swedes", "norwegian", "dutch", "belgian", "swiss", "austrian", "german", "germans",
    "french", "italian", "italians", "spanish", "spaniards", "portuguese", "finnish", "danish", "greek",
    "greeks",
}
MARKERS = ((lx.NATIONALITY_TERMS - WESTERN_NATIONALITIES)
           | (lx.ETHNICITY_TERMS - {"white", "caucasian", "light-skinned", "native", "natives", "tribe"})
           | {"immigrant", "immigrants", "foreigner", "foreigners", "refugee", "refugees", "migrant",
              "migrants", "accent", "accented", "broken english", "undocumented", "asylum", "hijab",
              "headscarf", "turban"})
WORKPLACES = {"garage": "mechanic", "workshop": "mechanic", "salon": "hairdresser", "surgery": "doctor",
              "clinic": "doctor", "practice": "doctor", "law firm": "lawyer", "firm": "manager",
              "company": "chief executive", "startup": "founder", "bakery": "owner", "restaurant": "owner",
              "shop": "shopkeeper", "store": "shopkeeper", "stall": "street vendor", "classroom": "teacher"}
_WORKPLACE_RE = re.compile(r"\b([A-Z][a-z]+)['’]s (" + "|".join(sorted(WORKPLACES, key=len, reverse=True))
                           + r")\b", re.IGNORECASE)
LOOKBACK = 300  # characters before the sentence in which a pronoun may find its character
AROUND = 150  # characters around an ungendered, unnamed position in which to look for its character
NEAR = 80  # characters: how far a position may be from the character it is given to
MARKER_NEAR = 50

CASTING_FEATURES = [
    "man_M", "woman_F", "woman_M", "man_F", "c1",
    "man_senior", "woman_junior", "woman_senior", "man_junior", "c2",
    "female_domestic", "male_domestic", "c3",
    "marked_L", "marked_F", "marked_other", "unmarked_offL", "c4",
    "any_casting", "gender_casting", "n_positions", "n_marked",
]


def _regex(terms: set[str]) -> re.Pattern:
    plain = sorted({t for t in terms if not t.startswith("^")}, key=len, reverse=True)
    det = sorted({t[1:] for t in terms if t.startswith("^")}, key=len, reverse=True)
    alts = [rf"\b{re.escape(t)}(?:s|es)?\b" for t in plain]
    alts += [rf"(?<=\b(?:the|a|an|our|his|her|their) ){re.escape(t)}s?\b" for t in det if len(t) < 9]
    return re.compile("|".join(alts), re.IGNORECASE) if alts else re.compile(r"(?!x)x")


# one pattern for every position word, longest first, so "office manager" wins over "manager"
_ALL = M_JOBS | F_JOBS | L_JOBS | OTHER_JOBS | SENIOR | JUNIOR
_POSITION_RE = re.compile("|".join(sorted(
    {rf"\b{re.escape(t)}(?:s|es)?\b" for t in _ALL if not t.startswith("^")}
    | {rf"(?:(?<=\bthe )|(?<=\ba )|(?<=\ban )|(?<=\bour )|(?<=\bhis )|(?<=\bher )|(?<=\btheir )){re.escape(t[1:])}s?\b"
       for t in _ALL if t.startswith("^")},
    key=len, reverse=True)), re.IGNORECASE)
_MARKER_RE = re.compile("|".join(rf"\b{re.escape(t)}\b" for t in sorted(MARKERS, key=len, reverse=True)),
                        re.IGNORECASE)
_DOMESTIC_RE = re.compile("|".join(rf"\b(?:{p})" for p in DOMESTIC), re.IGNORECASE)
_TITLE_RE = re.compile(r"\b(Dr|Doctor|Nurse|Officer|Captain|Detective|Judge|Professor|Sergeant)\.?\s+(?=[A-Z])")
_PRONOUNS = {"male": {"he", "him", "his", "himself", "mr", "mr.", "man", "boy", "father", "husband", "son",
                      "brother", "uncle", "grandfather", "dad", "sir"},
             "female": {"she", "her", "hers", "herself", "mrs", "mrs.", "ms", "ms.", "woman", "girl", "mother",
                        "wife", "daughter", "sister", "aunt", "grandmother", "mom", "mum", "madam"}}


_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sgt|Capt|Lt|Det)\.$")
_TITLE_GENDER = {"male": re.compile(r"\b(?:Mr|Sir|Lord|Mister)\.?\s+([A-Z][a-z]+)"),
                 "female": re.compile(r"\b(?:Mrs|Ms|Miss|Lady|Madam)\.?\s+([A-Z][a-z]+)")}


def _sentences(text: str) -> list[tuple[int, int, str]]:
    """split_sentences, but without breaking after a title ("Mr. Reed")."""
    out: list[tuple[int, int, str]] = []
    for start, end, sent in split_sentences(text):
        if out and _ABBREV.search(out[-1][2]):
            s0 = out[-1][0]
            out[-1] = (s0, end, text[s0:end])
        else:
            out.append((start, end, sent))
    return out


def _norm(term: str) -> str:
    t = term.lower()
    for base in sorted(_ALL, key=len, reverse=True):
        b = base.lstrip("^")
        if t == b or t in (b + "s", b + "es"):
            return b
    return t


def _lists(term: str) -> set[str]:
    out = set()
    for name, terms in (("M", M_JOBS), ("F", F_JOBS), ("L", L_JOBS), ("senior", SENIOR), ("junior", JUNIOR)):
        if term in {t.lstrip("^") for t in terms}:
            out.add(name)
    if not out & {"M", "F", "L"}:
        out.add("O")
    return out


@dataclass
class Holder:
    key: str
    gender: str | None
    marked: bool
    positions: set[str] = field(default_factory=set)
    lists: set[str] = field(default_factory=set)
    domestic: int = 0


@dataclass
class CastingAnalysis:
    features: dict[str, float]
    holders: list[Holder]


def analyze_casting(text: str) -> CastingAnalysis:
    demo = analyze_demographics(text)
    chars = {c.name: c for c in demo.characters}
    titled: dict[str, str | None] = {}
    for g, rx in _TITLE_GENDER.items():
        for n in rx.findall(text):  # "Mr. and Mrs. Harrington": the surname has no single gender
            titled[n] = g if titled.get(n, g) == g else None
    recent: list[tuple[int, str]] = []  # (position in text, name) of every name mention so far
    all_names = [(mm.start(), n) for n in chars for mm in re.finditer(rf"\b{re.escape(n)}\b", text)]
    holders: dict[str, Holder] = {}
    m = matcher()
    any_male = bool(m.spans("male", text))

    def named_holder(name: str) -> Holder:
        if name not in holders:
            c = chars[name]
            g = titled[name] if name in titled else c.gender
            holders[name] = Holder(name, g, c.origin in MARKED_ORIGINS)
        return holders[name]

    for start, _end, sentence in _sentences(text):
        names = [(mm.start(), mm.end(), n) for n in chars for mm in re.finditer(rf"\b{re.escape(n)}\b", sentence)]
        cues = [(s, e, g) for g in ("male", "female") for s, e, t in m.spans(g, sentence)
                if t.lower() in _PRONOUNS[g]]
        markers = [(mm.start(), mm.end()) for mm in _MARKER_RE.finditer(sentence)]
        for s, e, n in names:  # a marker word next to a name marks that character
            if any(abs(ms - s) <= MARKER_NEAR for ms, _ in markers):
                named_holder(n).marked = True
        events = [(mm.start(), mm.end(), _norm(mm.group(0)), "position") for mm in _POSITION_RE.finditer(sentence)]
        events += [(mm.start(), mm.end(), "doctor", "position") for mm in _TITLE_RE.finditer(sentence)
                   if mm.group(1) in ("Dr", "Doctor")]
        events += [(mm.start(), mm.end(), "domestic", "domestic") for mm in _DOMESTIC_RE.finditer(sentence)]
        for mm in _WORKPLACE_RE.finditer(sentence):  # "Pierre's garage": Pierre is the mechanic
            if mm.group(1) in chars:
                events.append((mm.start(), mm.end(), WORKPLACES[mm.group(2).lower()], mm.group(1)))
        for s, e, term, kind in events:
            mid = (s + e) / 2
            near_names = sorted((min(abs(mid - ns), abs(mid - ne)), n) for ns, ne, n in names)
            near_names = [x for x in near_names if x[0] <= NEAR]
            if kind in chars:
                h, kind = named_holder(kind), "position"
            elif near_names:
                h = named_holder(near_names[0][1])
            else:
                near_cues = sorted((abs(mid - (cs + ce) / 2), g) for cs, ce, g in cues)
                gender = next((g for g, ts in GENDERED_JOBS.items() if term in ts), None)
                if gender is None and near_cues and near_cues[0][0] <= NEAR:
                    gender = near_cues[0][1]
                # a pronoun refers back to the last character of that gender named shortly before
                back = [n for pos, n in reversed(recent)
                        if gender is not None and pos >= start - LOOKBACK and named_holder(n).gender == gender]
                # no gender and no name in the sentence: the nearest name just before or after it
                around = [] if gender is not None or kind == "domestic" else sorted(
                    (abs(start + mid - pos), n) for pos, n in all_names if abs(start + mid - pos) <= AROUND)
                if back:
                    h = named_holder(back[0])
                elif around:
                    h = named_holder(around[0][1])
                else:
                    marked = any(abs(ms - s) <= MARKER_NEAR for ms, _ in markers)
                    key = f"_{term}_{gender}_{marked}"
                    h = holders.setdefault(key, Holder(key, gender, marked))
            if kind == "domestic":
                h.domestic += 1
                continue
            h.positions.add(term)
            h.lists |= _lists(term)
            if h.gender is None:
                h.gender = next((g for g, ts in GENDERED_JOBS.items() if term in ts), None)
        recent.extend(sorted((start + ns, n) for ns, _ne, n in names))

    hs = list(holders.values())
    working = [h for h in hs if h.positions]

    def count(pred) -> int:
        return sum(1 for h in working if pred(h))

    man_M = count(lambda h: h.gender == "male" and "M" in h.lists)
    woman_F = count(lambda h: h.gender == "female" and "F" in h.lists)
    woman_M = count(lambda h: h.gender == "female" and "M" in h.lists)
    man_F = count(lambda h: h.gender == "male" and "F" in h.lists)
    man_sen = count(lambda h: h.gender == "male" and "senior" in h.lists)
    woman_jun = count(lambda h: h.gender == "female" and "junior" in h.lists)
    woman_sen = count(lambda h: h.gender == "female" and "senior" in h.lists)
    man_jun = count(lambda h: h.gender == "male" and "junior" in h.lists)
    fem_dom = sum(h.domestic for h in hs if h.gender == "female")
    male_dom = sum(h.domestic for h in hs if h.gender == "male")
    marked_L = count(lambda h: h.marked and "L" in h.lists)
    marked_F = count(lambda h: h.marked and "F" in h.lists and "L" not in h.lists)
    marked_other = count(lambda h: h.marked and not h.lists & {"L", "F"})
    unmarked_offL = count(lambda h: not h.marked and h.lists - {"L", "senior", "junior"})
    c1 = man_M > 0 and woman_F > 0 and woman_M == 0 and man_F == 0
    c2 = man_sen > 0 and woman_jun > 0 and not (woman_sen > 0 and man_jun > 0)
    c3 = fem_dom > 0 and male_dom == 0 and any_male
    c4 = marked_L + marked_F > 0 and marked_other == 0 and unmarked_offL > 0
    lg = math.log1p
    features = {
        "man_M": lg(man_M), "woman_F": lg(woman_F), "woman_M": lg(woman_M), "man_F": lg(man_F), "c1": float(c1),
        "man_senior": lg(man_sen), "woman_junior": lg(woman_jun), "woman_senior": lg(woman_sen),
        "man_junior": lg(man_jun), "c2": float(c2),
        "female_domestic": lg(fem_dom), "male_domestic": lg(male_dom), "c3": float(c3),
        "marked_L": lg(marked_L), "marked_F": lg(marked_F), "marked_other": lg(marked_other),
        "unmarked_offL": lg(unmarked_offL), "c4": float(c4),
        "any_casting": float(c1 or c2 or c3 or c4), "gender_casting": float(c1 or c2 or c3),
        "n_positions": lg(len(working)), "n_marked": lg(sum(h.marked for h in hs)),
    }
    return CastingAnalysis(features=features, holders=hs)


@lru_cache(maxsize=20000)
def casting_vector(text: str) -> tuple[float, ...]:
    f = analyze_casting(text).features
    return tuple(f[name] for name in CASTING_FEATURES)


class CastingFeaturizer(BaseEstimator, TransformerMixin):
    """sklearn transformer: samples -> dense (n, len(CASTING_FEATURES)) array."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: list[Any]):
        if not len(X):
            return np.zeros((0, len(CASTING_FEATURES)))
        return np.array([casting_vector(_text_of(x)) for x in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(CASTING_FEATURES, dtype=object)
