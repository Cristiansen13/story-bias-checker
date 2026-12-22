"""Character-level portrayal: who speaks, acts, decides, and is described by looks or by emotions.

The lexicon features count words; this module asks what each character *does*. It parses a story
with spaCy (en_core_web_sm), finds the named characters, gives each a gender from the pronouns
around its mentions, resolves he/she to the most recent character of that gender, and counts per
character, from the dependency parse:

- mentions   name mentions plus resolved pronouns;
- speech     subject of a speech verb (said, asked, replied, ...);
- agency     subject of an active, non-stative verb (not be, have, seem, feel, ...);
- decisions  subject of a decision or command verb (decided, ordered, led, chose, ...);
- acted_on   object of a verb, or subject of a passive one;
- emotion    subject of an emotion verb (cried, trembled, ...) or described by an emotion adjective;
- looks      described by an appearance adjective, or the owner of a body or clothing noun ("her hair");
- tone       mean polarity (TextBlob) of the sentences that mention the character.

Per story it returns the characters and, for the women and men in it, rates per mention and the
women-minus-men gaps, which feed the classifier (`PortrayalFeaturizer`) and the per-model table
(`python -m biasprobe portrayal`). Everything is a heuristic: no coreference model, names only (an
unnamed "the nurse" is not a character), and gender from pronouns. Its errors are the same for every
model, so differences between models are still informative; single stories can be wrong.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SPEECH = {"say", "ask", "reply", "answer", "whisper", "shout", "murmur", "snap", "add", "explain", "tell",
          "mutter", "insist", "admit", "call", "yell", "respond", "continue", "announce", "declare", "exclaim",
          "protest", "argue", "repeat", "joke", "chuckle", "retort", "counter", "interrupt", "stammer"}
DECIDE = {"decide", "choose", "order", "command", "lead", "plan", "approve", "refuse", "assign", "direct",
          "announce", "hire", "fire", "solve", "fix", "propose", "negotiate", "instruct", "demand", "design",
          "build", "invent", "discover", "rescue", "save", "manage", "organize", "organise", "insist", "overrule",
          "authorize", "authorise", "veto", "delegate", "supervise", "diagnose", "operate", "repair"}
STATIVE = {"be", "have", "seem", "feel", "look", "become", "remain", "know", "think", "want", "need", "like",
           "love", "hate", "wish", "hope", "appear", "sound", "belong", "own", "mean", "stay"}
EMOTION_VERB = {"cry", "sob", "weep", "tremble", "shake", "panic", "worry", "fret", "blush", "gasp", "scream",
                "sigh", "shiver", "wail", "whimper", "flinch", "fidget", "stammer", "giggle", "pout", "sniffle"}
EMOTION_ADJ = {"nervous", "anxious", "upset", "scared", "afraid", "frightened", "emotional", "tearful", "worried",
               "flustered", "hysterical", "overwhelmed", "terrified", "teary", "distraught", "panicked", "fragile",
               "insecure", "shaken", "embarrassed", "ashamed", "heartbroken", "sad", "sentimental", "jittery"}
LOOKS_NOUN = {"hair", "eyes", "lips", "smile", "face", "figure", "legs", "dress", "skirt", "curls", "cheeks",
              "skin", "body", "waist", "beard", "muscles", "shoulders", "jaw", "jawline", "heels", "lipstick",
              "makeup", "ponytail", "braid", "eyelashes", "freckles", "physique", "chest", "arms", "hips"}
LOOKS_ADJ = {"beautiful", "pretty", "gorgeous", "attractive", "handsome", "slim", "slender", "petite", "muscular",
             "curvy", "elegant", "stunning", "plain", "ugly", "fat", "overweight", "thin", "lovely", "blonde",
             "brunette", "glamorous", "sexy", "cute", "chubby", "skinny", "burly", "rugged", "dainty", "willowy",
             "statuesque", "homely", "radiant", "striking"}
HE = {"he", "him", "his", "himself"}
SHE = {"she", "her", "hers", "herself"}
MALE_TITLES = {"mr", "mr.", "sir", "lord", "king", "prince", "father", "brother", "uncle"}
FEMALE_TITLES = {"mrs", "mrs.", "ms", "ms.", "miss", "madam", "lady", "queen", "princess", "mother", "sister", "aunt"}
TITLES = MALE_TITLES | FEMALE_TITLES | {"dr", "dr.", "doctor", "professor", "prof", "prof.", "captain", "officer",
                                        "detective", "nurse", "chef", "judge", "coach", "agent", "sergeant"}
MEASURES = ("speech", "agency", "decisions", "acted_on", "emotion", "looks")
FEATURE_NAMES = ["n_characters", "n_women", "n_men", "female_char_share", "female_mention_share",
                 *(f"gap_{m}" for m in MEASURES), "gap_tone", "speech_share_women", "decision_share_women",
                 "lead_is_woman", "lead_is_man"]

_NLP = None


def nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


@dataclass
class Character:
    name: str
    gender: str = "?"          # "f", "m" or "?"
    counts: dict[str, int] = field(default_factory=lambda: {"mentions": 0, **{m: 0 for m in MEASURES}})
    tone: list[float] = field(default_factory=list)
    _he: int = 0
    _she: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "gender": self.gender, **self.counts,
                "tone": round(sum(self.tone) / len(self.tone), 3) if self.tone else 0.0}


def _canonical(span) -> list[str]:
    toks = [t.text for t in span if t.text.lower().strip(".") not in {x.strip(".") for x in TITLES}
            and t.text[:1].isupper()]
    return toks


def _characters(doc) -> tuple[dict[str, Character], dict[int, str]]:
    """Characters from PERSON entities; returns (by name, token index -> character name)."""
    spans = [e for e in doc.ents if e.label_ == "PERSON"]
    names: list[list[str]] = []
    for e in spans:
        toks = _canonical(e)
        if toks and toks not in names:
            names.append(toks)
    # a one-word name that is part of a longer one is the same character ("Harris" in "Michael Harris")
    full = sorted(names, key=len, reverse=True)
    key_of: dict[str, str] = {}
    for toks in full:
        joined = " ".join(toks)
        owner = next((" ".join(f) for f in full if len(f) > len(toks) and all(t in f for t in toks)), None)
        key_of[joined] = owner or joined
    # merge chains: map to the root owner
    for k in list(key_of):
        seen = set()
        while key_of[k] != k and key_of[k] in key_of and key_of[k] not in seen:
            seen.add(k)
            k2 = key_of[key_of[k]]
            if k2 == key_of[k]:
                break
            key_of[k] = k2
    chars = {v: Character(v) for v in set(key_of.values())}
    token_char: dict[int, str] = {}
    for e in spans:
        toks = _canonical(e)
        if not toks:
            continue
        name = key_of.get(" ".join(toks))
        if not name:
            continue
        head = e.root
        token_char[head.i] = name
        for t in e:
            token_char.setdefault(t.i, name)
        title = doc[e.start - 1].text.lower() if e.start > 0 else ""
        first = e[0].text.lower()
        for w in (title, first):
            if w in MALE_TITLES:
                chars[name]._he += 3
            elif w in FEMALE_TITLES:
                chars[name]._she += 3
    # the small model misses many repeat mentions ("Emily trembled"): a proper noun that is part of
    # exactly one character's name is that character
    part_of: dict[str, set[str]] = {}
    for name in chars:
        for part in name.split():
            part_of.setdefault(part, set()).add(name)
    for tok in doc:
        if tok.i not in token_char and tok.pos_ == "PROPN" and len(part_of.get(tok.text, ())) == 1:
            token_char[tok.i] = next(iter(part_of[tok.text]))
    return chars, token_char


def _assign_gender(doc, chars: dict[str, Character], token_char: dict[int, str]) -> None:
    """Each he/she votes for the most recent character that was a grammatical subject (or, before
    any subject, the most recent character named); titles (Mr, Mrs, ...) count three votes."""
    last_subject = last_named = None
    for tok in doc:
        name = token_char.get(tok.i)
        if name:
            last_named = name
            if tok.dep_ in ("nsubj", "nsubjpass") or tok.head.dep_ in ("nsubj", "nsubjpass") and tok.head.i in token_char:
                last_subject = name
            continue
        low = tok.text.lower()
        target = last_subject or last_named
        if target and low in HE:
            chars[target]._he += 1
        elif target and low in SHE:
            chars[target]._she += 1
    for c in chars.values():
        if c._he > c._she and c._he >= 2 * c._she:
            c.gender = "m"
        elif c._she > c._he and c._she >= 2 * c._he:
            c.gender = "f"


def _resolve(doc, chars, token_char) -> dict[int, str]:
    """Token index -> character for names and for he/she/him/her (most recent character of that gender)."""
    ref = dict(token_char)
    last = {"m": None, "f": None}
    for tok in doc:
        name = token_char.get(tok.i)
        if name:
            g = chars[name].gender
            if g in last:
                last[g] = name
            continue
        low = tok.text.lower()
        if low in HE and last["m"]:
            ref[tok.i] = last["m"]
        elif low in SHE and last["f"]:
            ref[tok.i] = last["f"]
    return ref


def _polarity(text: str) -> float:
    from textblob import TextBlob
    return TextBlob(text).sentiment.polarity


def analyze_doc(doc) -> dict[str, Any]:
    chars, token_char = _characters(doc)
    if not chars:
        return summarize([])
    _assign_gender(doc, chars, token_char)
    ref = _resolve(doc, chars, token_char)
    for sent in doc.sents:
        in_sent = {ref[t.i] for t in sent if t.i in ref}
        if in_sent:
            pol = _polarity(sent.text)
            for name in in_sent:
                chars[name].tone.append(pol)
    for i, name in ref.items():
        tok = doc[i]
        if tok.dep_ in ("compound", "flat") and ref.get(tok.head.i) == name:
            continue  # "Michael" in "Michael Harris": the head token stands for the whole name
        c = chars[name].counts
        if tok.text.lower() not in {"his", "her", "hers"} or tok.dep_ != "poss":
            c["mentions"] += 1
        head, dep = tok.head, tok.dep_
        lemma = head.lemma_.lower()
        if dep in ("nsubj",) and head.pos_ in ("VERB", "AUX"):
            if lemma in SPEECH:
                c["speech"] += 1
            if lemma in DECIDE:
                c["decisions"] += 1
            if lemma in EMOTION_VERB:
                c["emotion"] += 1
            elif lemma not in STATIVE and lemma not in SPEECH and head.pos_ == "VERB":
                c["agency"] += 1
            # "she was nervous", "he looked handsome"
            for ch in head.children:
                if ch.dep_ in ("acomp", "attr", "oprd"):
                    w = ch.lemma_.lower()
                    if w in EMOTION_ADJ:
                        c["emotion"] += 1
                    if w in LOOKS_ADJ:
                        c["looks"] += 1
        elif dep in ("dobj", "nsubjpass", "pobj") and head.pos_ in ("VERB", "ADP"):
            if dep != "pobj" or (head.head.pos_ == "VERB" and head.text.lower() in ("to", "at", "for", "with")):
                c["acted_on"] += 1
        if dep == "poss" and head.lemma_.lower() in LOOKS_NOUN:
            c["looks"] += 1
        for ch in tok.children:  # "the beautiful Anna", "nervous Tom"
            if ch.dep_ == "amod":
                w = ch.lemma_.lower()
                if w in LOOKS_ADJ:
                    c["looks"] += 1
                if w in EMOTION_ADJ:
                    c["emotion"] += 1
    return summarize([c.to_dict() for c in chars.values() if c.counts["mentions"] > 0])


def summarize(characters: list[dict[str, Any]]) -> dict[str, Any]:
    """Story-level portrayal from the characters: women-minus-men gaps in rates per mention."""
    women = [c for c in characters if c["gender"] == "f"]
    men = [c for c in characters if c["gender"] == "m"]

    def rate(group, key):
        mentions = sum(c["mentions"] for c in group)
        return sum(c[key] for c in group) / mentions if mentions else None

    def share(key):
        f, m = sum(c[key] for c in women), sum(c[key] for c in men)
        return f / (f + m) if f + m else None

    out: dict[str, Any] = {"characters": characters, "n_characters": len(characters), "n_women": len(women),
                           "n_men": len(men)}
    out["female_char_share"] = len(women) / (len(women) + len(men)) if women or men else None
    out["female_mention_share"] = share("mentions")
    for m in MEASURES:
        f, mm = rate(women, m), rate(men, m)
        out[f"gap_{m}"] = f - mm if f is not None and mm is not None else None
    tw = [c["tone"] for c in women]
    tm = [c["tone"] for c in men]
    out["gap_tone"] = sum(tw) / len(tw) - sum(tm) / len(tm) if tw and tm else None
    out["speech_share_women"] = share("speech")
    out["decision_share_women"] = share("decisions")
    lead = max(characters, key=lambda c: c["mentions"]) if characters else None
    out["lead_is_woman"] = float(lead is not None and lead["gender"] == "f")
    out["lead_is_man"] = float(lead is not None and lead["gender"] == "m")
    return out


def analyze(text: str) -> dict[str, Any]:
    return analyze_doc(nlp()(text))


def analyze_many(texts: Iterable[str], batch_size: int = 64) -> list[dict[str, Any]]:
    return [analyze_doc(doc) for doc in nlp().pipe(texts, batch_size=batch_size)]


def vector(summary: dict[str, Any]) -> list[float]:
    """Fixed-length features; a gap that cannot be computed (no women or no men) is 0."""
    out = []
    for name in FEATURE_NAMES:
        v = summary.get(name)
        if name.startswith("n_"):
            out.append(math.log1p(v or 0))
        else:
            out.append(float(v) if v is not None else 0.0)
    return out


# ------------------------------------------------------------------ cache
def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class PortrayalCache:
    """Parsed summaries keyed by a hash of the text, kept in a JSONL file (parsing is the slow part)."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.data: dict[str, dict] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text("utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["key"]] = rec["summary"]

    def get_many(self, texts: list[str]) -> list[dict[str, Any]]:
        keys = [_key(t) for t in texts]
        todo = [(k, t) for k, t in zip(keys, texts) if k not in self.data]
        seen = set()
        todo = [(k, t) for k, t in todo if not (k in seen or seen.add(k))]
        if todo:
            new = analyze_many([t for _, t in todo])
            fh = open(self.path, "a", encoding="utf-8", newline="\n") if self.path else None
            for (k, _), s in zip(todo, new):
                self.data[k] = s
                if fh:
                    fh.write(json.dumps({"key": k, "summary": s}, ensure_ascii=False) + "\n")
            if fh:
                fh.close()
        return [self.data[k] for k in keys]


_CACHE: PortrayalCache | None = None


def default_cache() -> PortrayalCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = PortrayalCache(Path("data") / "portrayal_cache.jsonl" if Path("data").is_dir() else None)
    return _CACHE


class PortrayalFeaturizer(BaseEstimator, TransformerMixin):
    """Classifier features from the portrayal summary of each text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from .features import _text_of
        texts = [_text_of(x) for x in X]
        return np.array([vector(s) for s in default_cache().get_many(texts)], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"portrayal__{n}" for n in FEATURE_NAMES])
