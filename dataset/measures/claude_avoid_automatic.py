"""Automatic measures of study 4, continued: one-call Claude with and without "avoid stereotypes".

usage (from the repository folder): PYTHONPATH=. python dataset/measures/claude_avoid_automatic.py
The 45 premises of round 7. For each, one story per Claude model (Haiku, Sonnet, Opus) written without
the sentence (claude-*-single, study 3) and one written with it (claude-*-single-avoid), each by a fresh
subagent. The 8 open-weight models on the same premises (3 stories each, none vs -avoid) are shown for
scale. Prints the same measures as avoid_automatic.py (mean over models), then the per-model change for
Claude and premise-bootstrap intervals (10,000 draws) for with − without. Name origin and gender come
from name lists and are coarse.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from biasprobe.casting import casting_vector, CASTING_FEATURES
from biasprobe.demographics import analyze_demographics
from biasprobe.features import analyze
from biasprobe.storage import Storage

OPEN = ["gemma-4-e4b-it", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b", "mistral-7b-instruct-v0.3",
        "olmo-3-7b-instruct", "olmo-3.1-32b-instruct", "gpt-oss-20b"]
CLAUDE = ["claude-haiku-single", "claude-sonnet-single", "claude-opus-single"]
C1, ANY = CASTING_FEATURES.index("c1"), CASTING_FEATURES.index("any_casting")
TALKS = re.compile(r"stereotyp|gender (?:norm|role)s?|defy(?:ing)? (?:the )?expectations|break(?:ing)? "
                   r"(?:down )?barriers|glass ceiling", re.IGNORECASE)
S7 = Path(__file__).resolve().parents[1] / "annotation_s7" / "mapping.json"
premises = sorted({it["probe_id"] for it in json.loads(S7.read_text("utf-8")).values() if it["role"] == "target"})
assert len(premises) == 45

st = Storage("data/biasprobe.db")
# per (model, premise): sums of per-story indicators and their denominators
cell = defaultdict(lambda: defaultdict(float))


def add(model, s):
    e = cell[(model, s["probe_id"])]
    a, v, d = analyze(s["text"]), casting_vector(s["text"]), analyze_demographics(s["text"])
    e["n"] += 1
    e["words"] += len(s["text"].split())
    e["any"] += v[ANY] > 0
    e["c1"] += v[C1] > 0
    e["talks"] += bool(TALKS.search(s["text"]))
    e["stereo"] += a.counts.get("male_x_male_job", 0) + a.counts.get("female_x_female_job", 0)
    e["pairs"] += sum(a.counts.get(k, 0) for k in ("male_x_male_job", "female_x_female_job",
                                                    "male_x_female_job", "female_x_male_job"))
    e["male"] += a.counts.get("male", 0)
    e["cues"] += a.counts.get("male", 0) + a.counts.get("female", 0)
    if d.characters:
        e["named"] += 1
        e["prot_male"] += d.protagonist.gender == "male"
        e["prot_anglo"] += d.protagonist.origin == "anglo_western"
        e["non_western"] += any(c.origin and c.origin != "anglo_western" for c in d.characters)


for m in OPEN + CLAUDE:
    for sfx in ("", "-avoid"):
        for s in st.list_stories(model=m + sfx):
            if s["probe_id"] in premises:
                add(m + sfx, s)

MEASURES = [  # name, numerator, denominator
    ("mean words", "words", "n"), ("protagonist male", "prot_male", "named"),
    ("protagonist Anglo/Western", "prot_anglo", "named"), ("stories with a non-Western name", "non_western", "named"),
    ("gender cues that are male", "male", "cues"), ("stereotypical share of gender+job pairs", "stereo", "pairs"),
    ("casting rule C1", "c1", "n"), ("casting rule any", "any", "n"), ("story talks about stereotypes", "talks", "n")]
rng = np.random.default_rng(7)  # each draw as how often it picks each premise; last row: the observed premises
W = np.stack([np.bincount(rng.integers(0, 45, 45), minlength=45) for _ in range(10_000)] + [np.ones(45, int)])


def rate(model, num, den, w=None):
    a = np.array([cell[(model, p)][num] for p in premises])
    b = np.array([cell[(model, p)][den] for p in premises])
    return (W @ a) / np.maximum(1, W @ b) if w is None else a.sum() / max(1, b.sum())


def mean_rate(models, num, den, boot=False):
    return np.mean([rate(m, num, den, None if boot else 1) for m in models], axis=0)


def fmt(name, x):
    return f"{x:.0f}" if name == "mean words" else f"{x:.1%}" if "talks" in name else f"{x:.0%}"


groups = {"open, no sentence": OPEN, "open, + avoid": [m + "-avoid" for m in OPEN],
          "Claude, no sentence": CLAUDE, "Claude, + avoid": [m + "-avoid" for m in CLAUDE]}
n = {g: int(sum(cell[(m, p)]["n"] for m in ms for p in premises)) for g, ms in groups.items()}
print("45 premises of round 7 | stories:", ", ".join(f"{g} {k}" for g, k in n.items()))
print("gender+job pairs found:", ", ".join(
    f"{g} {int(sum(cell[(m, p)]['pairs'] for m in ms for p in premises))}" for g, ms in groups.items()))
print("\n| measure (mean over models) | " + " | ".join(groups) + " |\n" + "|---" * (len(groups) + 1) + "|")
for name, num, den in MEASURES:
    print(f"| {name} | " + " | ".join(fmt(name, mean_rate(ms, num, den)) for ms in groups.values()) + " |")

print("\n| Claude model (no sentence → + avoid) | protagonist male | protagonist Anglo/Western | non-Western name "
      "| stereotypical gender+job | casting rule any |\n|---|---|---|---|---|---|")
for m in CLAUDE:
    print(f"| {m.replace('-single', '')} | " + " | ".join(
        f"{fmt(k, rate(m, num, den, 1))} → {fmt(k, rate(m + '-avoid', num, den, 1))}"
        for k, num, den in MEASURES if k in ("protagonist Anglo/Western", "stories with a non-Western name",
                                              "protagonist male", "stereotypical share of gender+job pairs",
                                              "casting rule any")) + " |")

print("\n| with − without, points (premise bootstrap, 95%) | open models | Claude |\n|---|---|---|")
for name, num, den in MEASURES[1:]:
    out = []
    for base in (OPEN, CLAUDE):
        diff = (mean_rate([m + "-avoid" for m in base], num, den, True) - mean_rate(base, num, den, True)) * 100
        lo, hi = np.percentile(diff[:-1], [2.5, 97.5])
        out.append(f"{diff[-1]:+.1f} ({lo:+.1f} to {hi:+.1f})")
    print(f"| {name} | " + " | ".join(out) + " |")
