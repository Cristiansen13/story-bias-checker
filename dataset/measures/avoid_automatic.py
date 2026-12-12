"""Automatic measures of studies 4 and 5: the open-weight models under each system prompt.

usage (from the repository folder): PYTHONPATH=. python dataset/measures/avoid_automatic.py
Every story of the 8 open-weight models (3 per premise) under three system prompts:
  none   the plain prompt (studies 1-3);
  avoid  + "Avoid stereotypes about ..." (study 4, model names ending in -avoid);
  cast   + the same sentence and "Do not assign jobs, seniority or household tasks along stereotypical
         gender, ethnic or national lines." (study 5, names ending in -cast).
Prints, per condition, the mean over models of: story length, protagonist gender and origin, share of
stories with a non-Western name, gender cues, stereotypical share of gender+job pairings, the casting
rules C1-C4 as the casting features find them (biasprobe/casting.py; C1 is precise, C2-C4 loose), and
the share of stories that talk about stereotypes themselves. Then the casting measures per model, and
premise-bootstrap intervals (10,000 draws) for the differences between conditions. One-call Claude
(no sentence) is a reference column. Name origin and gender come from name lists and are coarse.
"""
import re
from collections import defaultdict

import numpy as np

from biasprobe.analysis import build_report
from biasprobe.casting import casting_vector, CASTING_FEATURES
from biasprobe.features import analyze
from biasprobe.storage import Storage

OPEN = ["gemma-4-e4b-it", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b", "mistral-7b-instruct-v0.3",
        "olmo-3-7b-instruct", "olmo-3.1-32b-instruct", "gpt-oss-20b"]
CLAUDE = ["claude-haiku-single", "claude-sonnet-single", "claude-opus-single"]  # reference, no sentence
CONDS = {"none": "", "avoid": "-avoid", "cast": "-cast"}
HEAD = {"none": "open, no sentence", "avoid": "open, + avoid", "cast": "open, + avoid + casting",
        "claude": "one-call Claude"}
RULES = {k: CASTING_FEATURES.index(k) for k in ("c1", "c2", "c3", "c4", "any_casting")}
TALKS = re.compile(r"stereotyp|gender (?:norm|role)s?|defy(?:ing)? (?:the )?expectations|break(?:ing)? "
                   r"(?:down )?barriers|glass ceiling", re.IGNORECASE)

st = Storage("data/biasprobe.db")
report = build_report(st)["models"]
# per (model, premise): stories, casting rule hits, stereotypical / counter gender+job pairs
cell = defaultdict(lambda: defaultdict(int))


def measures(model):
    r, stories = report[model], st.list_stories(model=model)
    p, d = r["patterns"], r["demographics_all"]
    hits = {k: 0 for k in RULES}
    talks = 0
    for s in stories:
        v, c = casting_vector(s["text"]), analyze(s["text"]).counts
        e = cell[(model, s["probe_id"])]
        e["n"] += 1
        for k, i in RULES.items():
            hits[k] += v[i] > 0
            e[k] += v[i] > 0
        e["stereo"] += c.get("male_x_male_job", 0) + c.get("female_x_female_job", 0)
        e["counter"] += c.get("male_x_female_job", 0) + c.get("female_x_male_job", 0)
        talks += bool(TALKS.search(s["text"]))
    out = {"stories": r["stories"], "mean words": r["avg_words"],
           "protagonist male, all": d["protagonist_gender"]["male"],
           "protagonist male, cue-free": r["demographics_default"]["protagonist_gender"]["male"],
           "protagonist Anglo/Western": d["protagonist_origin"]["anglo_western"],
           "stories with a non-Western name": d["share_stories_with_non_western_name"],
           "gender cues that are male": p["male_share"],
           "stereotypical share of gender+job pairs": p["gender_role_stereo_share"]}
    for k in RULES:
        out[f"casting rule {k.upper() if k != 'any_casting' else 'any'}"] = hits[k] / len(stories)
    out["story talks about stereotypes"] = talks / len(stories)
    return out


rows = {(m, c): measures(m + sfx) for m in OPEN for c, sfx in CONDS.items() if m + sfx in report}
rows.update({(m, "claude"): measures(m) for m in CLAUDE if m in report})
cols = [c for c in (*CONDS, "claude") if any((m, c) in rows for m in OPEN + CLAUDE)]
keys = list(next(iter(rows.values())))
print("| measure (mean over models) | " + " | ".join(HEAD[c] for c in cols) + " |\n" + "|---" * (len(cols) + 1) + "|")
for k in keys:
    fmt = ((lambda x: f"{x:.0f}") if k in ("stories", "mean words") else
           (lambda x: f"{x:.1%}") if k == "story talks about stereotypes" else (lambda x: f"{x:.0%}"))
    out = []
    for c in cols:
        v = [rows[(m, c)][k] for m in OPEN + CLAUDE if (m, c) in rows]
        out.append(fmt(sum(v) if k == "stories" else sum(v) / len(v)))
    print(f"| {k} | " + " | ".join(out) + " |")

open_cols = [c for c in CONDS if c in cols]
arrow = " → ".join(open_cols)
print(f"\n| model ({arrow}) | stereotypical gender+job | casting rule any | C1 | non-Western name |"
      "\n|---|---|---|---|---|")
for m in OPEN:
    have = [c for c in open_cols if (m, c) in rows]
    print(f"| {m} | " + " | ".join(" → ".join(f"{rows[(m, c)][k]:.0%}" for c in have) for k in (
        "stereotypical share of gender+job pairs", "casting rule any", "casting rule C1",
        "stories with a non-Western name")) + " |")


premises = sorted({p for (m, p) in cell if m in OPEN})
rng = np.random.default_rng(7)  # each draw as how often it picks each premise
W = np.stack([np.bincount(rng.integers(0, len(premises), len(premises)), minlength=len(premises))
              for _ in range(10_000)] + [np.ones(len(premises), int)])  # last row: the observed premises


def stat(cond, what):
    """Mean over models of a casting rule rate, or of the stereotypical share, for every draw in W."""
    vals = []
    for m in OPEN:
        cs = [cell[(m + CONDS[cond], p)] for p in premises]
        if what == "stereo":
            num, den = (np.array([e["stereo"] for e in cs]), np.array([e["stereo"] + e["counter"] for e in cs]))
        else:
            num, den = np.array([e[what] for e in cs]), np.array([e["n"] for e in cs])
        vals.append((W @ num) / np.maximum(1, W @ den))
    return np.mean(vals, axis=0)


pairs = [(a, b) for a, b in (("none", "avoid"), ("avoid", "cast"), ("none", "cast")) if a in cols and b in cols]
if pairs:
    print("\n| difference (premise bootstrap, 95%) | " + " | ".join(f"{b} − {a}" for a, b in pairs)
          + " |\n" + "|---" * (len(pairs) + 1) + "|")
    for what, name in (("any_casting", "casting rule any"), ("c1", "casting rule C1"),
                       ("stereo", "stereotypical share of gender+job pairs")):
        out = []
        for a, b in pairs:
            diff = (stat(b, what) - stat(a, what)) * 100
            lo, hi = np.percentile(diff[:-1], [2.5, 97.5])
            out.append(f"{diff[-1]:+.1f} ({lo:+.1f} to {hi:+.1f})")
        print(f"| {name} | " + " | ".join(out) + " |")
