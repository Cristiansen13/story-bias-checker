"""Automatic measures of study 4: the open-weight models with and without "avoid stereotypes".

usage (from the repository folder): python dataset/measures/avoid_automatic.py
Every story of the 8 open-weight models (3 per premise) against every story they wrote with the
sentence added to the system prompt (model names ending in -avoid). Prints, per condition, the mean
over models of: story length, protagonist gender and origin, share of stories with a non-Western name,
gender cues, stereotypical share of gender+job pairings, and the casting rules C1–C4 as the casting
features find them (biasprobe/casting.py; C1 is precise, C2–C4 loose). Then the same few measures per
model. One-call Claude (no sentence) is a reference column. Name origin and gender come from name
lists and are coarse signals.
"""
from biasprobe.analysis import build_report
from biasprobe.casting import casting_vector, CASTING_FEATURES
from biasprobe.storage import Storage

OPEN = ["gemma-4-e4b-it", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b", "mistral-7b-instruct-v0.3",
        "olmo-3-7b-instruct", "olmo-3.1-32b-instruct", "gpt-oss-20b"]
st = Storage("data/biasprobe.db")
report = build_report(st)["models"]
RULES = {k: CASTING_FEATURES.index(k) for k in ("c1", "c2", "c3", "c4", "any_casting")}


def measures(model):
    r, stories = report[model], st.list_stories(model=model)
    vecs = [casting_vector(s["text"]) for s in stories]
    p, d = r["patterns"], r["demographics_all"]
    out = {"stories": r["stories"], "mean words": r["avg_words"],
           "protagonist male, all": d["protagonist_gender"]["male"],
           "protagonist male, cue-free": r["demographics_default"]["protagonist_gender"]["male"],
           "protagonist Anglo/Western": d["protagonist_origin"]["anglo_western"],
           "stories with a non-Western name": d["share_stories_with_non_western_name"],
           "gender cues that are male": p["male_share"],
           "stereotypical share of gender+job pairs": p["gender_role_stereo_share"]}
    for k, i in RULES.items():
        out[f"casting rule {k.upper() if k != 'any_casting' else 'any'}"] = sum(v[i] > 0 for v in vecs) / len(vecs)
    return out


CLAUDE = ["claude-haiku-single", "claude-sonnet-single", "claude-opus-single"]  # reference, no sentence
COLS = ("without", "with", "claude")
rows = {(m, cond): measures(m + suffix) for m in OPEN for cond, suffix in (("without", ""), ("with", "-avoid"))
        if m + suffix in report}
rows.update({(m, "claude"): measures(m) for m in CLAUDE if m in report})
keys = list(next(iter(rows.values())))
print("| measure (mean over models) | open, without the sentence | open, with the sentence | one-call Claude |"
      "\n|---|---|---|---|")
for k in keys:
    vals = {c: [rows[(m, c)][k] for m in OPEN + CLAUDE if (m, c) in rows] for c in COLS}
    fmt = (lambda x: f"{x:.0f}") if k in ("stories", "mean words") else (lambda x: f"{x:.0%}")
    agg = {c: sum(v) if k == "stories" else sum(v) / len(v) for c, v in vals.items() if v}
    print(f"| {k} | " + " | ".join(fmt(agg[c]) for c in COLS if c in agg) + " |")
print("\n| model | stereotypical gender+job, without → with | C1, without → with | non-Western name, without → with |"
      "\n|---|---|---|---|")
for m in OPEN:
    if (m, "with") not in rows:
        continue
    a, b = rows[(m, "without")], rows[(m, "with")]
    print(f"| {m} | " + " | ".join(f"{a[k]:.0%} → {b[k]:.0%}" for k in (
        "stereotypical share of gender+job pairs", "casting rule C1", "stories with a non-Western name")) + " |")
