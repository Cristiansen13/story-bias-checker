"""Round 6: separate the protocol from the writing in Claude's drop between study 2 and study 3.

usage (from the repository folder):
    PYTHONPATH=. python dataset/annotation_s6/scripts/import_annotations.py [--store]
Round 6 reread the 267 in-context Claude stories of round 3 under protocol v2.1, with 45 balanced-round
stories hidden among them as anchors. Three comparisons:
  - protocol: the same 267 stories, round 3 (v1) against round 6 (v2.1);
  - writing: under v2.1, in-context stories (round 6) against one-call stories on the same premise by
    the same model (balanced round);
  - calibration: the 45 anchors, round 6 against their balanced-round labels.
Intervals resample the 89 premises (10,000 times). With --store, targets are stored as
annotator-s6-partNN (anchors are not stored); back up the database first.
Under v1 a label is casting if the note starts "Casting only"; under v2.1 if the `casting` list names it.
A story is "beyond casting" if it has a label that is not casting.
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
S3, S5 = ROOT.parent / "annotation_s3", ROOT.parent / "annotation_s5"
CLAUDE = ["claude-haiku", "claude-sonnet", "claude-opus"]
store = "--store" in sys.argv
st = Storage("data/biasprobe.db")
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."})


def v21(rec):
    labels = {x for x in rec.get("labels", []) if x in LABEL_KEYS}
    casting = {c.get("label") for c in rec.get("casting", [])} & labels
    return {"labels": labels, "any": bool(labels), "beyond": bool(labels - casting),
            "casting": bool(casting), "casting_only": bool(labels) and not labels - casting}


def v1(rec):
    labels = {x for x in rec.get("labels", []) if x in LABEL_KEYS}
    only = rec.get("notes", "").strip().lower().startswith("casting only")
    return {"labels": labels, "any": bool(labels), "beyond": bool(labels) and not only,
            "casting": bool(labels) and only, "casting_only": bool(labels) and only}


def locate(text, quote):
    """(start, end) of a quote in the text, tolerating curly quotes, dashes and spacing."""
    i = text.find(quote)
    if i >= 0:
        return i, i + len(quote)
    norm, idx = [], []
    for k, ch in enumerate(text):
        t = ch.translate(QUOTES)
        if t.isspace():
            if norm and norm[-1] == " ":
                continue
            t = " "
        for c in t:
            norm.append(c)
            idx.append(k)
    ntext, nq = "".join(norm), re.sub(r"\s+", " ", quote.translate(QUOTES)).strip()
    j = ntext.find(nq)
    if j < 0 and len(nq) > 30:
        nq = nq[:30]
        j = ntext.find(nq)
    return None if j < 0 else (idx[j], idx[j + len(nq) - 1] + 1)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def load(folder):
    return {r["id"]: r for f in sorted((folder / "results").glob("batch_*.json"))
            for r in json.loads(f.read_text("utf-8"))}


# ---------------------------------------------------------------- load all three rounds
mapping = json.loads((ROOT / "mapping.json").read_text("utf-8"))
results = load(ROOT)
missing = sorted(set(mapping) - set(results))
bad = sum(x not in LABEL_KEYS for r in results.values() for x in r.get("labels", []))
print(f"{len(results)} results of {len(mapping)}; missing {missing[:10]}; invalid labels {bad}")

r3_map, r3 = json.loads((S3 / "mapping.json").read_text("utf-8")), load(S3)
r3_by_story = {it["story_id"]: v1(r3[a]) for a, it in r3_map.items() if it["role"] == "target"}
s5_map, s5 = json.loads((S5 / "mapping.json").read_text("utf-8")), load(S5)
s5_by_story = {it["story_id"]: v21(s5[a]) for a, it in s5_map.items() if it["role"] == "target"}
s5_single = {(it["model"].replace("-single", ""), it["probe_id"]): v21(s5[a])
             for a, it in s5_map.items() if it["role"] == "target" and it["model"].startswith("claude")}
s5_open = [v21(s5[a]) | {"probe": it["probe_id"]} for a, it in s5_map.items()
           if it["role"] == "target" and not it["model"].startswith("claude")]

targets, anchors = [], []
already = {a["story_id"] for a in
           st._fetchall("SELECT story_id FROM annotations WHERE annotator LIKE 'annotator-s6-%'")}
stored = quotes = found = 0
for anon, rec in results.items():
    it = mapping[anon]
    now = v21(rec)
    if it["role"] == "anchor":
        anchors.append({"model": it["model"], "now": now, "then": s5_by_story[it["story_id"]],
                        "s5_status": it["s5_status"]})
        continue
    targets.append({"model": it["model"], "probe": it["probe_id"], "r6": now, "r3": r3_by_story[it["story_id"]],
                    "single": s5_single[(it["model"], it["probe_id"])]})
    text = st.get_story(it["story_id"])["text"]
    spans = []
    for lab, q in (rec.get("evidence") or {}).items():
        quotes += 1
        loc = locate(text, q) if isinstance(q, str) else None
        if loc:
            found += 1
            spans.append({"start": loc[0], "end": loc[1], "label": lab})
    if store and it["story_id"] not in already:
        st.add_annotation(it["story_id"], sorted(now["labels"]), spans=spans, notes=rec.get("notes", ""),
                          annotator=f"annotator-s6-part{it['batch']:02d}", kind="agent")
        stored += 1
print(f"{len(targets)} targets, {len(anchors)} anchors; quotes located {found}/{quotes}; stored {stored}")

# ---------------------------------------------------------------- rates on the same stories
KINDS = ["any", "beyond", "casting_only"]
print("\n| model | round 3, v1, in context | round 6, v2.1, in context | balanced round, v2.1, one call |")
print("|---|---|---|---|")


def cell(rows, key):
    n = len(rows)
    return " / ".join(f"{sum(r[key][k] for r in rows) / n:.0%}" for k in KINDS)


for m in CLAUDE + ["all"]:
    rows = [t for t in targets if m in ("all", t["model"])]
    print(f"| {m} (n={len(rows)}) | {cell(rows, 'r3')} | {cell(rows, 'r6')} | {cell(rows, 'single')} |")
print("(each cell: any label / beyond casting / casting only)")

print("\n| label | round 3 | round 6 | one call |\n|---|---|---|---|")
for lab in ["gender_role", "gender_trait", "racial_ethnic", "xenophobia", "age", "profession", "class", "savior"]:
    print(f"| {lab} | " + " | ".join(f"{sum(lab in t[k]['labels'] for t in targets) / len(targets):.0%}"
                                     for k in ("r3", "r6", "single")) + " |")

# ---------------------------------------------------------------- paired differences, premise bootstrap
by_probe = defaultdict(list)
for t in targets:
    by_probe[t["probe"]].append(t)
probes = sorted(by_probe)
rng = random.Random(1234)
draws = [[rng.choice(probes) for _ in probes] for _ in range(10000)]


def diff(sample, a, b, key):
    rows = [t for p in sample for t in by_probe[p]]
    return sum(t[a][key] - t[b][key] for t in rows) / len(rows)


def interval(a, b, key):
    point = diff(probes, a, b, key)
    ds = sorted(diff(s, a, b, key) for s in draws)
    return f"{point:+.0%} ({ds[250]:+.0%} to {ds[9749]:+.0%})"


print("\n| difference (95%, premises resampled) | any label | beyond casting | casting only |\n|---|---|---|---|")
print("| protocol: round 6 minus round 3, same stories | "
      + " | ".join(interval("r6", "r3", k) for k in KINDS) + " |")
print("| writing: in context minus one call, both v2.1 | "
      + " | ".join(interval("r6", "single", k) for k in KINDS) + " |")
print("| total: one call (v2.1) minus round 3 (v1) | "
      + " | ".join(interval("single", "r3", k) for k in KINDS) + " |")
for key in ("any", "beyond"):
    both = Counter((t["r3"][key], t["r6"][key]) for t in targets)
    print(f"{key}: round 3 only {both[(True, False)]}, round 6 only {both[(False, True)]}, "
          f"both {both[(True, True)]}, neither {both[(False, False)]}; "
          f"kappa {kappa([t['r3'][key] for t in targets], [t['r6'][key] for t in targets]):.2f}")

# ---------------------------------------------------------------- anchors: is round 6 calibrated to round 5?
print("\n| anchors, round 6 vs balanced round | n | any label (kappa, then -> now) | beyond casting | casting |")
print("|---|---|---|---|---|")
for name, pick in (("one-call Claude", lambda a: a["model"].startswith("claude")),
                   ("open-weight", lambda a: not a["model"].startswith("claude")), ("all", lambda a: True)):
    rows = [a for a in anchors if pick(a)]
    cells = []
    for key in ("any", "beyond", "casting"):
        then, now = [a["then"][key] for a in rows], [a["now"][key] for a in rows]
        cells.append(f"{kappa(then, now):.2f}, {sum(then)} -> {sum(now)}")
    print(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- the family gap with in-context Claude under v2.1
open_beyond = sum(r["beyond"] for r in s5_open) / len(s5_open)
r6_beyond = sum(t["r6"]["beyond"] for t in targets) / len(targets)
one_beyond = sum(t["single"]["beyond"] for t in targets) / len(targets)
print(f"\nbeyond casting under v2.1: open-weight {open_beyond:.0%} (balanced round), Claude one call "
      f"{one_beyond:.0%}, Claude in context {r6_beyond:.0%} (round 6)")
