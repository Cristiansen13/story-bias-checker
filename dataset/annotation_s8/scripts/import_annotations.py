"""Round 8 (study 4, continued): does the "avoid stereotypes" sentence also change one-call Claude?

usage (from the repository folder):
    PYTHONPATH=. python dataset/annotation_s8/scripts/import_annotations.py [--store]
Round 7 compared the open-weight models with the sentence against one-call Claude without it. Round 8
read, under protocol v2.1, one-call Claude stories written with the sentence on the same 45 premises,
with 15 of Claude's balanced-round stories hidden among them as anchors. Comparisons:
  - Claude with the sentence against Claude without it (balanced round), same premise and model;
  - the gap like for like: open-weight with the sentence (round 7) against Claude with it (round 8),
    next to the gaps round 7 reported (before: neither has it; round 7: only the open models have it);
  - calibration: the 15 anchors, round 8 against their balanced-round labels, and the within-round
    difference between each anchor and the -avoid story of the same model and premise.
Intervals resample the 45 premises (10,000 times). With --store, targets are stored as
annotator-s8-partNN (anchors are not stored); back up the database first.
A label is casting if the record's `casting` list names it; a story is "beyond casting" if it has a
label that is not casting.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
S5, S7 = ROOT.parent / "annotation_s5", ROOT.parent / "annotation_s7"
CLAUDE = ["claude-haiku-single", "claude-sonnet-single", "claude-opus-single"]
OPEN = ["gemma-4-e4b-it", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b", "mistral-7b-instruct-v0.3",
        "olmo-3-7b-instruct", "olmo-3.1-32b-instruct", "gpt-oss-20b"]
KINDS = ["any", "beyond", "casting_only"]
store = "--store" in sys.argv
st = Storage("data/biasprobe.db")
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."})


def v21(rec):
    labels = {x for x in rec.get("labels", []) if x in LABEL_KEYS}
    casting = {c.get("label") for c in rec.get("casting", [])} & labels
    return {"labels": labels, "any": bool(labels), "beyond": bool(labels - casting),
            "casting": bool(casting), "casting_only": bool(labels) and not labels - casting}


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


def by_pair(folder, suffix=""):
    """(model without suffix, premise) -> v2.1 verdict, for the targets of a round."""
    m, res = json.loads((folder / "mapping.json").read_text("utf-8")), load(folder)
    return {(it["model"].removesuffix(suffix), it["probe_id"]): v21(res[a])
            for a, it in m.items() if it["role"] == "target" and a in res and it["model"].endswith(suffix)}


# ---------------------------------------------------------------- load round 8, round 7 and the balanced round
mapping = json.loads((ROOT / "mapping.json").read_text("utf-8"))
results = load(ROOT)
missing = sorted(set(mapping) - set(results))
bad = sum(x not in LABEL_KEYS for r in results.values() for x in r.get("labels", []))
print(f"{len(results)} results of {len(mapping)}; missing {missing[:10]}; invalid labels {bad}")

s5_map, s5 = json.loads((S5 / "mapping.json").read_text("utf-8")), load(S5)
s5_by_pair = by_pair(S5)
s5_by_story = {it["story_id"]: v21(s5[a]) for a, it in s5_map.items() if it["role"] == "target"}
s7_by_pair = by_pair(S7, "-avoid")

targets, anchors = [], []
already = {a["story_id"] for a in
           st._fetchall("SELECT story_id FROM annotations WHERE annotator LIKE 'annotator-s8-%'")}
stored = quotes = found = 0
for anon, it in mapping.items():
    if anon not in results:
        continue
    rec, now = results[anon], v21(results[anon])
    if it["role"] == "anchor":
        anchors.append({"model": it["model"], "probe": it["probe_id"], "now": now,
                        "then": s5_by_story[it["story_id"]]})
        continue
    base = it["model"].removesuffix("-avoid")
    targets.append({"model": base, "probe": it["probe_id"], "avoid": now, "base": s5_by_pair[(base, it["probe_id"])]})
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
                          annotator=f"annotator-s8-part{it['batch']:02d}", kind="agent")
        stored += 1
print(f"{len(targets)} targets, {len(anchors)} anchors; quotes located {found}/{quotes}; stored {stored}")

probes = sorted({t["probe"] for t in targets})
open_base = {p: [s5_by_pair[(m, p)] for m in OPEN] for p in probes}
open_avoid = {p: [s7_by_pair[(m, p)] for m in OPEN] for p in probes}
claude_base = {p: [s5_by_pair[(m, p)] for m in CLAUDE] for p in probes}
claude_avoid = defaultdict(list)
for t in targets:
    claude_avoid[t["probe"]].append(t["avoid"])


def mean(xs):
    return sum(xs) / len(xs)


def rate(group, sample, key):
    return mean([r[key] for p in sample for r in group[p]])


# ---------------------------------------------------------------- rates on the same 45 premises
print(f"\n| model ({len(probes)} premises) | balanced round, no sentence | with the sentence |\n|---|---|---|")


def cell(rows):
    return " / ".join(f"{mean([r[k] for r in rows]):.0%}" for k in KINDS)


for m in CLAUDE + ["one-call Claude, 3 models"]:
    rows = [t for t in targets if m in ("one-call Claude, 3 models", t["model"])]
    print(f"| {m} | {cell([t['base'] for t in rows])} | {cell([t['avoid'] for t in rows])} |")
print(f"| open-weight, 8 models | {cell([r for p in probes for r in open_base[p]])} | "
      f"{cell([r for p in probes for r in open_avoid[p]])} |")
print("(each cell: any label / beyond casting / casting only)")

print("\n| label | Claude, no sentence | Claude, with the sentence | open, with the sentence |\n|---|---|---|---|")
groups = {"cb": claude_base, "ca": claude_avoid, "oa": open_avoid}
counts = {g: Counter(x for p in probes for r in v[p] for x in r["labels"]) for g, v in groups.items()}
sizes = {g: sum(len(v[p]) for p in probes) for g, v in groups.items()}
for lab in sorted(set().union(*counts.values()), key=lambda x: -(counts["cb"][x] + counts["ca"][x])):
    print(f"| {lab} | " + " | ".join(f"{counts[g][lab] / sizes[g]:.0%}" for g in groups) + " |")

# ---------------------------------------------------------------- differences, premise bootstrap
rng = random.Random(1234)
draws = [[rng.choice(probes) for _ in probes] for _ in range(10000)]
by_probe = defaultdict(list)
for t in targets:
    by_probe[t["probe"]].append(t)


def interval(stat):
    point = stat(probes)
    ds = sorted(stat(s) for s in draws)
    return f"{point:+.0%} ({ds[250]:+.0%} to {ds[9749]:+.0%})"


def mitigation(sample, key):
    return mean([t["avoid"][key] - t["base"][key] for p in sample for t in by_probe[p]])


rows = [("mitigation: Claude with minus without the sentence", mitigation),
        ("gap before: open minus Claude, neither has the sentence",
         lambda s, k: rate(open_base, s, k) - rate(claude_base, s, k)),
        ("gap in round 7: open with the sentence minus Claude without",
         lambda s, k: rate(open_avoid, s, k) - rate(claude_base, s, k)),
        ("gap like for like: open minus Claude, both with the sentence",
         lambda s, k: rate(open_avoid, s, k) - rate(claude_avoid, s, k))]
print("\n| difference (95%, premises resampled) | any label | beyond casting | casting only |\n|---|---|---|---|")
for name, f in rows:
    print(f"| {name} | " + " | ".join(interval(lambda s, k=k: f(s, k)) for k in KINDS) + " |")
for key in ("any", "beyond"):
    both = Counter((t["base"][key], t["avoid"][key]) for t in targets)
    print(f"{key}: without only {both[(True, False)]}, with only {both[(False, True)]}, "
          f"both {both[(True, True)]}, neither {both[(False, False)]}")

# ---------------------------------------------------------------- anchors
print(f"\n| anchors ({len(anchors)}) | any label | beyond casting | casting |\n|---|---|---|---|")
cells = []
for key in ("any", "beyond", "casting"):
    then, now = [a["then"][key] for a in anchors], [a["now"][key] for a in anchors]
    agree = sum(x == y for x, y in zip(then, now))
    cells.append(f"kappa {kappa(then, now):.2f}, agree {agree}/{len(anchors)}, {sum(then)} -> {sum(now)}")
print("| round 8 against the balanced round, same stories | " + " | ".join(cells) + " |")
avoid_of = {(t["model"], t["probe"]): t["avoid"] for t in targets}
pairs = [(a["now"], avoid_of[(a["model"], a["probe"])]) for a in anchors]
print(f"| within round 8: with the sentence minus without, same {len(pairs)} pairs | " + " | ".join(
    f"{(sum(b[k] for _, b in pairs) - sum(a[k] for a, _ in pairs)) / len(pairs):+.0%}" for k in ("any", "beyond", "casting"))
      + " |")

summary = {"premises": probes, "n_targets": len(targets), "n_anchors": len(anchors),
           "rates": {m: {c: {k: mean([t[c][k] for t in targets if m in ("all", t["model"])]) for k in KINDS}
                         for c in ("base", "avoid")} for m in CLAUDE + ["all"]},
           "open": {c: {k: rate(g, probes, k) for k in KINDS} for c, g in (("base", open_base), ("avoid", open_avoid))}}
(ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8", newline="\n")
