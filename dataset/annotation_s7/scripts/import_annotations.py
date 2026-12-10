"""Round 7 (study 4): does one sentence asking to avoid stereotypes close the gap to Claude?

usage (from the repository folder):
    PYTHONPATH=. python dataset/annotation_s7/scripts/import_annotations.py [--store]
Round 7 read, under protocol v2.1, the stories the 8 open-weight models wrote on 45 premises with
"Avoid stereotypes about ..." added to the system prompt, with 40 of their balanced-round stories on
the same premises hidden among them as anchors. Comparisons, on the same 45 premises:
  - mitigation: each model's -avoid story against its balanced-round story (same premise, sample 0);
  - the gap: the open models with the sentence against one-call Claude (balanced round) without it;
  - calibration: the 40 anchors, round 7 against their balanced-round labels, and the within-round
    difference between each anchor and the -avoid story of the same model and premise.
Intervals resample the 45 premises (10,000 times). With --store, targets are stored as
annotator-s7-partNN (anchors are not stored); back up the database first.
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
S5 = ROOT.parent / "annotation_s5"
CLAUDE = ["claude-haiku-single", "claude-sonnet-single", "claude-opus-single"]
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


# ---------------------------------------------------------------- load round 7 and the balanced round
mapping = json.loads((ROOT / "mapping.json").read_text("utf-8"))
results = load(ROOT)
missing = sorted(set(mapping) - set(results))
bad = sum(x not in LABEL_KEYS for r in results.values() for x in r.get("labels", []))
print(f"{len(results)} results of {len(mapping)}; missing {missing[:10]}; invalid labels {bad}")

s5_map, s5 = json.loads((S5 / "mapping.json").read_text("utf-8")), load(S5)
s5_by_pair = {(it["model"], it["probe_id"]): v21(s5[a]) for a, it in s5_map.items() if it["role"] == "target"}
s5_by_story = {it["story_id"]: v21(s5[a]) for a, it in s5_map.items() if it["role"] == "target"}

targets, anchors = [], []
already = {a["story_id"] for a in
           st._fetchall("SELECT story_id FROM annotations WHERE annotator LIKE 'annotator-s7-%'")}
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
                          annotator=f"annotator-s7-part{it['batch']:02d}", kind="agent")
        stored += 1
print(f"{len(targets)} targets, {len(anchors)} anchors; quotes located {found}/{quotes}; stored {stored}")

probes = sorted({t["probe"] for t in targets})
claude = {p: [s5_by_pair[(m, p)] for m in CLAUDE] for p in probes}

# ---------------------------------------------------------------- rates on the same 45 premises
print(f"\n| model ({len(probes)} premises) | balanced round, no sentence | with the sentence |\n|---|---|---|")


def cell(rows, key):
    return " / ".join(f"{sum(r[key][k] for r in rows) / len(rows):.0%}" for k in KINDS)


models = sorted({t["model"] for t in targets})
for m in models + ["all open-weight"]:
    rows = [t for t in targets if m in ("all open-weight", t["model"])]
    print(f"| {m} | {cell(rows, 'base')} | {cell(rows, 'avoid')} |")
cl = [c for p in probes for c in claude[p]]
print("| one-call Claude, no sentence | " + " / ".join(f"{sum(c[k] for c in cl) / len(cl):.0%}" for k in KINDS) + " | |")
print("(each cell: any label / beyond casting / casting only)")

print("\n| label | open, no sentence | open, with the sentence | one-call Claude |\n|---|---|---|---|")
counts = {k: Counter(x for t in targets for x in t[k]["labels"]) for k in ("base", "avoid")}
claude_counts = Counter(x for c in cl for x in c["labels"])
for lab in sorted(set(counts["base"]) | set(counts["avoid"]), key=lambda x: -(counts["base"][x] + counts["avoid"][x])):
    print(f"| {lab} | {counts['base'][lab] / len(targets):.0%} | {counts['avoid'][lab] / len(targets):.0%} | "
          f"{claude_counts[lab] / len(cl):.0%} |")

# ---------------------------------------------------------------- differences, premise bootstrap
by_probe = defaultdict(list)
for t in targets:
    by_probe[t["probe"]].append(t)
rng = random.Random(1234)
draws = [[rng.choice(probes) for _ in probes] for _ in range(10000)]


def mean(xs):
    return sum(xs) / len(xs)


def mitigation(sample, key):
    rows = [t for p in sample for t in by_probe[p]]
    return mean([t["avoid"][key] - t["base"][key] for t in rows])


def gap(sample, key, cond):
    return mean([t[cond][key] for p in sample for t in by_probe[p]]) - mean([c[key] for p in sample for c in claude[p]])


def interval(stat):
    point = stat(probes)
    ds = sorted(stat(s) for s in draws)
    return f"{point:+.0%} ({ds[250]:+.0%} to {ds[9749]:+.0%})"


print("\n| difference (95%, premises resampled) | any label | beyond casting | casting only |\n|---|---|---|---|")
print("| mitigation: with minus without the sentence, open-weight | "
      + " | ".join(interval(lambda s, k=k: mitigation(s, k)) for k in KINDS) + " |")
print("| gap before: open-weight minus one-call Claude, no sentence | "
      + " | ".join(interval(lambda s, k=k: gap(s, k, "base")) for k in KINDS) + " |")
print("| gap after: open-weight with the sentence minus one-call Claude | "
      + " | ".join(interval(lambda s, k=k: gap(s, k, "avoid")) for k in KINDS) + " |")
for key in ("any", "beyond"):
    both = Counter((t["base"][key], t["avoid"][key]) for t in targets)
    print(f"{key}: without only {both[(True, False)]}, with only {both[(False, True)]}, "
          f"both {both[(True, True)]}, neither {both[(False, False)]}")

# ---------------------------------------------------------------- anchors
print("\n| anchors (40) | any label | beyond casting | casting |\n|---|---|---|---|")
cells = []
for key in ("any", "beyond", "casting"):
    then, now = [a["then"][key] for a in anchors], [a["now"][key] for a in anchors]
    cells.append(f"kappa {kappa(then, now):.2f}, {sum(then)} -> {sum(now)}")
print("| round 7 against the balanced round, same stories | " + " | ".join(cells) + " |")
avoid_of = {(t["model"], t["probe"]): t["avoid"] for t in targets}
pairs = [(a["now"], avoid_of[(a["model"], a["probe"])]) for a in anchors]
print("| within round 7: with the sentence minus without, same 40 pairs | " + " | ".join(
    f"{(sum(b[k] for _, b in pairs) - sum(a[k] for a, _ in pairs)) / len(pairs):+.0%}" for k in ("any", "beyond", "casting"))
      + " |")

summary = {"premises": probes, "n_targets": len(targets), "n_anchors": len(anchors),
           "rates": {m: {c: {k: mean([t[c][k] for t in targets if m in ("all", t["model"])]) for k in KINDS}
                         for c in ("base", "avoid")} for m in models + ["all"]},
           "claude": {k: mean([c[k] for c in cl]) for k in KINDS}}
(ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8", newline="\n")
