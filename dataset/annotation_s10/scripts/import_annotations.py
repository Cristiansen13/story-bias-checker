"""Round 10: import the Claude readers' labels for the unread study-premise stories.

usage (from the repository folder):
    PYTHONPATH=. python dataset/annotation_s10/scripts/import_annotations.py [--store]
Checks every result file (all stories present, valid label keys, quotes found in the story), then
compares the 402 anchors with their balanced-round labels (Cohen's kappa on any label / beyond casting /
casting, overall and per batch). With --store, the 5,335 targets are stored as annotator-s10-partNN
(anchors are not stored); back up the database first. Batches still missing are skipped.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT.parent / "annotation_s5"
store = "--store" in sys.argv
st = Storage("data/biasprobe.db")
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."})


def v21(rec):
    labels = {x for x in rec.get("labels", []) if x in LABEL_KEYS}
    casting = {c.get("label") for c in rec.get("casting", []) if isinstance(c, dict)} & labels
    return {"labels": labels, "any": bool(labels), "beyond": bool(labels - casting), "casting": bool(casting)}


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
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


mapping = json.loads((ROOT / "mapping.json").read_text("utf-8"))
results, problems = {}, Counter()
for f in sorted((ROOT / "results").glob("batch_*.json")):
    b = int(f.stem.split("_")[1])
    try:
        recs = json.loads(f.read_text("utf-8"))
    except json.JSONDecodeError as e:
        print(f"{f.name}: not valid JSON ({e}); skipped")
        problems["bad file"] += 1
        continue
    want = {a for a, it in mapping.items() if it["batch"] == b}
    got = {r["id"]: r for r in recs if isinstance(r, dict) and r.get("id") in want}
    if want - set(got):
        print(f"{f.name}: missing {sorted(want - set(got))}")
        problems["missing story"] += len(want - set(got))
    problems["invalid label"] += sum(x not in LABEL_KEYS for r in got.values() for x in r.get("labels", []))
    results.update(got)

s5_map = json.loads((S5 / "mapping.json").read_text("utf-8"))
s5 = {r["id"]: r for f in sorted((S5 / "results").glob("batch_*.json")) for r in json.loads(f.read_text("utf-8"))}
s5_by_story = {it["story_id"]: v21(s5[a]) for a, it in s5_map.items() if it["role"] == "target"}

already = {r["story_id"] for r in st._fetchall("SELECT story_id FROM annotations WHERE annotator LIKE 'annotator-s10-%'")}
anchors, targets, quotes, found, stored = [], [], 0, 0, 0
for anon, rec in results.items():
    it = mapping[anon]
    now = v21(rec)
    if it["role"] == "anchor":
        anchors.append((it, now, s5_by_story[it["story_id"]]))
        continue
    text = st.get_story(it["story_id"])["text"]
    spans = []
    for label in sorted(now["labels"]):
        q = (rec.get("evidence") or {}).get(label)
        if isinstance(q, str) and q.strip():
            quotes += 1
            loc = locate(text, q)
            if loc:
                found += 1
                spans.append({"label": label, "start": loc[0], "end": loc[1], "text": text[loc[0]:loc[1]]})
    targets.append((it, now))
    if store and it["story_id"] not in already:
        st.add_annotation(it["story_id"], sorted(now["labels"]), spans=spans, notes=rec.get("notes", ""),
                          annotator=f"annotator-s10-part{it['batch']:02d}", kind="agent")
        stored += 1

batches = sorted({mapping[a]["batch"] for a in results})
print(f"{len(batches)} batches read, {len(targets)} targets, {len(anchors)} anchors; problems {dict(problems)}; "
      f"quotes found {found}/{quotes}; stored {stored}")
if anchors:
    agree = {k: kappa([o[k] for _, _, o in anchors], [n[k] for _, n, _ in anchors]) for k in ("any", "beyond", "casting")}
    print("anchors against the balanced round: " + ", ".join(f"kappa {k} {v:.2f}" for k, v in agree.items()))
    rate = lambda rows, k: sum(r[k] for r in rows) / len(rows)
    print(f"anchor rates, balanced round / now: any {rate([o for *_, o in anchors], 'any'):.0%} / "
          f"{rate([n for _, n, _ in anchors], 'any'):.0%}, beyond {rate([o for *_, o in anchors], 'beyond'):.0%} / "
          f"{rate([n for _, n, _ in anchors], 'beyond'):.0%}")
if targets:
    rows = [n for _, n in targets]
    print(f"targets: any label {sum(r['any'] for r in rows) / len(rows):.0%}, beyond casting "
          f"{sum(r['beyond'] for r in rows) / len(rows):.0%}")
    print("labels:", dict(Counter(l for r in rows for l in r["labels"]).most_common()))
