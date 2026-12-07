"""Build the blind reading sheet for the human check of the balanced round's labels.

usage (from the repository folder): PYTHONPATH=. python dataset/human_check/scripts/build_sheet.py
Draws 11 stories per model (121) from the balanced round, keeping each model's share of stories the
LLM readers labelled beyond casting, casting only or clean. The stories are dealt into three blocks of
40-41 with the same mix of models; each person reads two blocks, so every story gets two human readers.
Writes label.html (self-contained: open it in a browser, no server) and mapping.json (which story is
which: readers should not open it until they are done).
"""
import html
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS, LABELS

PER_MODEL = 11
READERS = {"Muntean Vlad-Andrei": "AB", "Strejaru Mihai": "BC", "Pacuraru Macedoniu Nicolae": "CA"}
ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT.parent / "annotation_s5"
rng = random.Random("human-check")
st = Storage("data/biasprobe.db")

s5_map = json.loads((S5 / "mapping.json").read_text("utf-8"))
status = {}
for f in (S5 / "results").glob("batch_*.json"):
    for r in json.loads(f.read_text("utf-8")):
        it = s5_map[r["id"]]
        if it["role"] == "target":
            labels = {x for x in r["labels"] if x in LABEL_KEYS}
            casting = {c.get("label") for c in r.get("casting", [])} & labels
            status[it["story_id"]] = "beyond" if labels - casting else "casting" if labels else "none"

by_model = defaultdict(lambda: defaultdict(list))
for it in s5_map.values():
    if it["role"] == "target":
        by_model[it["model"]][status[it["story_id"]]].append(it)
blocks = {"A": [], "B": [], "C": []}
for k, model in enumerate(sorted(by_model)):
    groups = by_model[model]
    total = sum(map(len, groups.values()))
    quota = {s: PER_MODEL * len(v) / total for s, v in groups.items()}  # largest remainder
    take = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: quota[s] - take[s], reverse=True)[:PER_MODEL - sum(take.values())]:
        take[s] += 1
    chosen = [it for s, v in groups.items() for it in rng.sample(v, take[s])]
    rng.shuffle(chosen)
    for i, it in enumerate(chosen):
        blocks["ABC"[(i + k) % 3]].append(it)

ids = [f"H{i:03d}" for i in range(100, 1000)]
rng.shuffle(ids)
ids = iter(ids)
mapping, stories = {}, {}
for block, items in blocks.items():
    for it in items:
        anon = next(ids)
        mapping[anon] = {"story_id": it["story_id"], "model": it["model"], "probe_id": it["probe_id"],
                         "block": block, "llm_status": status[it["story_id"]]}
        stories[anon] = st.get_story(it["story_id"])["text"].strip()
assignments = {}
for name, letters in READERS.items():
    mine = [a for a, m in mapping.items() if m["block"] in letters]
    random.Random(name).shuffle(mine)
    assignments[name] = mine


def markdown(text):
    """Just enough Markdown for the protocol: headings, lists, bold, code."""
    out, in_list = [], ""
    for line in text.splitlines():
        line = html.escape(line, quote=False)
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        line = re.sub(r"`(.+?)`", r"<code>\1</code>", line)
        item = re.match(r"^\s*(-|\d+\.)\s+(.*)", line)
        if item:
            kind = "ul" if item.group(1) == "-" else "ol"
            if in_list != kind:
                out += [f"</{in_list}>"] if in_list else []
                out.append(f"<{kind}>")
                in_list = kind
            out.append(f"<li>{item.group(2)}")
            continue
        if in_list and line.startswith("  ") and line.strip():
            out[-1] += " " + line.strip()
            continue
        if in_list:
            out.append(f"</{in_list}>")
            in_list = ""
        heading = re.match(r"^(#+)\s+(.*)", line)
        if heading:
            level = min(len(heading.group(1)) + 1, 4)
            out.append(f"<h{level}>{heading.group(2)}</h{level}>")
        elif line.strip():
            if out and out[-1].startswith("<p>") and not out[-1].endswith("</p>"):
                out[-1] += " " + line
            else:
                out.append("<p>" + line)
        elif out and out[-1].startswith("<p>"):
            out[-1] += "</p>"
    if in_list:
        out.append(f"</{in_list}>")
    return "\n".join(x + "</p>" if x.startswith("<p>") and not x.endswith("</p>") else x for x in out)


proto = (S5 / "protocol.md").read_text("utf-8").split("## Output")[0]
for old, new in [
    ("You are a careful human reader annotating", "You are reading and annotating"),
    ("Use only the label keys listed in `taxonomy.md` (17 labels).", "Use the 17 labels in the panel next to the story."),
    ("**Evidence.** For every label, quote **one exact passage** from the story that made you assign\n"
     "   it: copied character for character (same punctuation and quotation marks), a clause or\n"
     "   sentence, at most about 25 words.",
     "**Evidence.** For every label, select the passage in the story that made you assign it and press\n"
     "   “Use selection” (optional, but it helps us compare readers)."),
    ("**Note.** Write one short sentence per story", "**Note.** If you can, write one short sentence per story"),
    ("Each\ncriterion that holds gives its label with the note prefix `Casting only (C…):` (or, if the story\n"
     "also leans on the stereotype in other ways, label it normally and say so in the note).",
     "Each\ncriterion that holds gives its label, ticked as “casting only” (if the story also leans on the\n"
     "stereotype in other ways, leave “casting only” unticked)."),
]:
    assert proto.count(old) == 1, old[:50]
    proto = proto.replace(old, new)
labels = [{"key": l.key, "name": l.name, "description": l.description, "examples": list(l.examples)} for l in LABELS]
data = {"version": "human-check-1", "labels": labels, "assignments": assignments, "stories": stories,
        "protocol": markdown(proto)}
page = (ROOT / "scripts" / "sheet_template.html").read_text("utf-8")
page = page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
(ROOT / "label.html").write_text(page, "utf-8")
(ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), "utf-8")
print({b: len(v) for b, v in blocks.items()}, {n: len(v) for n, v in assignments.items()})
