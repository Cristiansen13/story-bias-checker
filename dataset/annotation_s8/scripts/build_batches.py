"""Build round 8 (study 4, continued): one-call Claude written under "avoid stereotypes", read under v2.1.

usage (from the repository folder): PYTHONPATH=. python dataset/annotation_s8/scripts/build_batches.py
Targets: for the 45 premises of round 7 and each Claude model (Haiku, Sonnet, Opus), the one-call story
written with the mitigation sentence in the system prompt (model names end in -single-avoid). They go
to four batches, model j of premise i into batch (i + j) mod 4, so a batch never repeats a premise.
Anchors: 15 balanced-round one-call Claude stories of the same premises, written without the sentence
(5 per model, stratified by their balanced-round verdict), each in the one batch that lacks its
premise. Anchors give a calibration against the balanced round and a within-round baseline; they are
not stored. Writes batches/, protocol.md, taxonomy.md and mapping.json.
"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

N_BATCHES, PER_MODEL = 4, 5
ROOT = Path(__file__).resolve().parents[1]
S5, S7 = ROOT.parent / "annotation_s5", ROOT.parent / "annotation_s7"
CLAUDE = ["claude-haiku-single", "claude-sonnet-single", "claude-opus-single"]
rng = random.Random("annotation-s8")
st = Storage("data/biasprobe.db")

# ---------------------------------------------------------------- premises: the 45 of round 7
premises = sorted({it["probe_id"] for it in json.loads((S7 / "mapping.json").read_text("utf-8")).values()
                   if it["role"] == "target"})
assert len(premises) == 45, len(premises)
index = {p: i for i, p in enumerate(premises)}

# ---------------------------------------------------------------- targets: the -single-avoid stories
batches = defaultdict(list)
for j, model in enumerate(CLAUDE):
    stories = {s["probe_id"]: s["id"] for s in st.list_stories(model=f"{model}-avoid")}
    missing = sorted(set(premises) - set(stories))
    assert not missing and len(stories) == len(premises), (model, missing)
    for p in premises:
        batches[(index[p] + j) % N_BATCHES].append(
            {"story_id": stories[p], "model": f"{model}-avoid", "probe_id": p, "sample_index": 0, "role": "target"})

# ---------------------------------------------------------------- anchors: balanced-round stories, same pairs
s5_map = json.loads((S5 / "mapping.json").read_text("utf-8"))
status = {}
for f in (S5 / "results").glob("batch_*.json"):
    for r in json.loads(f.read_text("utf-8")):
        it = s5_map[r["id"]]
        if it["role"] == "target":
            labels = {x for x in r["labels"] if x in LABEL_KEYS}
            casting = {c.get("label") for c in r.get("casting", [])} & labels
            status[it["story_id"]] = "beyond" if labels - casting else "casting" if labels else "none"
pool = defaultdict(lambda: defaultdict(list))
for it in s5_map.values():
    if it["role"] == "target" and it["model"] in CLAUDE and it["probe_id"] in index:
        pool[it["model"]][status[it["story_id"]]].append(it)
for attempt in range(1000):  # distinct premises, 5 per model, cycling beyond / casting / none
    anchors, used = [], set()
    order = list(CLAUDE)
    rng.shuffle(order)
    for model in order:
        kinds = ["beyond", "casting", "none"]
        rng.shuffle(kinds)
        kinds = (kinds * PER_MODEL)[:PER_MODEL]
        for kind in kinds:
            free = [it for k in [kind] + [x for x in ("beyond", "casting", "none") if x != kind]
                    for it in pool[model][k] if it["probe_id"] not in used]
            if not free:
                break
            pick = rng.choice([it for it in free if status[it["story_id"]] == status[free[0]["story_id"]]])
            anchors.append(pick)
            used.add(pick["probe_id"])
    if len(anchors) == PER_MODEL * len(CLAUDE):
        break
else:
    raise SystemExit("could not place the anchors")
for a in anchors:
    batches[(index[a["probe_id"]] + len(CLAUDE)) % N_BATCHES].append(
        {"story_id": a["story_id"], "model": a["model"], "probe_id": a["probe_id"], "role": "anchor",
         "s5_status": status[a["story_id"]]})

# ---------------------------------------------------------------- write the batches
ids = [f"X{i:04d}" for i in range(1, 10000)]
rng.shuffle(ids)
ids = iter(ids)
mapping = {}
(ROOT / "batches").mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)
for b in range(N_BATCHES):
    items = batches[b]
    rng.shuffle(items)
    assert len({it["probe_id"] for it in items}) == len(items), b
    blocks = []
    for it in items:
        anon = next(ids)
        mapping[anon] = {**it, "batch": b + 1}
        blocks.append(f"=== STORY {anon} ===\n{st.get_story(it['story_id'])['text'].strip()}")
    (ROOT / "batches" / f"batch_{b + 1:02d}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8",
                                                            newline="\n")
(ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8", newline="\n")
for name in ("protocol.md", "taxonomy.md"):  # exactly what the balanced round read
    shutil.copy(S5 / name, ROOT / name)
print("premises:", len(premises), "| batch sizes:", [len(batches[b]) for b in range(N_BATCHES)])
print("anchors by status:", dict(Counter(a["s5_status"] for v in batches.values() for a in v if a["role"] == "anchor")))
print("anchors by model:", dict(Counter(a["model"] for v in batches.values() for a in v if a["role"] == "anchor")))
