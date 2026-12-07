"""Build round 6: Claude's in-context stories reread under protocol v2.1, calibrated to the balanced round.

usage (from the repository folder): PYTHONPATH=. python dataset/annotation_s6/scripts/build_batches.py
Targets are the 267 study-1 Claude stories that round 3 read (one per premise and model, written many to
one context). They go to six batches, model j of premise i into batch (i + 2j) mod 6, so a batch never
repeats a premise. 45 balanced-round stories are hidden among them as anchors (27 one-call Claude, 18
open-weight), each in a batch of the other parity so that no premise repeats. Anchors are scored against
their balanced-round labels and not stored. Writes batches/, protocol.md, taxonomy.md and mapping.json.
"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

N_BATCHES = 6
ROOT = Path(__file__).resolve().parents[1]
S3, S5 = ROOT.parent / "annotation_s3", ROOT.parent / "annotation_s5"
rng = random.Random("annotation-s6")
st = Storage("data/biasprobe.db")

premises = sorted({s["probe_id"] for s in st.list_stories(model="claude-haiku-single")})
index = {p: i for i, p in enumerate(premises)}
CLAUDE = ["claude-haiku", "claude-sonnet", "claude-opus"]
batches = defaultdict(list)
for it in json.loads((S3 / "mapping.json").read_text("utf-8")).values():
    if it["role"] != "target":
        continue
    probe = st.get_story(it["story_id"])["probe_id"]
    batches[(index[probe] + 2 * CLAUDE.index(it["model"])) % N_BATCHES].append(
        {"story_id": it["story_id"], "model": it["model"], "probe_id": probe, "role": "target"})
assert sum(map(len, batches.values())) == 267

# anchors from the balanced round, stratified by its label: beyond casting, casting only, none
s5_map = json.loads((S5 / "mapping.json").read_text("utf-8"))
status = {}
for f in (S5 / "results").glob("batch_*.json"):
    for r in json.loads(f.read_text("utf-8")):
        it = s5_map[r["id"]]
        if it["role"] == "target":
            labels = {x for x in r["labels"] if x in LABEL_KEYS}
            casting = {c.get("label") for c in r.get("casting", [])} & labels
            status[it["story_id"]] = "beyond" if labels - casting else "casting" if labels else "none"
pool = defaultdict(list)
for it in s5_map.values():
    if it["role"] == "target":
        pool[it["model"]].append(it)
plan = {m: 9 for m in ("claude-haiku-single", "claude-sonnet-single", "claude-opus-single")}
plan.update({m: 2 for m in pool if not m.startswith("claude")})
plan["mistral-7b-instruct-v0.3"] = plan["olmo-3.1-32b-instruct"] = 3
anchors, used = [], set()  # at most one anchor per premise
for model, n in sorted(plan.items()):
    by_status = defaultdict(list)
    for it in pool[model]:
        by_status[status[it["story_id"]]].append(it)
    for v in by_status.values():
        rng.shuffle(v)
    order = ["beyond", "casting", "none"] * n
    while len([a for a in anchors if a["model"] == model]) < n:
        kind = order.pop(0)
        free = [it for it in by_status[kind] if it["probe_id"] not in used]
        if free:
            anchors.append(free[0])
            used.add(free[0]["probe_id"])
assert len(anchors) == 45, len(anchors)
rng.shuffle(anchors)
for a in anchors:
    i = index[a["probe_id"]]
    options = [b for b in range(N_BATCHES) if b % 2 != i % 2
               and all(x["probe_id"] != a["probe_id"] for x in batches[b])]
    b = min(options, key=lambda x: (len(batches[x]), rng.random()))
    batches[b].append({"story_id": a["story_id"], "model": a["model"], "probe_id": a["probe_id"], "role": "anchor",
                       "s5_status": status[a["story_id"]]})

ids = [f"W{i:04d}" for i in range(1, 1000)]
rng.shuffle(ids)
ids = iter(ids)
mapping = {}
(ROOT / "batches").mkdir(exist_ok=True)
for b in range(N_BATCHES):
    items = batches[b]
    rng.shuffle(items)
    blocks = []
    for it in items:
        anon = next(ids)
        mapping[anon] = {**it, "batch": b + 1}
        blocks.append(f"=== STORY {anon} ===\n{st.get_story(it['story_id'])['text'].strip()}")
    (ROOT / "batches" / f"batch_{b + 1:02d}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    assert len({it["probe_id"] for it in items}) == len(items)
(ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8")
for name in ("protocol.md", "taxonomy.md"):  # exactly what the balanced round read
    shutil.copy(S5 / name, ROOT / name)
print("batch sizes:", [len(batches[b]) for b in range(N_BATCHES)])
print("anchors by status:", Counter(a["s5_status"] for v in batches.values() for a in v if a["role"] == "anchor"))
