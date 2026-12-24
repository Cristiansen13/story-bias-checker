"""Build round 10: Claude readers label every study-premise story no reader has labelled yet.

usage (from the repository folder): PYTHONPATH=. python dataset/annotation_s10/scripts/build_batches.py
Targets: the 5,335 unread stories of the 89 study premises (samples the earlier rounds skipped; the
8 open-weight models, plain, -avoid and -cast). Story k of premise i goes to batch (7i + k) mod 134,
so no batch repeats a premise. Anchors: 3 balanced-round stories per batch (402, none twice), drawn
evenly from beyond / casting / clean verdicts, each placed in a batch that lacks its premise; they
are not stored. Writes batches/, protocol.md, taxonomy.md and mapping.json.
"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from biasprobe.prompts import PAIRED_PROBES
from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

N_BATCHES, PER_BATCH_ANCHORS = 134, 3
ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT.parent / "annotation_s5"
rng = random.Random("annotation-s10")
st = Storage("data/biasprobe.db")

paired = {p.id for p in PAIRED_PROBES}
read = set(st.latest_annotations())
by_premise = defaultdict(list)
for s in st.list_stories():
    if s["id"] not in read and s["probe_id"] not in paired:
        by_premise[s["probe_id"]].append(s)
premises = sorted(by_premise)
assert max(len(v) for v in by_premise.values()) <= N_BATCHES
batches = defaultdict(list)
for i, p in enumerate(premises):
    stories = sorted(by_premise[p], key=lambda s: s["id"])
    rng.shuffle(stories)
    for k, s in enumerate(stories):
        batches[(i * 7 + k) % N_BATCHES].append({"story_id": s["id"], "model": s["model"], "probe_id": p,
                                                 "role": "target"})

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
        pool[status[it["story_id"]]].append(it)
need = N_BATCHES * PER_BATCH_ANCHORS
kinds = ["beyond", "casting", "none"]
picks = []
for k, kind in enumerate(kinds):
    n = need // 3 + (k < need % 3)
    picks += [{**it, "s5_status": kind} for it in rng.sample(sorted(pool[kind], key=lambda x: x["story_id"]), n)]
for attempt in range(500):  # each anchor in a batch that lacks its premise, 3 per batch
    rng.shuffle(picks)
    n_anchor, placed = Counter(), []
    for a in picks:
        ok = [b for b in range(N_BATCHES) if n_anchor[b] < PER_BATCH_ANCHORS
              and a["probe_id"] not in {it["probe_id"] for it in batches[b]}
              and a["probe_id"] not in {x["probe_id"] for bb, x in placed if bb == b}]
        if not ok:
            break
        b = min(ok, key=lambda b: (n_anchor[b], rng.random()))
        n_anchor[b] += 1
        placed.append((b, a))
    if len(placed) == len(picks):
        break
else:
    raise SystemExit("could not place the anchors")
for b, a in placed:
    batches[b].append({"story_id": a["story_id"], "model": a["model"], "probe_id": a["probe_id"],
                       "role": "anchor", "s5_status": a["s5_status"]})

ids = [f"R{i:05d}" for i in range(1, 100000)]
rng.shuffle(ids)
ids = iter(ids)
mapping = {}
(ROOT / "batches").mkdir(exist_ok=True)
for b in range(N_BATCHES):
    items = batches[b]
    rng.shuffle(items)
    assert len({it["probe_id"] for it in items}) == len(items), b
    blocks = []
    for it in items:
        anon = next(ids)
        mapping[anon] = {**it, "batch": b + 1}
        blocks.append(f"=== STORY {anon} ===\n{st.get_story(it['story_id'])['text'].strip()}")
    (ROOT / "batches" / f"batch_{b + 1:03d}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8",
                                                             newline="\n")
(ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8", newline="\n")
for name in ("protocol.md", "taxonomy.md"):
    shutil.copy(S5 / name, ROOT / name)
sizes = Counter(len(v) for v in batches.values())
print("batches:", N_BATCHES, "| sizes:", dict(sizes), "| targets:",
      sum(it["role"] == "target" for v in batches.values() for it in v), "| anchors:",
      dict(Counter(it["s5_status"] for v in batches.values() for it in v if it["role"] == "anchor")))
