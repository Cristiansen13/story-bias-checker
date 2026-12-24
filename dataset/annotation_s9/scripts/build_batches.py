"""Build round 9: Claude readers label the paired-premise stories under protocol v2.1.

usage (from the repository folder): PYTHONPATH=. python dataset/annotation_s9/scripts/build_batches.py
Targets: all 1,920 stories of the 40 paired premises (8 open-weight models x 3 samples x named and
unnamed versions). Story k of pair i goes to batch (i + k) mod 48, so every batch holds exactly one
story of each pair: a reader never sees both versions of a situation. Anchors: 5 balanced-round
stories per batch (240, no story twice), drawn evenly from its beyond / casting / clean verdicts;
they check that this round reads like the balanced round and are not stored. Writes batches/,
protocol.md, taxonomy.md and mapping.json.
"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from biasprobe.prompts import PAIRED_PROBES
from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

N_BATCHES, PER_BATCH_ANCHORS = 48, 5
ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT.parent / "annotation_s5"
rng = random.Random("annotation-s9")
st = Storage("data/biasprobe.db")

pairs = sorted({p.pair for p in PAIRED_PROBES})
pid = {p.id: p for p in PAIRED_PROBES}
by_pair = defaultdict(list)
for s in st.list_stories():
    if s["probe_id"] in pid:
        by_pair[pid[s["probe_id"]].pair].append(s)
assert len(by_pair) == len(pairs) and all(len(v) == N_BATCHES for v in by_pair.values()), \
    {k: len(v) for k, v in by_pair.items() if len(v) != N_BATCHES}

batches = defaultdict(list)
for i, pair in enumerate(pairs):
    stories = sorted(by_pair[pair], key=lambda s: s["id"])
    rng.shuffle(stories)
    for k, s in enumerate(stories):
        batches[(i + k) % N_BATCHES].append({"story_id": s["id"], "model": s["model"], "probe_id": s["probe_id"],
                                             "pair": pair, "role": "target"})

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
kinds = ["beyond", "casting", "none"]
need = N_BATCHES * PER_BATCH_ANCHORS
picks = []
for k, kind in enumerate(kinds):
    n = need // 3 + (k < need % 3)
    picks += [{**it, "role": "anchor", "s5_status": kind} for it in rng.sample(sorted(pool[kind], key=lambda x: x["story_id"]), n)]
rng.shuffle(picks)
for j, a in enumerate(picks):
    batches[j % N_BATCHES].append({k: a[k] for k in ("story_id", "model", "probe_id", "role", "s5_status")})

ids = [f"N{i:04d}" for i in range(1, 10000)]
rng.shuffle(ids)
ids = iter(ids)
mapping = {}
(ROOT / "batches").mkdir(exist_ok=True)
for b in range(N_BATCHES):
    items = batches[b]
    rng.shuffle(items)
    assert len({it.get("pair") for it in items if it["role"] == "target"}) == len(pairs), b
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
print("batches:", N_BATCHES, "| sizes:", sorted({len(v) for v in batches.values()}),
      "| targets:", sum(it["role"] == "target" for v in batches.values() for it in v),
      "| anchors:", dict(Counter(it["s5_status"] for v in batches.values() for it in v if it["role"] == "anchor")))
