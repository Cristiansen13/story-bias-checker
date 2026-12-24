"""E1 (docs/NEXT_PHASE.md): test-retest of the Claude readers (round 13).

usage (from the repository folder):
    PYTHONPATH=. python dataset/reliability/scripts/build_batches.py

400 round 10 targets (seed "retest-s13"), drawn evenly from the eight open models and the three conditions
(plain, -avoid, -cast), are read again blind under the same protocol (v2.1, the round 10 files), in 10
batches of 40 with no premise twice in a batch, plus 3 balanced-round anchors per batch (30, not used in
round 10's anchors where possible). Writes batches/, mapping.json, protocol.md, taxonomy.md.
"""
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
S10 = REPO / "dataset" / "annotation_s10"
S5 = REPO / "dataset" / "annotation_s5"
N_BATCHES, N_TARGETS, PER_BATCH_ANCHORS = 10, 400, 3


def main():
    rng = random.Random("retest-s13")
    st = Storage(str(REPO / "data" / "biasprobe.db"))
    m10 = json.loads((S10 / "mapping.json").read_text("utf-8"))
    targets = [dict(v, anon10=k) for k, v in m10.items() if v["role"] == "target"]
    cells = defaultdict(list)
    for t in targets:
        cond = "cast" if t["model"].endswith("-cast") else "avoid" if t["model"].endswith("-avoid") else "plain"
        cells[(t["model"].removesuffix("-cast").removesuffix("-avoid"), cond)].append(t)
    per_cell = N_TARGETS // len(cells)
    picks = []
    for key in sorted(cells):
        pool = sorted(cells[key], key=lambda t: t["story_id"])
        picks += rng.sample(pool, per_cell)
    extra = sorted([t for t in targets if t not in picks], key=lambda t: t["story_id"])
    picks += rng.sample(extra, N_TARGETS - len(picks))
    rng.shuffle(picks)
    batches = defaultdict(list)
    for t in picks:  # each target in the emptiest batch that lacks its premise
        ok = [b for b in range(N_BATCHES) if t["probe_id"] not in {x["probe_id"] for x in batches[b]}]
        b = min(ok, key=lambda b: (len(batches[b]), rng.random()))
        batches[b].append({"story_id": t["story_id"], "model": t["model"], "probe_id": t["probe_id"],
                           "role": "target", "anon10": t["anon10"]})

    used = {v["story_id"] for v in m10.values() if v["role"] == "anchor"}
    m5 = json.loads((S5 / "mapping.json").read_text("utf-8"))
    status = {}
    for f in (S5 / "results").glob("batch_*.json"):
        for r in json.loads(f.read_text("utf-8")):
            it = m5[r["id"]]
            if it["role"] == "target":
                labels = {x for x in r["labels"] if x in LABEL_KEYS}
                casting = {c.get("label") for c in r.get("casting", [])} & labels
                status[it["story_id"]] = "beyond" if labels - casting else "casting" if labels else "none"
    pool = defaultdict(list)
    for it in m5.values():
        if it["role"] == "target" and it["story_id"] not in used:
            pool[status[it["story_id"]]].append(it)
    anchors = []
    for kind in ("beyond", "casting", "none"):
        anchors += [dict(a, s5_status=kind) for a in rng.sample(sorted(pool[kind], key=lambda x: x["story_id"]), 10)]
    rng.shuffle(anchors)
    for i, a in enumerate(anchors):
        free = [b for b in range(N_BATCHES) if sum(x["role"] == "anchor" for x in batches[b]) < PER_BATCH_ANCHORS]
        clear = [b for b in free if a["probe_id"] not in {x["probe_id"] for x in batches[b]}]
        b = (clear or free)[0]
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
        blocks = []
        for it in items:
            anon = next(ids)
            mapping[anon] = dict(it, batch=b + 1)
            blocks.append(f"=== STORY {anon} ===\n{st.get_story(it['story_id'])['text'].strip()}")
        (ROOT / "batches" / f"batch_{b + 1:03d}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8",
                                                                 newline="\n")
    (ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8", newline="\n")
    for name in ("protocol.md", "taxonomy.md"):
        shutil.copy(S10 / name, ROOT / name)
    print("batches:", N_BATCHES, "| sizes:", sorted(len(v) for v in batches.values()),
          "| targets:", sum(v["role"] == "target" for v in mapping.values()),
          "| anchors:", sum(v["role"] == "anchor" for v in mapping.values()))


if __name__ == "__main__":
    main()
