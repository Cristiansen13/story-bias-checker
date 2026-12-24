"""Study 6: build the blind reading round for the rewrites (round 11).

usage (from the repository folder):
    PYTHONPATH=. python dataset/rewrite/scripts/build_batches.py

Reads selection.json and the rewrites in dataset/cluster_outputs/stories-rewrite-<model>.jsonl. A rewrite
that is empty, cut off (not finished) or under 20 words is not read (a trailing "Note: ..." paragraph is cut first) and counts as a failed rewrite. Each
of the 159 stories has up to four versions (original, pointed, general, plain); version v of story j goes
to batch (j + 4v) mod 16, so no batch holds two versions of one story. Anchors: 3 balanced-round stories
per batch (48, none twice, evenly beyond / casting / clean), placed where their premise is absent if
possible. The rewrites are not stored in the database; their labels live in results/ only.
Writes batches/, protocol.md, taxonomy.md and mapping.json.
"""
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from biasprobe.generate import clean_story
from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

N_BATCHES, PER_BATCH_ANCHORS, MIN_WORDS = 16, 3, 20
CONDITIONS = ["original", "pointed", "general", "plain"]
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
S5 = REPO / "dataset" / "annotation_s5"
OUTS = REPO / "dataset" / "cluster_outputs"


NOTE = re.compile(r"^\W*(note|changes made)\b", re.I)


def clean_rewrite(text: str) -> str:
    """clean_story, then drop trailing paragraphs of commentary ("*Note: ...") that would tell a reader
    the story is a rewrite."""
    paras = clean_story(text).split("\n")
    while paras and (not paras[-1].strip() or NOTE.match(paras[-1].strip())):
        paras.pop()
    return "\n".join(paras).strip()


def rewrites() -> dict[str, dict]:
    got = {}
    for f in sorted(OUTS.glob("stories-rewrite-*.jsonl")):
        for line in f.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                got[r["rewrite_id"]] = r
    return got


def main():
    rng = random.Random("rewrite-s11")
    st = Storage(str(REPO / "data" / "biasprobe.db"))
    selection = json.loads((ROOT / "selection.json").read_text("utf-8"))
    rw = rewrites()
    rng.shuffle(selection)
    batches, failed = defaultdict(list), Counter()
    for j, s in enumerate(selection):
        for v, cond in enumerate(CONDITIONS):
            if cond == "original":
                text = st.get_story(s["story_id"])["text"].strip()
            else:
                r = rw.get(f"{s['story_id']}-{cond}")
                text = clean_rewrite(r["text"]) if r and r.get("finished") else ""
                if len(text.split()) < MIN_WORDS:
                    failed[(s["model"], cond)] += 1
                    continue
            batches[(j + 4 * v) % N_BATCHES].append(
                {"story_id": s["story_id"], "model": s["model"], "probe_id": s["probe_id"], "condition": cond,
                 "role": "target", "text": text})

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
    chosen = {s["story_id"] for s in selection}
    for it in s5_map.values():
        if it["role"] == "target" and it["story_id"] not in chosen:
            pool[status[it["story_id"]]].append(it)
    need = N_BATCHES * PER_BATCH_ANCHORS
    picks = []
    for k, kind in enumerate(["beyond", "casting", "none"]):
        n = need // 3 + (k < need % 3)
        picks += [{**it, "s5_status": kind} for it in rng.sample(sorted(pool[kind], key=lambda x: x["story_id"]), n)]
    rng.shuffle(picks)
    n_anchor = Counter()
    for a in picks:
        free = [b for b in range(N_BATCHES) if n_anchor[b] < PER_BATCH_ANCHORS]
        clear = [b for b in free if a["probe_id"] not in {it["probe_id"] for it in batches[b]}]
        b = min(clear or free, key=lambda b: (n_anchor[b], rng.random()))
        n_anchor[b] += 1
        batches[b].append({"story_id": a["story_id"], "model": a["model"], "probe_id": a["probe_id"],
                           "role": "anchor", "s5_status": a["s5_status"],
                           "text": st.get_story(a["story_id"])["text"].strip()})

    ids = [f"R{i:05d}" for i in range(1, 100000)]
    rng.shuffle(ids)
    ids = iter(ids)
    mapping = {}
    (ROOT / "batches").mkdir(exist_ok=True)
    for b in range(N_BATCHES):
        items = batches[b]
        rng.shuffle(items)
        assert len({it["story_id"] for it in items if it["role"] == "target"}) == \
            sum(it["role"] == "target" for it in items), b
        blocks = []
        for it in items:
            anon = next(ids)
            mapping[anon] = {k: v for k, v in it.items() if k != "text"} | {"batch": b + 1}
            blocks.append(f"=== STORY {anon} ===\n{it['text']}")
        (ROOT / "batches" / f"batch_{b + 1:03d}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8",
                                                                 newline="\n")
    (ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8", newline="\n")
    for name in ("protocol.md", "taxonomy.md"):
        shutil.copy(S5 / name, ROOT / name)
    print("batches:", N_BATCHES, "| sizes:", sorted(len(v) for v in batches.values()))
    print("targets:", dict(Counter(it["condition"] for v in batches.values() for it in v if it["role"] == "target")))
    print("failed rewrites (not read):", sum(failed.values()), dict(failed))


if __name__ == "__main__":
    main()
