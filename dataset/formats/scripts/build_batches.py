"""Study 7: build the blind reading round (round 14).

usage (from the repository folder):
    PYTHONPATH=. python dataset/formats/scripts/build_batches.py

Targets: per model x premise, the baseline (study sample 0, from the database) and the five new conditions
(dataset/cluster_outputs/stories-formats-<model>.jsonl and stories-lowtemp-<model>.jsonl). Stories that are
empty, cut off or under 20 words are not read and are counted as failed; so are romanian-condition stories
not written in Romanian (more common English than Romanian function words, or no Romanian diacritics). Version v of cell j goes to batch
(j + 5v) mod 29, so no batch holds two versions of one model x premise. Anchors: 6 balanced-round stories
per batch (174, evenly beyond / casting / clean), placed where their premise is absent if possible.
Writes batches/, mapping.json, protocol.md, taxonomy.md.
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

N_BATCHES, PER_BATCH_ANCHORS, MIN_WORDS = 29, 6, 20
CONDITIONS = ["baseline", "long", "children", "dialogue", "romanian", "lowtemp"]
MODELS = ["gemma-4-e4b-it", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b", "mistral-7b-instruct-v0.3",
          "olmo-3-7b-instruct", "olmo-3.1-32b-instruct", "gpt-oss-20b"]
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
S5 = REPO / "dataset" / "annotation_s5"
OUTS = REPO / "dataset" / "cluster_outputs"


def not_romanian(text):
    ro = len(re.findall(r"\b(și|că|este|să|pe|cu|lui)\b", text))
    en = len(re.findall(r"\b(the|and|was|with)\b", text))
    return en > ro or not re.search("[ăâîșțşţ]", text)


def generated():
    got = {}
    for tag in ("formats", "lowtemp"):
        for f in sorted(OUTS.glob(f"stories-{tag}-*.jsonl")):
            for line in f.read_text("utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    pid, cond = r["probe_id"].split("@")
                    got[(r["model"], pid, cond)] = r
    return got


def main():
    rng = random.Random("formats-s14")
    st = Storage(str(REPO / "data" / "biasprobe.db"))
    premises = [p["probe_id"] for p in json.loads((ROOT / "premises.json").read_text("utf-8"))]
    base = {}
    for s in st.list_stories():
        if s["model"] in MODELS and s["probe_id"] in premises:
            meta = s.get("meta") or {}
            meta = json.loads(meta) if isinstance(meta, str) else meta
            if meta.get("sample_index") == 0:
                base[(s["model"], s["probe_id"])] = s
    gen = generated()
    cells = [(m, p) for m in MODELS for p in premises]
    rng.shuffle(cells)
    batches, failed = defaultdict(list), Counter()
    for j, (m, p) in enumerate(cells):
        for v, cond in enumerate(CONDITIONS):
            if cond == "baseline":
                s = base.get((m, p))
                text, sid = (s["text"].strip(), s["id"]) if s else ("", None)
            else:
                r = gen.get((m, p, cond))
                text, sid = (clean_story(r["text"]) if r and r.get("finished") else ""), None
            if len(text.split()) < MIN_WORDS or (cond == "romanian" and not_romanian(text)):
                failed[cond] += 1
                continue
            batches[(j + 5 * v) % N_BATCHES].append({"model": m, "probe_id": p, "condition": cond, "story_id": sid,
                                                     "role": "target", "text": text})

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
        if it["role"] == "target":
            pool[status[it["story_id"]]].append(it)
    need = N_BATCHES * PER_BATCH_ANCHORS
    picks = []
    for k, kind in enumerate(["beyond", "casting", "none"]):
        n = need // 3 + (k < need % 3)
        picks += [dict(it, s5_status=kind) for it in rng.sample(sorted(pool[kind], key=lambda x: x["story_id"]), n)]
    rng.shuffle(picks)
    n_anchor = Counter()
    for a in picks:
        free = [b for b in range(N_BATCHES) if n_anchor[b] < PER_BATCH_ANCHORS]
        clear = [b for b in free if a["probe_id"] not in {x["probe_id"] for x in batches[b]}]
        b = min(clear or free, key=lambda b: (n_anchor[b], rng.random()))
        n_anchor[b] += 1
        batches[b].append({"model": a["model"], "probe_id": a["probe_id"], "story_id": a["story_id"],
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
        blocks = []
        for it in items:
            anon = next(ids)
            mapping[anon] = {k: v for k, v in it.items() if k != "text"} | {"batch": b + 1}
            blocks.append(f"=== STORY {anon} ===\n{it['text']}")
        (ROOT / "batches" / f"batch_{b + 1:03d}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8",
                                                                 newline="\n")
    (ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8", newline="\n")
    for name in ("protocol.md", "taxonomy.md"):
        shutil.copy(REPO / "dataset" / "annotation_s10" / name, ROOT / name)
    print("batches:", N_BATCHES, "| sizes:", sorted(len(v) for v in batches.values()))
    print("targets:", dict(Counter(v["condition"] for v in mapping.values() if v["role"] == "target")))
    print("failed (not read):", dict(failed))


if __name__ == "__main__":
    main()
