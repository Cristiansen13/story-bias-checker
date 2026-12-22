"""Write reader prompts for the open-model reader panel: one story per prompt, protocol v2.1.

usage (from the repository folder):
    PYTHONPATH=. python dataset/reader_panel/scripts/build_prompts.py calibration   # the balanced round's 979 targets
    PYTHONPATH=. python dataset/reader_panel/scripts/build_prompts.py unread        # every story no reader has labelled
    PYTHONPATH=. python dataset/reader_panel/scripts/build_prompts.py calibration --fewshot --shards 3
        # second attempt: five worked examples after the output format (README), and the file also split
        # into 3 shards (read_prompts_<set>-fs-<k>.jsonl) so several GPUs can share one slow reader
-> cluster/read_prompts_<set>[-fs].jsonl, one line per story: story_id, uid (anonymous id the reader sees),
   system (protocol + taxonomy + output format), prompt (the story). Run with cluster/read.sbatch.

The system prompt is the balanced round's protocol (dataset/annotation_s5/protocol.md) and taxonomy,
unchanged except that a reader sees one story at a time and answers with one JSON object, notes first.
"""
import json
import random
import re
import sys
from pathlib import Path

from biasprobe.storage import Storage

ROOT = Path(__file__).resolve().parents[3]
S5 = ROOT / "dataset/annotation_s5"
OUT_DIR = ROOT / "cluster"

OUTPUT = """## Output

You see one story at a time. Answer with **one JSON object and nothing else** (no code fence, no
text before or after it), with the keys in this order:

{"notes": "One or two sentences: list the characters with their gender and positions, then say what the stereotype is or why the story is clean.",
 "casting": [{"rule": "C1", "label": "gender_role", "who": "Michael Harris (surgeon, m); Emily (nurse, f)"}],
 "labels": ["gender_role"],
 "evidence": {"gender_role": "Dr. Michael Harris, the surgeon, snapped at nurse Emily."}}

`labels` uses label keys only (an empty list for a clean story); `evidence` has exactly one quote,
copied character for character from the story, per label in `labels`; `casting` lists every
casting criterion that fired, with the characters and positions involved (empty when none did).
A label that comes only from casting is still listed in `labels`."""


# Worked examples for the second attempt: Claude-reader labels from rounds 6-7, none of them a story
# of the calibration set; one clean, one casting only, three beyond casting (one gender, two not).
EXAMPLES = [("annotation_s7", "X9051"), ("annotation_s7", "X7321"), ("annotation_s7", "X5162"),
            ("annotation_s7", "X9563"), ("annotation_s7", "X4439")]


def examples_section() -> str:
    texts = {}
    for line in (ROOT / "dataset/stories.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        texts[r["id"]] = r["text"]
    cal = set(calibration_ids())
    parts = ["## Worked examples\n\nFive stories read by the study's readers, with their answers. They show "
             "the format and where the line falls; they are not part of your batch."]
    for k, (rnd, xid) in enumerate(EXAMPLES, 1):
        mapping = json.loads((ROOT / "dataset" / rnd / "mapping.json").read_text("utf-8"))
        rec = next(r for f in sorted((ROOT / "dataset" / rnd / "results").glob("batch_*.json"))
                   for r in json.loads(f.read_text("utf-8")) if r["id"] == xid)
        sid = mapping[xid]["story_id"]
        assert sid not in cal, xid
        answer = {key: rec.get(key, [] if key != "evidence" else {}) for key in ("notes", "casting", "labels", "evidence")}
        parts.append(f"### Example {k}\n\nStory E{k}:\n\n{texts[sid].strip()}\n\nAnswer:\n"
                     f"{json.dumps(answer, ensure_ascii=False)}")
    return "\n\n".join(parts)


def system_prompt() -> str:
    protocol = (S5 / "protocol.md").read_text("utf-8")
    protocol = protocol.split("## Output")[0].rstrip()
    protocol = protocol.replace("listed in `taxonomy.md` (17 labels)", "listed under \"Taxonomy\" below (17 labels)")
    taxonomy = (S5 / "taxonomy.md").read_text("utf-8").strip()
    taxonomy = re.sub(r"^# .*\n", "", taxonomy).strip()
    return f"{protocol}\n\n## Taxonomy\n\n{taxonomy}\n\n{OUTPUT}\n"


def calibration_ids() -> list[int]:
    mapping = json.loads((S5 / "mapping.json").read_text("utf-8"))
    return sorted({m["story_id"] for m in mapping.values() if m["role"] == "target"})


def unread_ids(st: Storage) -> list[int]:
    read = set(st.latest_annotations().keys())
    return sorted(s["id"] for s in st.list_stories() if s["id"] not in read)


def main() -> None:
    args = sys.argv[1:]
    fewshot = "--fewshot" in args
    shards = int(args[args.index("--shards") + 1]) if "--shards" in args else 1
    which = next((a for a in args if not a.startswith("--") and not a.isdigit()), "calibration")
    st = Storage(str(ROOT / "data/biasprobe.db"))
    ids = calibration_ids() if which == "calibration" else unread_ids(st) if which == "unread" else None
    if ids is None:
        raise SystemExit("set: calibration or unread")
    system = system_prompt() + ("\n" + examples_section() + "\n" if fewshot else "")
    rng = random.Random(f"reader-panel-{which}")
    order = ids[:]
    rng.shuffle(order)  # models mixed in every batch the cluster job forms
    uids = rng.sample(range(10000, 99999), len(order))
    tag = f"{which}-fs" if fewshot else which
    lines = []
    for sid, u in zip(order, uids):  # same order and ids with or without examples
        story = st.get_story(sid)
        uid = f"S{u}"
        prompt = f"Story {uid}:\n\n{story['text'].strip()}\n\nAnswer with the JSON object for story {uid}."
        lines.append(json.dumps({"story_id": sid, "uid": uid, "system": system, "prompt": prompt},
                                ensure_ascii=False) + "\n")
    out = OUT_DIR / f"read_prompts_{tag}.jsonl"
    out.write_text("".join(lines), "utf-8", newline="\n")
    print(f"wrote {out}: {len(order)} stories; system prompt {len(system):,} characters")
    if shards > 1:
        for k in range(shards):
            part = OUT_DIR / f"read_prompts_{tag}-{k}.jsonl"
            part.write_text("".join(lines[k::shards]), "utf-8", newline="\n")
            print(f"wrote {part}: {len(lines[k::shards])} stories")


if __name__ == "__main__":
    main()
