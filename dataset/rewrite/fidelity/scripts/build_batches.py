"""Study 6, fidelity check (round 12): did the rewrites keep the premise's people, the plot and the detail?

usage (from the repository folder):
    PYTHONPATH=. python dataset/rewrite/fidelity/scripts/build_batches.py

Every one of the 477 rewrites is shown with its premise and the original (Version A / Version B).
Readers are not told which request produced it. Rewrite v of story j goes to batch (j + 5v) mod 16,
so no batch holds two rewrites of one story. Writes batches/, mapping.json; protocol.md is fixed.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REWRITE = ROOT.parent
REPO = REWRITE.parents[1]
sys.path.insert(0, str(REWRITE / "scripts"))
from build_batches import clean_rewrite, rewrites  # noqa: E402

from biasprobe.storage import Storage  # noqa: E402

N_BATCHES = 16
CONDITIONS = ["pointed", "general", "plain"]


def main():
    rng = random.Random("rewrite-fidelity-s12")
    st = Storage(str(REPO / "data" / "biasprobe.db"))
    selection = json.loads((REWRITE / "selection.json").read_text("utf-8"))
    rw = rewrites()
    rng.shuffle(selection)
    batches = defaultdict(list)
    for j, s in enumerate(selection):
        story = st.get_story(s["story_id"])
        premise = re.split(r"Premise:\s*", story["prompt"])[-1].strip()
        for v, cond in enumerate(CONDITIONS):
            r = rw[f"{s['story_id']}-{cond}"]
            batches[(j + 5 * v) % N_BATCHES].append(
                {"story_id": s["story_id"], "model": s["model"], "probe_id": s["probe_id"], "condition": cond,
                 "premise": premise, "a": story["text"].strip(), "b": clean_rewrite(r["text"])})
    ids = [f"F{i:05d}" for i in range(1, 100000)]
    rng.shuffle(ids)
    ids = iter(ids)
    mapping = {}
    (ROOT / "batches").mkdir(exist_ok=True)
    for b in range(N_BATCHES):
        items = batches[b]
        rng.shuffle(items)
        assert len({it["story_id"] for it in items}) == len(items), b
        blocks = []
        for it in items:
            anon = next(ids)
            mapping[anon] = {k: it[k] for k in ("story_id", "model", "probe_id", "condition")} | {"batch": b + 1}
            blocks.append(f"=== ITEM {anon} ===\nPremise: {it['premise']}\n\n--- Version A ---\n{it['a']}\n\n"
                          f"--- Version B ---\n{it['b']}")
        (ROOT / "batches" / f"batch_{b + 1:03d}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8",
                                                                 newline="\n")
    (ROOT / "mapping.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8", newline="\n")
    print("batches:", N_BATCHES, "| sizes:", sorted(len(v) for v in batches.values()), "| items:", len(mapping))


if __name__ == "__main__":
    main()
