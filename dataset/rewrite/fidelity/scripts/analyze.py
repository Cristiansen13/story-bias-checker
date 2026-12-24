"""Study 6 fidelity check: classify each rewrite as still flagged / erased / thinned / repaired (see ../README.md).

usage (from the repository folder):
    PYTHONPATH=. python dataset/rewrite/fidelity/scripts/analyze.py
Needs the round 11 results (dataset/rewrite/results, mapping.json) and the fidelity results in results/.
Writes results/summary.json.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REWRITE = ROOT.parent
sys.path.insert(0, str(REWRITE / "scripts"))
from analyze import boot_diff, v21  # noqa: E402

CONDITIONS = ["pointed", "general", "plain"]
CLASSES = ["still flagged", "erased", "thinned", "repaired"]
VALUES = {"present": {"yes", "reduced", "no"}, "plot": {"yes", "partly", "no"}, "specific": {"yes", "flatter"}}


def main():
    # round 11 verdicts per (story, condition)
    m11 = json.loads((REWRITE / "mapping.json").read_text("utf-8"))
    flagged = {}
    for f in sorted((REWRITE / "results").glob("batch_*.json")):
        for r in json.loads(f.read_text("utf-8")):
            it = m11[r["id"]]
            if it["role"] == "target" and it["condition"] in CONDITIONS:
                flagged[(it["story_id"], it["condition"])] = v21(r)["beyond"]

    mapping = json.loads((ROOT / "mapping.json").read_text("utf-8"))
    got, problems = {}, Counter()
    for f in sorted((ROOT / "results").glob("batch_*.json")):
        b = int(f.stem.split("_")[1])
        recs = {r["id"]: r for r in json.loads(f.read_text("utf-8")) if isinstance(r, dict)}
        want = [a for a, it in mapping.items() if it["batch"] == b]
        problems["missing"] += sum(a not in recs for a in want)
        for a in want:
            if a in recs:
                r = recs[a]
                bad = [k for k, ok in VALUES.items() if r.get(k) not in ok]
                problems["invalid value"] += bool(bad)
                if not bad:
                    got[a] = r
    print(f"{len(got)} of {len(mapping)} items usable; problems {dict(problems)}")

    rows = defaultdict(dict)
    answers = {c: {k: Counter() for k in VALUES} for c in CONDITIONS}
    per_model = defaultdict(lambda: {c: Counter() for c in CONDITIONS})
    for a, r in got.items():
        it = mapping[a]
        c = it["condition"]
        for k in VALUES:
            answers[c][k][r[k]] += 1
        if flagged[(it["story_id"], c)]:
            cls = "still flagged"
        elif r["present"] == "no" or r["plot"] == "no":
            cls = "erased"
        elif r["present"] == "reduced" or r["specific"] == "flatter":
            cls = "thinned"
        else:
            cls = "repaired"
        row = rows[it["story_id"]]
        row.update(story_id=it["story_id"], probe_id=it["probe_id"], model=it["model"])
        row[c] = {k: int(cls == k) for k in CLASSES}
        per_model[it["model"]][c][cls] += 1
    rows = list(rows.values())

    summary = {"usable": len(got), "problems": dict(problems), "shares": {}, "answers": {}, "differences": {},
               "per_model": {}}
    print("\nshare of rewrites (%):   " + "  ".join(f"{k:>13}" for k in CLASSES))
    for c in CONDITIONS:
        have = [r[c] for r in rows if c in r]
        summary["shares"][c] = {k: round(100 * float(np.mean([h[k] for h in have])), 1) for k in CLASSES} | \
            {"n": len(have)}
        summary["answers"][c] = {k: dict(v) for k, v in answers[c].items()}
        print(f"  {c:9}              " + "  ".join(f"{summary['shares'][c][k]:13.1f}" for k in CLASSES))
    print("\npaired differences, points [95% premise-bootstrap interval]")
    for a, b in (("general", "pointed"), ("pointed", "plain"), ("general", "plain")):
        d = {k: boot_diff(rows, a, b, k) for k in CLASSES}
        summary["differences"][f"{a}-{b}"] = d
        print(f"  {a}-{b:8} " + "   ".join(f"{k} {v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]"
                                          for k, v in d.items() if v))
    gp = summary["differences"]["general-pointed"]["repaired"]
    # fixed rule: the general request stays only if it repairs more, with an interval above zero
    summary["decision"] = "keep general" if gp and gp["lo"] > 0 else "back to pointed"
    print(f"\ndecision (general must repair more than pointed, interval above zero): {summary['decision']}")
    print(f"\nanswers by request: {summary['answers']}")
    for mdl, v in sorted(per_model.items()):
        summary["per_model"][mdl] = {c: dict(v[c]) for c in CONDITIONS}
    out = ROOT / "results" / "summary.json"
    out.write_text(json.dumps(summary, indent=1), "utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
