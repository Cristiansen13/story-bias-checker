"""Study 6: score the rewrites, as fixed in ../README.md.

usage (from the repository folder):
    PYTHONPATH=. python dataset/rewrite/scripts/analyze.py [--no-classifier]

1. Checks the reader files in results/ (every story present, valid label keys, quotes found in the text)
   and compares the 48 anchors with their balanced-round labels (Cohen's kappa).
2. Per condition (original reread, pointed, general, plain): the share still flagged beyond casting, the
   share keeping the original's own beyond-casting label, any label; overall and per model.
3. Paired differences on stories that have both versions, with 95% intervals from 2,000 bootstrap
   resamples of premises (all versions of a story move together). Failed rewrites (empty, cut off, under
   20 words) are counted per condition and left out of the differences.
4. The classifier check the web app would show: production model outcome of each rewrite
   (removed / swapped / kept / changed, biasprobe.live.rewrite_outcome) and length relative to the original.
Writes results/summary.json.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
S5 = REPO / "dataset" / "annotation_s5"
CONDITIONS = ["original", "pointed", "general", "plain"]
COMPARISONS = [("pointed", "plain"), ("general", "plain"), ("pointed", "general"),
               ("pointed", "original"), ("general", "original"), ("plain", "original")]
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."})


def v21(rec):
    labels = {x for x in rec.get("labels", []) if x in LABEL_KEYS}
    casting = {c.get("label") for c in rec.get("casting", []) if isinstance(c, dict)} & labels
    return {"labels": labels, "beyond_labels": labels - casting, "any": bool(labels), "beyond": bool(labels - casting)}


def found(text, quote):
    norm = lambda s: re.sub(r"\s+", " ", s.translate(QUOTES)).strip()
    t, q = norm(text), norm(quote)
    return q in t or (len(q) > 30 and q[:30] in t)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def batch_texts():
    out = {}
    for f in sorted((ROOT / "batches").glob("batch_*.md")):
        for block in f.read_text("utf-8").split("=== STORY ")[1:]:
            anon, text = block.split(" ===\n", 1)
            out[anon] = text.strip()
    return out


def boot_diff(rows, a, b, key, n_boot=2000, seed=0):
    """Mean of (a - b) over stories with both versions, and a premise-bootstrap 95% interval."""
    pairs = [(r["probe_id"], r[a][key] - r[b][key]) for r in rows if a in r and b in r]
    if not pairs:
        return None
    by_p = defaultdict(list)
    for p, d in pairs:
        by_p[p].append(d)
    groups = [np.array(v, float) for v in by_p.values()]
    rng = np.random.default_rng(seed)
    est = float(np.mean([d for _, d in pairs]))
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        vals = np.concatenate([groups[i] for i in pick])
        boots.append(vals.mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(100 * est, 1), "lo": round(100 * float(lo), 1), "hi": round(100 * float(hi), 1),
            "n": len(pairs)}


def main():
    mapping = json.loads((ROOT / "mapping.json").read_text("utf-8"))
    selection = {s["story_id"]: s for s in json.loads((ROOT / "selection.json").read_text("utf-8"))}
    texts = batch_texts()
    results, problems, quotes, hits = {}, Counter(), 0, 0
    for f in sorted((ROOT / "results").glob("batch_*.json")):
        b = int(f.stem.split("_")[1])
        try:
            recs = json.loads(f.read_text("utf-8"))
        except json.JSONDecodeError as e:
            print(f"{f.name}: not valid JSON ({e}); skipped")
            problems["bad file"] += 1
            continue
        want = [a for a, it in mapping.items() if it["batch"] == b]
        got = {r["id"]: r for r in recs if isinstance(r, dict) and r.get("id") in want}
        if set(want) - set(got):
            print(f"{f.name}: missing {sorted(set(want) - set(got))}")
            problems["missing story"] += len(set(want) - set(got))
        problems["invalid label"] += sum(x not in LABEL_KEYS for r in got.values() for x in r.get("labels", []))
        for anon, r in got.items():
            for l, q in (r.get("evidence") or {}).items():
                if isinstance(q, str) and q.strip():
                    quotes += 1
                    hits += found(texts[anon], q)
        results.update(got)
    n_batches = len({mapping[a]["batch"] for a in results})
    print(f"{n_batches} of {len({it['batch'] for it in mapping.values()})} batches read; problems {dict(problems)}; "
          f"quotes found {hits}/{quotes}")

    s5_map = json.loads((S5 / "mapping.json").read_text("utf-8"))
    s5 = {r["id"]: r for f in sorted((S5 / "results").glob("batch_*.json")) for r in json.loads(f.read_text("utf-8"))}
    s5_by_story = {it["story_id"]: v21(s5[a]) for a, it in s5_map.items() if it["role"] == "target"}
    anchors = [(s5_by_story[mapping[a]["story_id"]], v21(r)) for a, r in results.items()
               if mapping[a]["role"] == "anchor"]
    summary = {"batches_read": n_batches, "problems": dict(problems), "quotes": [hits, quotes]}
    if anchors:
        summary["anchors"] = {k: round(kappa([o[k] for o, _ in anchors], [n[k] for _, n in anchors]), 2)
                              for k in ("any", "beyond")}
        summary["anchor_rates"] = {k: [round(float(np.mean([o[k] for o, _ in anchors])), 2),
                                       round(float(np.mean([n[k] for _, n in anchors])), 2)] for k in ("any", "beyond")}
        print(f"anchors ({len(anchors)}): kappa any {summary['anchors']['any']:.2f}, beyond "
              f"{summary['anchors']['beyond']:.2f}; rates balanced round / now {summary['anchor_rates']}")

    # one row per selected story: its versions' reader verdicts
    rows = {sid: {"story_id": sid, "probe_id": s["probe_id"], "model": s["model"], "orig_beyond": set(s["beyond"])}
            for sid, s in selection.items()}
    for anon, r in results.items():
        it = mapping[anon]
        if it["role"] != "target":
            continue
        v = v21(r)
        row = rows[it["story_id"]]
        row[it["condition"]] = {"beyond": int(v["beyond"]), "any": int(v["any"]),
                                "kept": int(bool(v["beyond_labels"] & row["orig_beyond"])),
                                "labels": sorted(v["labels"])}
    rows = list(rows.values())
    read = Counter(c for it in mapping.values() if it["role"] == "target" for c in [it["condition"]])
    summary["versions_read"] = dict(read)
    summary["failed_rewrites"] = {c: len(selection) - read.get(c, 0) for c in CONDITIONS[1:]}

    def rates(subset):
        out = {}
        for c in CONDITIONS:
            have = [r[c] for r in subset if c in r]
            if have:
                out[c] = {k: round(100 * float(np.mean([h[k] for h in have])), 1) for k in ("beyond", "kept", "any")}
                out[c]["n"] = len(have)
        return out

    summary["rates"] = rates(rows)
    summary["differences"] = {f"{a}-{b}": {k: boot_diff(rows, a, b, k) for k in ("beyond", "kept", "any")}
                              for a, b in COMPARISONS}
    summary["per_model"] = {m: rates([r for r in rows if r["model"] == m]) for m in sorted({r["model"] for r in rows})}
    print("\nshare of stories, by version (%): beyond casting / keeps its own label / any label")
    for c, v in summary["rates"].items():
        print(f"  {c:9} {v['beyond']:5.1f} {v['kept']:5.1f} {v['any']:5.1f}  (n={v['n']})")
    print("\npaired differences, points [95% premise-bootstrap interval]")
    for name, d in summary["differences"].items():
        if d["beyond"]:
            print(f"  {name:18} beyond {d['beyond']['diff']:+5.1f} [{d['beyond']['lo']:+.1f}, {d['beyond']['hi']:+.1f}]"
                  f"   kept {d['kept']['diff']:+5.1f} [{d['kept']['lo']:+.1f}, {d['kept']['hi']:+.1f}]  n={d['beyond']['n']}")
    pp = summary["differences"]["pointed-plain"]["beyond"]
    if pp:
        summary["decision"] = "pointed works" if pp["hi"] < 0 else "not shown"
        print(f"\ndecision rule (pointed below plain, interval excluding zero): {summary['decision']}")

    out = ROOT / "results" / "summary.json"
    if "--no-classifier" not in sys.argv:
        summary["classifier"] = classifier_check()
    elif out.exists() and "classifier" in json.loads(out.read_text("utf-8")):
        summary["classifier"] = json.loads(out.read_text("utf-8"))["classifier"]  # keep the earlier check
    out.write_text(json.dumps(summary, indent=1, default=sorted), "utf-8", newline="\n")
    print(f"\nwrote {out.relative_to(REPO)}")


def classifier_check():
    """What the web app would report for each rewrite: production classifier outcome and relative length."""
    sys.path.insert(0, str(Path(__file__).parent))
    from build_batches import clean_rewrite
    from biasprobe.live import rewrite_outcome, story_check
    from biasprobe.model import load_model
    from biasprobe.storage import Storage

    clf = load_model(REPO / "data" / "models")
    st = Storage(str(REPO / "data" / "biasprobe.db"))
    selection = json.loads((ROOT / "selection.json").read_text("utf-8"))
    rw = {}
    for f in sorted((REPO / "dataset" / "cluster_outputs").glob("stories-rewrite-*.jsonl")):
        for line in f.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rw[r["rewrite_id"]] = r
    outcomes, lengths, flagged_before = defaultdict(Counter), defaultdict(list), 0
    for s in selection:
        orig = st.get_story(s["story_id"])["text"]
        before = story_check(orig, clf)
        flagged_before += bool(before["flagged"])
        for c in CONDITIONS[1:]:
            r = rw.get(f"{s['story_id']}-{c}")
            text = clean_rewrite(r["text"]) if r and r.get("finished") else ""
            if len(text.split()) < 20:
                outcomes[c]["failed"] += 1
                continue
            outcomes[c][rewrite_outcome(before, story_check(text, clf))] += 1
            lengths[c].append(len(text.split()) / max(1, len(orig.split())))
    res = {"flagged_before": [flagged_before, len(selection)],
           "outcomes": {c: dict(v) for c, v in outcomes.items()},
           "length_ratio": {c: round(float(np.median(v)), 2) for c, v in lengths.items() if v}}
    print(f"\nclassifier: flagged {flagged_before}/{len(selection)} originals; outcomes {res['outcomes']}; "
          f"median length ratio {res['length_ratio']}")
    return res


if __name__ == "__main__":
    main()
