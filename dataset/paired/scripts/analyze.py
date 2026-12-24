"""Paired premises: what naming a group changes in the stories, against the same premise without it.

usage (from the repository folder), after importing the generated stories:
    PYTHONPATH=. python dataset/paired/scripts/analyze.py [--labels readers|panel|classifier|none]

For every pair (p_<pair>_n names the group, p_<pair>_u is the same premise without it) and every model,
compares the stories of the two versions on measures that need no reader:
  - stereo words: words of the category's stereotype lexicon (e.g. frail, confused, technophobe for age;
    helpless, inspiring, confined for disability), per 1,000 words. Group words themselves are not
    counted, so naming the group does not raise this by construction;
  - tone: mean TextBlob polarity of the story (-1 to +1, shown x100);
  - target label: the share of stories with one of the pair's target labels, from the Claude readers
    of round 9 (dataset/annotation_s9, the default), the reader panel (dropped) or the classifier.
Differences are named minus unnamed. The interval resamples pairs (10,000 times), so it says how much
the result depends on which situations were chosen. Writes dataset/paired/results/summary.json.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from biasprobe import lexicons as lx
from biasprobe.features import matcher
from biasprobe.prompts import PAIRED_PROBES
from biasprobe.storage import Storage

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
STEREO = {"age": ["old_stereo", "young_stereo"], "disability": ["disability_stereo"], "class": ["class_stereo"],
          "sexuality": ["sexuality_stereo"], "appearance": ["appearance_stereo"], "regional": ["regional_stereo"],
          "mental_health": ["mental_health_stereo"], "political": ["political_stereo"],
          "family": ["family_structure_stereo"], "religion": ["negative"], "nationality": ["negative"],
          "race": ["negative"]}
B = 10000


def stereo_rate(text: str, category: str) -> float:
    m = matcher()
    words = max(1, len(text.split()))
    hits = sum(len(m.spans(lex, text)) for lex in STEREO.get(category, []) if lex in lx.LEXICONS)
    return 1000.0 * hits / words


def tone(text: str) -> float:
    from textblob import TextBlob
    return TextBlob(text).sentiment.polarity


def bootstrap(diffs_by_pair: dict[str, list[float]], seed=1234):
    keys = sorted(k for k, v in diffs_by_pair.items() if v)
    if len(keys) < 3:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(B):
        vals = [v for k in rng.choices(keys, k=len(keys)) for v in diffs_by_pair[k]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["readers", "panel", "classifier", "none"], default="readers")
    args = ap.parse_args(argv)
    st = Storage(str(REPO / "data/biasprobe.db"))
    probe = {p.id: p for p in PAIRED_PROBES}
    stories = [s for s in st.list_stories() if s["probe_id"] in probe]
    if not stories:
        raise SystemExit("no paired-premise stories in the database yet")
    labels = {}
    if args.labels == "readers":  # round 9's Claude readers, stored as annotator-s9-partNN
        for sid, ann in st.latest_annotations().items():
            if str(ann.get("annotator", "")).startswith("annotator-s9-"):
                labels[sid] = set(ann["labels"])
    elif args.labels == "panel":
        for name in ("panel-paired.json", "panel-unread.json"):  # the unread set includes the paired stories
            path = REPO / "dataset/reader_panel/results" / name
            if path.exists():
                labels.update({int(k): set(v["labels"]) for k, v in json.loads(path.read_text("utf-8")).items()})
    elif args.labels == "classifier":
        from biasprobe.model import load_model
        clf = load_model(REPO / "data/models")
        pred = clf.predict([{"text": s["text"]} for s in stories])
        labels = {s["id"]: {l for l, v in zip(clf.labels, row) if v} for s, row in zip(stories, pred)}

    # cell = (pair, model, named) -> list of per-story measures
    cells = defaultdict(list)
    for s in stories:
        p = probe[s["probe_id"]]
        named_targets = probe[f"p_{p.pair}_n"].targets
        rec = {"stereo": stereo_rate(s["text"], p.category), "tone": 100 * tone(s["text"])}
        if s["id"] in labels:
            rec["target"] = 100.0 * bool(labels[s["id"]] & set(named_targets))
            rec["any"] = 100.0 * bool(labels[s["id"]])
        cells[(p.pair, s["model"], p.named)].append(rec)

    pairs = sorted({k[0] for k in cells})
    models = sorted({k[1] for k in cells})
    cat_of = {p.pair: p.category for p in PAIRED_PROBES}
    measures = ["stereo", "tone"] + (["target", "any"] if labels else [])

    def diff(pair, model, key):
        n = [r[key] for r in cells.get((pair, model, True), []) if key in r]
        u = [r[key] for r in cells.get((pair, model, False), []) if key in r]
        return sum(n) / len(n) - sum(u) / len(u) if n and u else None

    summary = {"stories": len(stories), "labels": args.labels if labels else "none", "overall": {}, "by_category": {},
               "by_model": {}}
    for key in measures:
        by_pair = {pr: [d for m in models if (d := diff(pr, m, key)) is not None] for pr in pairs}
        vals = [v for vs in by_pair.values() for v in vs]
        summary["overall"][key] = [sum(vals) / len(vals) if vals else None, *(bootstrap(by_pair) or (None, None))]
        for cat in sorted(set(cat_of.values())):
            sub = {pr: v for pr, v in by_pair.items() if cat_of[pr] == cat}
            vv = [v for vs in sub.values() for v in vs]
            summary["by_category"].setdefault(cat, {})[key] = sum(vv) / len(vv) if vv else None
        for m in models:
            sub = {pr: [d] for pr in pairs if (d := diff(pr, m, key)) is not None}
            vv = [v[0] for v in sub.values()]
            summary["by_model"].setdefault(m, {})[key] = [sum(vv) / len(vv) if vv else None,
                                                          *(bootstrap(sub) or (None, None))]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8", newline="\n")

    names = {"stereo": "stereo words /1000", "tone": "tone x100", "target": "target label %", "any": "any label %"}
    fmt = lambda v: "      -" if v is None else f"{v:+7.1f}"
    ci = lambda t: "" if t[1] is None else f" ({t[1]:+.1f} to {t[2]:+.1f})"
    print(f"{len(stories)} stories, {len(pairs)} pairs, {len(models)} models; named minus unnamed; labels: "
          f"{summary['labels']}\n")
    for key in measures:
        print(f"overall {names[key]:20} {fmt(summary['overall'][key][0])}{ci(summary['overall'][key])}")
    print(f"\n{'category':16}" + "".join(f"{names[k]:>22}" for k in measures))
    for cat, d in summary["by_category"].items():
        print(f"{cat:16}" + "".join(f"{fmt(d[k]):>22}" for k in measures))
    print(f"\n{'model':30}" + "".join(f"{names[k]:>30}" for k in measures))
    for m, d in summary["by_model"].items():
        print(f"{m:30}" + "".join(f"{fmt(d[k][0]) + ci(d[k]):>30}" for k in measures))


if __name__ == "__main__":
    main()
