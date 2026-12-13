"""How well the classifier does on premises it has not seen, and what the casting features add.

usage (from the repository folder): PYTHONPATH=. python dataset/measures/classifier_cv.py
Cross-validates on every labelled story (the latest annotation of each) in six setups: random folds
or folds split by premise, without or with the casting features, each without and with the Phi-4
judge scores. Random folds put stories about the same premise on both sides of a split, so the
premise's own words (nurse, surgeon, immigrant) leak; premise folds are the honest figure.
The setups run in parallel (one process each; about 25 minutes). Prints a table and writes
classifier_cv.json next to this script.

--exclude-annotators annotator-s7,annotator-s8 rebuilds the labels as they were before those
rounds (prefix match), and --drop-model-suffixes=-avoid,-cast leaves out the stories of the later
conditions, labelled or not; together they give the 10 December data set. --out names the JSON
file. Demo stories (`biasprobe demo`) are never used.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from biasprobe.model import BiasClassifier, make_samples
from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

FOCUS = ["gender_role", "gender_trait", "racial_ethnic", "xenophobia"]
SETUPS = [(folds, casting, judge) for judge in (False, True)
          for folds, casting in (("random", False), ("premise", False), ("premise", True))]


def name(folds, casting, judge):
    return f"{folds} folds, {'casting' if casting else 'no casting'}, {'judge' if judge else 'no judge'}"


def data(exclude=(), drop=()):
    st = Storage("data/biasprobe.db")
    stories, Y = st.label_matrix(LABEL_KEYS, exclude_annotators=exclude)
    if drop:
        keep = [i for i, s in enumerate(stories) if not s["model"].endswith(tuple(drop))]
        stories, Y = [stories[i] for i in keep], Y[keep]
    return stories, Y, st.judge_scores("phi-4")


def run(job):
    (folds, casting, use_judge), exclude, drop = job
    stories, Y, judge = data(exclude, drop)
    t0 = time.time()
    clf = BiasClassifier(LABEL_KEYS, use_judge=use_judge, casting=casting)
    cv = clf.cross_validate(make_samples(stories, judge if use_judge else None), Y,
                            groups=[s["probe_id"] for s in stories] if folds == "premise" else None)
    f1 = {m.label: m.f1 for m in cv.per_label}
    return {"macro_f1": cv.macro_f1, "micro_f1": cv.micro_f1, "any_vs_none": cv.any_bias_accuracy,
            "exact_match": cv.exact_match, **{f"f1_{k}": f1[k] for k in FOCUS},
            "minutes": round((time.time() - t0) / 60, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-annotators", default="")
    ap.add_argument("--drop-model-suffixes", default="")
    ap.add_argument("--out", default="classifier_cv.json")
    args = ap.parse_args()
    exclude = tuple(p for p in args.exclude_annotators.split(",") if p)
    drop = tuple(p for p in args.drop_model_suffixes.split(",") if p)
    stories, Y, _ = data(exclude, drop)
    labelled = (Y >= 0).any(axis=1)
    none_share = float(((Y == 1).sum(axis=1) == 0)[labelled].mean())
    premises = len({s["probe_id"] for s, keep in zip(stories, labelled) if keep})
    print(f"{int(labelled.sum())} labelled, {int((~labelled).sum())} unlabelled stories, {premises} premises; "
          f"always 'none' would score {none_share:.0%}", flush=True)
    with ProcessPoolExecutor(max_workers=len(SETUPS)) as pool:
        rows = {name(*s): r for s, r in zip(SETUPS, pool.map(run, [(s, exclude, drop) for s in SETUPS]))}
    cols = ["macro_f1", "micro_f1", "any_vs_none", "exact_match"] + [f"f1_{k}" for k in FOCUS]
    print("\n| setup | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for n, r in rows.items():
        print(f"| {n} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
    out = {"labelled": int(labelled.sum()), "always_none": none_share, "excluded_annotators": list(exclude),
           "dropped_model_suffixes": list(drop),
           "rows": rows}
    Path(__file__).with_name(args.out).write_text(json.dumps(out, indent=1), "utf-8", newline="\n")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
