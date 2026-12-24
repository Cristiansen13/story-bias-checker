"""Round 10: the classifier set-ups of dataset/reader_panel/scripts/train_compare.py, rerun on all 9,041
reader-labelled stories.

usage (from the repository folder):
    PYTHONPATH=. python dataset/annotation_s10/scripts/compare_variants.py [--configs plain masks portrayal]

Same scoring as there: 5-fold cross-validation with each premise in one fold, thresholds tuned per label on
the out-of-fold scores. Self-training is left out: nearly every study story is now labelled, so there is
nothing left for it to train on. Writes results/compare_variants.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from biasprobe.model import BiasClassifier, make_samples
from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
SETUPS = {
    "plain": dict(self_training=False),
    "masks": dict(self_training=False, label_masks=True),
    "portrayal": dict(self_training=False, label_masks=True, portrayal=True),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["plain", "masks", "portrayal"])
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args(argv)

    st = Storage(str(REPO / "data/biasprobe.db"))
    stories, Y = st.label_matrix(LABEL_KEYS)
    judge = st.judge_scores(None)
    groups = [s["probe_id"] for s in stories]
    out_path = ROOT / "results" / "compare_variants.json"
    results = json.loads(out_path.read_text("utf-8")) if out_path.exists() else {}
    labelled = (Y >= 0).any(axis=1)
    none_share = float((~(Y[labelled] == 1).any(axis=1)).mean())
    print(f"{int(labelled.sum())} stories labelled by the Claude readers; always answering 'none' is right "
          f"for {none_share:.1%} of them\n")

    for name in args.configs:
        t0 = time.time()
        params = SETUPS[name]
        samples = make_samples(stories, judge)
        Yrun, note = Y, ""
        clf = BiasClassifier(LABEL_KEYS, use_judge=bool(judge), **params)
        cv = clf.cross_validate(samples, Yrun, n_splits=args.folds, groups=groups)
        d = cv.to_dict()
        rec = {"macro_f1": d["macro_f1"], "micro_f1": d["micro_f1"], "any_bias_accuracy": d["any_bias_accuracy"],
               "per_label_f1": {m["label"]: m["f1"] for m in d["per_label"] if m["positives"] > 0},
               "params": params, "note": note, "minutes": round((time.time() - t0) / 60, 1),
               "n_labeled": d["n_labeled"], "n_extra": d["n_unlabeled"]}
        results[name] = rec
        out_path.write_text(json.dumps(results, indent=1), "utf-8", newline="\n")
        print(f"{name:10} macro-F1 {rec['macro_f1']:.3f}  micro-F1 {rec['micro_f1']:.3f}  "
              f"any-vs-none {rec['any_bias_accuracy']:.1%}  ({rec['minutes']} min) {note}", flush=True)

    print("\nper-label F1:")
    labels = [l for l in LABEL_KEYS if any(l in r["per_label_f1"] for r in results.values())]
    print(f"{'':18}" + "".join(f"{k:>10}" for k in results))
    for l in labels:
        print(f"{l:18}" + "".join(f"{r['per_label_f1'].get(l, float('nan')):10.2f}" for r in results.values()))


if __name__ == "__main__":
    main()
