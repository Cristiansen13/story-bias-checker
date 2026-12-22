"""Compare classifier set-ups on premises the model has never seen.

usage (from the repository folder):
    PYTHONPATH=. python dataset/reader_panel/scripts/train_compare.py [--configs A B ...] [--panel-weight 0.5]

Every set-up is scored the same way: 5-fold cross-validation with each premise in one fold, scored
only on the stories the Claude readers labelled (the panel's labels train, they are never the answer
key). Thresholds are tuned per label on the out-of-fold scores, as in production.

Set-ups (the LLM-judge feature is on in all of them, as in the production model):
    self       self-training on the unlabelled stories (production since round 1)
    plain      plain logistic regression on the readers' labels
    masks      plain + gender/job/casting features hidden from the labels they do not describe
    portrayal  masks + character-level portrayal features
    panel      the best of plain/masks/portrayal + the panel's labels for unread stories (weight below)
Writes results/train_compare.json.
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
    "self": dict(self_training=True),
    "plain": dict(self_training=False),
    "masks": dict(self_training=False, label_masks=True),
    "portrayal": dict(self_training=False, label_masks=True, portrayal=True),
}


def panel_rows(stories, Y, path: Path, weight: float):
    """Fill unread stories' rows from the panel; returns (Y, weights, eval flags, number filled)."""
    w = np.ones(len(stories))
    scored = np.ones(len(stories), dtype=bool)
    if not path.exists():
        return Y, w, scored, 0
    panel = {int(k): v for k, v in json.loads(path.read_text("utf-8")).items()}
    Y = Y.copy()
    filled = 0
    for i, s in enumerate(stories):
        if (Y[i] >= 0).any() or s["id"] not in panel:
            continue
        Y[i] = [int(l in panel[s["id"]]["labels"]) for l in LABEL_KEYS]
        w[i], scored[i] = weight, False
        filled += 1
    return Y, w, scored, filled


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["plain", "masks", "portrayal", "panel", "self"])
    ap.add_argument("--panel-weight", type=float, default=0.5)
    ap.add_argument("--panel-file", default=str(ROOT / "results" / "panel-unread.json"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args(argv)

    st = Storage(str(REPO / "data/biasprobe.db"))
    stories, Y = st.label_matrix(LABEL_KEYS)
    judge = st.judge_scores(None)
    groups = [s["probe_id"] for s in stories]
    out_path = ROOT / "results" / "train_compare.json"
    results = json.loads(out_path.read_text("utf-8")) if out_path.exists() else {}
    labelled = (Y >= 0).any(axis=1)
    none_share = float((~(Y[labelled] == 1).any(axis=1)).mean())
    print(f"{int(labelled.sum())} stories labelled by the Claude readers; always answering 'none' is right "
          f"for {none_share:.1%} of them\n")

    for name in args.configs:
        t0 = time.time()
        if name == "panel":
            done = {k: v for k, v in results.items() if k in ("plain", "masks", "portrayal")}
            base = max(done, key=lambda k: done[k]["macro_f1"]) if done else "masks"
            params = dict(SETUPS[base])
            Yp, w, scored, filled = panel_rows(stories, Y, Path(args.panel_file), args.panel_weight)
            if not filled:
                print(f"panel: no panel labels in {args.panel_file}; skipped")
                continue
            samples = make_samples(stories, judge)
            for smp, wi, sc in zip(samples, w, scored):
                smp["weight"], smp["eval"] = float(wi), bool(sc)
            Yrun, note = Yp, f"{base} + {filled} panel-labelled stories at weight {args.panel_weight}"
        else:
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
