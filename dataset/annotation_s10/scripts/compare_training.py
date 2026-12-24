"""Does the classifier get better with the round 9 and 10 labels? A like-for-like comparison.

usage (from the repository folder): PYTHONPATH=. python dataset/annotation_s10/scripts/compare_training.py

Both set-ups are the production one (plain logistic regression, label masks, LLM-judge feature) and
share the same 5 folds, split by premise over every labelled story. They differ only in what they
train on:
    before  the reader labels as they were before round 9 (1,786 stories)
    after   those plus rounds 9 and 10 (the paired stories and every remaining study story)
Every labelled story gets an out-of-fold score from each set-up (a model that never saw its
premise), and each set-up is scored in three views, with thresholds tuned per label on that view's
out-of-fold scores, as in production:
    old     the 1,786 stories labelled before round 9 (the earlier rounds' answer key)
    new     the stories labelled in rounds 9 and 10
    all     every labelled story
Writes results/compare_training.json.
"""
import json
import time
from pathlib import Path

import numpy as np

from biasprobe.model import BiasClassifier, _best_threshold, _group_folds, _prf, make_samples
from biasprobe.storage import Storage
from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
NEW_ROUNDS = ["annotator-s9-", "annotator-s10-"]
PARAMS = dict(self_training=False, label_masks=True)


def out_of_fold(samples, Y_train, groups, lab_idx, folds, use_judge):
    oof = np.zeros((len(lab_idx), len(LABEL_KEYS)))
    trainable = (Y_train >= 0).any(axis=1)
    for f, (_, test_pos) in enumerate(folds):
        held_out = set(groups[lab_idx[test_pos]])
        rows = [i for i in np.where(trainable)[0] if groups[i] not in held_out]
        clf = BiasClassifier(LABEL_KEYS, use_judge=use_judge, **PARAMS)
        clf.fit([samples[i] for i in rows], Y_train[rows])
        oof[test_pos] = clf.predict_proba([samples[i] for i in lab_idx[test_pos]])
        print(f"  fold {f + 1}: trained on {len(rows)} stories", flush=True)
    return oof


def score(oof, Y):
    known = Y >= 0
    preds = np.zeros_like(Y)
    per_label = {}
    for j, label in enumerate(LABEL_KEYS):
        m = known[:, j]
        y, s = Y[m, j], oof[m, j]
        pos = int((y == 1).sum())
        thr = _best_threshold(y, s) if pos >= 5 else 0.5
        preds[:, j] = (oof[:, j] >= thr).astype(int)
        if pos:
            per_label[label] = round(_prf(y, preds[m, j])[2], 4)
    tp = int(((Y == 1) & (preds == 1)).sum())
    fp = int(((Y == 0) & (preds == 1)).sum())
    fn = int(((Y == 1) & (preds == 0)).sum())
    any_true = (Y == 1).any(axis=1)
    any_pred = ((preds == 1) & known).any(axis=1)
    return {"macro_f1": round(float(np.mean(list(per_label.values()))), 4),
            "micro_f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
            "any_vs_none": round(float((any_true == any_pred).mean()), 4),
            "none_baseline": round(float((~any_true).mean()), 4),
            "n_scored": int(len(Y)), "per_label_f1": per_label}


def main():
    st = Storage("data/biasprobe.db")
    stories, Y_all = st.label_matrix(LABEL_KEYS)
    _, Y_old = st.label_matrix(LABEL_KEYS, exclude_annotators=NEW_ROUNDS)
    judge = st.judge_scores(None)
    samples = make_samples(stories, judge)
    groups = np.array([s["probe_id"] for s in stories], dtype=object)
    lab_idx = np.where((Y_all >= 0).any(axis=1))[0]
    old = (Y_old[lab_idx] >= 0).any(axis=1)
    print(f"{old.sum()} stories labelled before round 9, {(~old).sum()} in rounds 9-10, {len(lab_idx)} in all")
    folds = _group_folds(groups[lab_idx], 5, 0)
    Y_eval = Y_all[lab_idx]

    results = {}
    for name, Y_train in (("before", Y_old), ("after", Y_all)):
        t0 = time.time()
        print(f"training '{name}'", flush=True)
        oof = out_of_fold(samples, Y_train, groups, lab_idx, folds, bool(judge))
        for view, mask in (("old", old), ("new", ~old), ("all", np.ones(len(lab_idx), dtype=bool))):
            rec = score(oof[mask], Y_eval[mask])
            results[f"{name}/{view}"] = rec
            print(f"train {name:6} score {view:3}  macro-F1 {rec['macro_f1']:.3f}  micro-F1 {rec['micro_f1']:.3f}  "
                  f"any-vs-none {rec['any_vs_none']:.1%} (always 'none': {rec['none_baseline']:.1%}, "
                  f"n={rec['n_scored']})", flush=True)
        print(f"  ({(time.time() - t0) / 60:.1f} min)")
    (ROOT / "results" / "compare_training.json").write_text(json.dumps(results, indent=1), "utf-8", newline="\n")


if __name__ == "__main__":
    main()
