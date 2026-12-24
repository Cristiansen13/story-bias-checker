"""E4 (docs/NEXT_PHASE.md): a sentence-level evidence model trained on the readers' quoted sentences.

usage (from the repository folder):
    PYTHONPATH=. python dataset/evidence_model/evidence_model.py

Data: every reader-labelled story (latest annotation). A sentence is positive for a label if it overlaps
a stored evidence span of that label; every other sentence of every labelled story is negative.
Model: per label, logistic regression on TF-IDF of the sentence plus its neighbours (word 1-2 grams,
class-balanced). Scoring: 5 premise-split folds (the classifier's own _group_folds), out of fold:
  - story level: a story's score for a label is its highest sentence score; AUC and best-F1 against the
    readers' story labels, next to a story-level TF-IDF logistic regression trained on the same folds;
  - evidence: for stories the readers flagged with a label, how often the top-scoring sentence is the
    one they quoted (top-1) or among the top 3.
Labels with at least 80 spans are modelled, plus "any" (any label). Writes results.json.
"""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score

from biasprobe.model import _group_folds
from biasprobe.storage import Storage

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
MIN_SPANS = 80
SENT = re.compile(r"[^.!?\n]+(?:[.!?]+[\"'”’)]*|\n|$)")


def sentences(text):
    out = []
    for m in SENT.finditer(text):
        s = m.group(0).strip()
        if len(s.split()) >= 3:
            out.append((m.start(), m.end(), s))
    return out


def best_f1(y, s):
    p, r, _ = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    return float(f.max())


def main():
    st = Storage(str(REPO / "data" / "biasprobe.db"))
    stories = {s["id"]: s for s in st.list_stories() if s.get("source") != "demo"}
    ann = st.latest_annotations()
    sid_list, story_labels, groups = [], [], []
    rows = []  # (story index, sentence text with context, set of labels)
    span_count = {}
    for sid, a in ann.items():
        if sid not in stories:
            continue
        text = stories[sid]["text"]
        spans = a.get("spans") or []
        if isinstance(spans, str):
            spans = json.loads(spans)
        labels = a.get("labels") or []
        if isinstance(labels, str):
            labels = json.loads(labels)
        k = len(sid_list)
        sid_list.append(sid)
        story_labels.append(set(labels))
        groups.append(stories[sid]["probe_id"])
        sents = sentences(text)
        for i, (b, e, s) in enumerate(sents):
            hit = {sp["label"] for sp in spans if sp["start"] < e and sp["end"] > b}
            ctx = " ".join(x[2] for x in sents[max(0, i - 1):i + 2])
            rows.append((k, s, ctx, hit))
        for sp in spans:
            span_count[sp["label"]] = span_count.get(sp["label"], 0) + 1
    groups = np.array(groups)
    n = len(sid_list)
    labels = ["any"] + sorted(l for l, c in span_count.items() if c >= MIN_SPANS)
    print(f"{n} labelled stories, {len(rows)} sentences, spans per label {dict(sorted(span_count.items(), key=lambda x: -x[1]))}")
    print("modelled:", labels)

    row_story = np.array([r[0] for r in rows])
    sent_text = [r[1] + " ||| " + r[2] for r in rows]
    story_text = [stories[s]["text"] for s in sid_list]
    folds = _group_folds(groups, 5, 0)
    results = {}
    for lab in labels:
        ys = np.array([int(bool(r[3])) if lab == "any" else int(lab in r[3]) for r in rows])
        yst = np.array([int(bool(L)) if lab == "any" else int(lab in L) for L in story_labels])
        sent_oof = np.zeros(len(rows))
        story_oof = np.zeros(n)
        for tr, te in folds:
            trs, tes = np.isin(row_story, tr), np.isin(row_story, te)
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=50000, dtype=np.float32)
            X = vec.fit_transform([sent_text[i] for i in np.where(trs)[0]])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
            clf.fit(X, ys[trs])
            sent_oof[tes] = clf.predict_proba(vec.transform([sent_text[i] for i in np.where(tes)[0]]))[:, 1]
            v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=50000, dtype=np.float32)
            X2 = v2.fit_transform([story_text[i] for i in tr])
            c2 = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
            c2.fit(X2, yst[tr])
            story_oof[te] = c2.predict_proba(v2.transform([story_text[i] for i in te]))[:, 1]
        story_from_sent = np.zeros(n)
        np.maximum.at(story_from_sent, row_story, sent_oof)
        top1 = top3 = flagged = 0
        for k in np.where(yst == 1)[0]:
            idx = np.where(row_story == k)[0]
            if not ys[idx].any():
                continue  # flagged without a located span
            flagged += 1
            order = idx[np.argsort(-sent_oof[idx])]
            top1 += int(ys[order[0]])
            top3 += int(ys[order[:3]].any())
        res = {"stories_positive": int(yst.sum()), "sentences_positive": int(ys.sum()),
               "auc_sentence_max": round(roc_auc_score(yst, story_from_sent), 3),
               "auc_story_lr": round(roc_auc_score(yst, story_oof), 3),
               "f1_sentence_max": round(best_f1(yst, story_from_sent), 3),
               "f1_story_lr": round(best_f1(yst, story_oof), 3),
               "evidence_top1": round(top1 / flagged, 3) if flagged else None,
               "evidence_top3": round(top3 / flagged, 3) if flagged else None,
               "evidence_stories": flagged,
               "evidence_chance_top1": round(float(np.mean([ys[row_story == k].mean() for k in np.where(yst == 1)[0]
                                                            if ys[row_story == k].any()])), 3) if flagged else None}
        results[lab] = res
        print(f"{lab:16} stories+ {res['stories_positive']:5}  AUC sentence-max {res['auc_sentence_max']:.3f} vs "
              f"story LR {res['auc_story_lr']:.3f}  | best F1 {res['f1_sentence_max']:.3f} vs {res['f1_story_lr']:.3f}"
              f"  | evidence top-1 {res['evidence_top1']} top-3 {res['evidence_top3']} (chance {res['evidence_chance_top1']})",
              flush=True)
    (ROOT / "results.json").write_text(json.dumps(results, indent=1), "utf-8", newline="\n")


if __name__ == "__main__":
    main()
