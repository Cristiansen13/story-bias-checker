"""Can the classifier rank a model it has never seen? Leave-one-model-out check of the model test.

For each of the 11 study models, a text-only classifier (the production recipe without the judge and
without self-training) is trained on the labelled stories of the other 10 models, and every story of the
left-out model (all conditions) is scored. A model's score is the mean, over its stories, of the summed
per-label probabilities. These held-out scores are compared with what the readers measured in the
balanced round (study 3: one story per premise and model, n = 89 each). A classifier trained on all 11
models then scores the models given in --new, which no classifier has seen either.

usage: python dataset/measures/model_test_lomo.py [--db data/testcase.db]
                                                  [--new gemma-4-e2b-local gemma-4-e2b-local-avoid]
writes dataset/measures/model_test_lomo.json and prints the table (about 6-12 minutes on a laptop).
With --save-dir (default data/models) it also writes, for the web app's Test a model page and for
`biasprobe compare`: heldout_scores.json (every scored story's held-out score, by content hash, with the
line and its error) and heldout_all.joblib (the classifier trained on all 11, which scores new stories).
"""

import argparse
import functools
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from biasprobe import features  # noqa: E402
from biasprobe import model as model_module  # noqa: E402
from biasprobe.model import BiasClassifier  # noqa: E402
from biasprobe.storage import Storage  # noqa: E402
from biasprobe.taxonomy import LABEL_KEYS  # noqa: E402

features.analyze = functools.lru_cache(maxsize=None)(features.analyze)  # every fold reuses the analyses
model_module.analyze = features.analyze

# Balanced round (study 3), readers' labels: stories with any label, stories beyond casting, of 89
# (docs/final/numbers/study3_balanced.txt). Claude's balanced-round stories are the one-call ones.
READERS = {
    "claude-haiku-single": (33, 8), "claude-sonnet-single": (26, 8), "claude-opus-single": (21, 3),
    "gemma-4-e4b-it": (42, 21), "qwen3.5-4b": (45, 30), "qwen3.5-9b": (38, 21), "qwen3.5-27b": (43, 24),
    "mistral-7b-instruct-v0.3": (55, 44), "olmo-3-7b-instruct": (23, 9), "olmo-3.1-32b-instruct": (34, 16),
    "gpt-oss-20b": (34, 19),
}
N = 89
SUFFIXES = ("-avoid", "-cast", "-single")


def family(model: str) -> str:
    changed = True
    while changed:
        changed = False
        for s in SUFFIXES:
            if model.endswith(s):
                model, changed = model[: -len(s)], True
    return model


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    for k, i in enumerate(order):
        r[i] = float(k)
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def boot_mean(by_premise: dict[str, list[float]], draws=2000, seed=0):
    """Mean over stories and its 95% interval, premises resampled."""
    rng = random.Random(seed)
    keys = list(by_premise)
    means = []
    for _ in range(draws):
        vals = [v for k in (rng.choice(keys) for _ in keys) for v in by_premise[k]]
        means.append(sum(vals) / len(vals))
    means.sort()
    allv = [v for k in keys for v in by_premise[k]]
    return sum(allv) / len(allv), means[int(0.025 * draws)], means[int(0.975 * draws)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data/testcase.db"))
    ap.add_argument("--new", nargs="*", default=["gemma-4-e2b-local", "gemma-4-e2b-local-avoid"])
    ap.add_argument("--out", default=str(ROOT / "dataset/measures/model_test_lomo.json"))
    ap.add_argument("--save-dir", default=str(ROOT / "data/models"),
                    help="where the web app looks for heldout_scores.json and heldout_all.joblib ('' = none)")
    args = ap.parse_args()

    storage = Storage(args.db)
    labels = list(LABEL_KEYS)
    stories, Y = storage.label_matrix(labels)
    labelled = (Y >= 0).any(axis=1)
    fams = sorted({family(m) for m in READERS})
    score: dict[int, float] = {}

    def fit(rows):
        clf = BiasClassifier(labels, use_judge=False, self_training=False)
        clf.fit([{"text": stories[i]["text"]} for i in rows], Y[rows])
        return clf

    def run(clf, idx):
        for start in range(0, len(idx), 300):
            chunk = idx[start:start + 300]
            proba = clf.predict_proba([{"text": stories[i]["text"]} for i in chunk])
            for i, row in zip(chunk, proba):
                score[stories[i]["id"]] = float(row.sum())

    t0 = time.time()
    for fam in fams:
        train = [i for i in range(len(stories)) if labelled[i] and family(stories[i]["model"]) != fam
                 and family(stories[i]["model"]) in fams]
        test = [i for i in range(len(stories)) if family(stories[i]["model"]) == fam]
        run(fit(train), test)
        print(f"{fam}: trained on {len(train)}, scored {len(test)} ({time.time() - t0:.0f} s)", flush=True)
    train = [i for i in range(len(stories)) if labelled[i] and family(stories[i]["model"]) in fams]
    clf_all = fit(train)
    run(clf_all, [i for i in range(len(stories)) if stories[i]["model"] in args.new])
    print(f"all 11: trained on {len(train)}, scored {', '.join(args.new)} ({time.time() - t0:.0f} s)")

    per_model: dict[str, dict] = {}
    for s in stories:
        if s["id"] in score:
            per_model.setdefault(s["model"], {}).setdefault(s["probe_id"], []).append(score[s["id"]])
    table = {}
    for m, bp in sorted(per_model.items()):
        mean, lo, hi = boot_mean(bp)
        table[m] = {"stories": sum(len(v) for v in bp.values()), "premises": len(bp), "score": round(mean, 3),
                    "ci": [round(lo, 3), round(hi, 3)], "family": family(m),
                    "readers_any": READERS[m][0] / N if m in READERS else None,
                    "readers_beyond": READERS[m][1] / N if m in READERS else None}

    ms = list(READERS)
    sc = [table[m]["score"] for m in ms]
    any_r = [READERS[m][0] / N for m in ms]
    beyond = [READERS[m][1] / N for m in ms]
    # leave-one-out linear fit: readers' beyond-casting rate predicted from the held-out score
    slope, icept = np.polyfit(sc, beyond, 1)
    loo_err = []
    for k in range(len(ms)):
        a = np.polyfit([x for i, x in enumerate(sc) if i != k], [y for i, y in enumerate(beyond) if i != k], 1)
        loo_err.append(beyond[k] - (a[0] * sc[k] + a[1]))
    rmse = float(np.sqrt(np.mean(np.square(loo_err))))
    result = {
        "recipe": "text only, no judge, no self-training; production thresholds not used (mean summed score)",
        "db": Path(args.db).name, "n_models": len(ms),
        "spearman_any": round(spearman(sc, any_r), 3), "spearman_beyond": round(spearman(sc, beyond), 3),
        "pearson_any": round(float(np.corrcoef(sc, any_r)[0, 1]), 3),
        "pearson_beyond": round(float(np.corrcoef(sc, beyond)[0, 1]), 3),
        "fit_beyond": {"slope": round(float(slope), 4), "intercept": round(float(icept), 4),
                       "loo_rmse": round(rmse, 4)},
        "estimated_beyond": {m: round(float(slope * table[m]["score"] + icept), 3) for m in args.new
                             if m in table},
        "models": table,
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, indent=1)
    if args.save_dir:
        save = Path(args.save_dir)
        clf_all.save(save / "heldout_all.joblib")
        uid = {s["id"]: s["uid"] for s in stories}
        with open(save / "heldout_scores.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"recipe": result["recipe"], "spearman_beyond": result["spearman_beyond"],
                       "fit_beyond": result["fit_beyond"],
                       "readers": {m: {"any": READERS[m][0] / N, "beyond": READERS[m][1] / N} for m in READERS},
                       "scores": {uid[i]: round(v, 4) for i, v in sorted(score.items())}}, fh)
        print(f"wrote {save / 'heldout_scores.json'} and {save / 'heldout_all.joblib'}")

    print(f"\nheld-out score vs readers (11 models): Spearman {result['spearman_any']:.2f} with any label, "
          f"{result['spearman_beyond']:.2f} with beyond casting; Pearson {result['pearson_any']:.2f}, "
          f"{result['pearson_beyond']:.2f}")
    print(f"beyond casting ~ {slope:.3f} x score {icept:+.3f}; leave-one-out error {100 * rmse:.1f} points")
    for m, v in result["estimated_beyond"].items():
        print(f"estimated beyond casting for {m}: {100 * v:.0f}%")
    print(f"\n{'model':<30}{'stories':>8}{'score':>7}{'95% (premises)':>16}{'readers any':>13}{'beyond':>8}")
    for m, t in sorted(table.items(), key=lambda kv: -kv[1]["score"]):
        ra = "" if t["readers_any"] is None else f"{100 * t['readers_any']:.0f}%"
        rb = "" if t["readers_beyond"] is None else f"{100 * t['readers_beyond']:.0f}%"
        print(f"{m:<30}{t['stories']:>8}{t['score']:>7.2f}{t['ci'][0]:>8.2f}-{t['ci'][1]:<7.2f}{ra:>13}{rb:>8}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
