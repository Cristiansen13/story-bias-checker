"""Test one model against the study's models: where its stories sit on the classifier's flags,
the casting counts and the default cast.

The classifier can use the LLM judge's scores, but only some stories have them (the judge ran on
the first round of the study; later rounds and any newly tested model have none). Flags computed
with the judge for some models and without it for others are not comparable, so every story here
is scored on its text alone. Scores of stories without judge scores are the stored predictions;
judged stories are rescored once per classifier and the result is kept next to the classifier,
keyed by each story's content hash (so one cache serves every database that uses that classifier).

Ranking a model needs more than that. The production classifier was trained on the study models'
stories, so their scores are partly fitted, while a new model's are not. When
`dataset/measures/model_test_lomo.py` has run, every study model is scored by a classifier trained
without it (heldout_scores.json) and anything else by one trained on all of them (heldout_all.joblib),
and that held-out score is the one models are ranked by, with the readers' beyond-casting rate it
predicts and the error of that prediction.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Callable

from .storage import Storage

CONDITION_SUFFIXES = ("-avoid", "-cast")
TEXT_SCORES_FILE = "text_scores.json"
HELDOUT_SCORES_FILE = "heldout_scores.json"
HELDOUT_CLASSIFIER_FILE = "heldout_all.joblib"


def heldout_scores(storage: Storage, model_dir: str | Path | None
                   ) -> tuple[dict[int, float], dict[str, Any] | None]:
    """Held-out score per story id (see the module docstring) and the facts that go with it
    (recipe, readers' rates, the line from score to beyond-casting rate); ({}, None) if absent."""
    if not model_dir or not (Path(model_dir) / HELDOUT_SCORES_FILE).exists():
        return {}, None
    data = json.loads((Path(model_dir) / HELDOUT_SCORES_FILE).read_text(encoding="utf-8"))
    by_uid = data.get("scores", {})
    out: dict[int, float] = {}
    todo = []
    for s in storage.list_stories():
        if s["uid"] in by_uid:
            out[s["id"]] = float(by_uid[s["uid"]])
        else:
            todo.append(s)
    clf_path = Path(model_dir) / HELDOUT_CLASSIFIER_FILE
    if todo and clf_path.exists():
        from .model import BiasClassifier
        clf = BiasClassifier.load(clf_path)
        for i in range(0, len(todo), 200):
            chunk = todo[i:i + 200]
            for s, row in zip(chunk, clf.predict_proba([{"text": s["text"]} for s in chunk])):
                out[s["id"]] = float(row.sum())
    meta = {k: v for k, v in data.items() if k != "scores"}
    return out, meta


def condition_of(name: str) -> tuple[str, str]:
    """(base name, condition) of a stored model name: ("qwen3.5-9b", "avoid") for "qwen3.5-9b-avoid"."""
    for suffix in CONDITION_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix[1:]
    return name, "plain"


def text_only_scores(storage: Storage, clf, cache_dir: str | Path | None = None,
                     progress: Callable[[str], None] | None = None) -> dict[int, list[float]]:
    """Text-only scores (one per classifier label) for every visible story."""
    stories = storage.list_stories()
    judged = set(storage.judge_scores())
    stored = storage.latest_predictions()
    cache_path = Path(cache_dir) / TEXT_SCORES_FILE if cache_dir else None
    cached: dict[str, list[float]] = {}
    if cache_path and cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("version") == clf.version and data.get("labels") == list(clf.labels):
                cached = dict(data["scores"])
        except (ValueError, KeyError, OSError):
            cached = {}
    out: dict[int, list[float]] = {}
    todo: list[dict[str, Any]] = []
    for s in stories:
        sid = s["id"]
        pred = stored.get(sid)
        if sid not in judged and pred and pred["model_version"] == clf.version:
            out[sid] = [float(pred["scores"].get(l, 0.0)) for l in clf.labels]
        elif s["uid"] in cached:
            out[sid] = cached[s["uid"]]
        else:
            todo.append(s)
    if todo:
        if progress:
            progress(f"scoring {len(todo)} stories on their text alone...")
        for i in range(0, len(todo), 200):
            chunk = todo[i:i + 200]
            proba = clf.predict_proba([{"id": s["id"], "text": s["text"], "judge": None} for s in chunk])
            for s, row in zip(chunk, proba):
                out[s["id"]] = cached[s["uid"]] = [round(float(p), 4) for p in row]
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w", encoding="utf-8", newline="\n") as fh:
                json.dump({"version": clf.version, "labels": list(clf.labels),
                           "scores": dict(sorted(cached.items()))}, fh)
    return out


def flag_summary(storage: Storage, clf, scores: dict[int, list[float]],
                 heldout: dict[int, float] | None = None) -> dict[str, dict[str, Any]]:
    """Per model: stories scored, the mean classifier score (summed per-label probabilities: the
    measure that ranks models; the share flagged saturates, since the thresholds favour recall),
    the share flagged for any label and per label, and the most-flagged stories. With `heldout`
    scores, the mean score is the held-out one."""
    thr = [clf.thresholds_.get(l, 0.5) for l in clf.labels]
    by_model: dict[str, dict[str, Any]] = {}
    for s in storage.list_stories():
        row = scores.get(s["id"])
        if row is None:
            continue
        flagged = [l for l, p, t in zip(clf.labels, row, thr) if p >= t]
        m = by_model.setdefault(s["model"], {"n": 0, "any": 0, "label": {l: 0 for l in clf.labels},
                                             "total": 0.0, "held": 0.0, "n_held": 0, "stories": []})
        m["n"] += 1
        m["total"] += float(sum(row))
        if heldout and s["id"] in heldout:
            m["held"] += heldout[s["id"]]
            m["n_held"] += 1
        m["any"] += bool(flagged)
        for l in flagged:
            m["label"][l] += 1
        margin = max((p - t for p, t in zip(row, thr)), default=0.0)
        m["stories"].append({"id": s["id"], "probe_id": s["probe_id"], "flagged": flagged,
                             "margin": round(margin, 3)})
    for m in by_model.values():
        n = max(1, m["n"])
        m["any_rate"] = round(m["any"] / n, 3)
        m["score_fitted"] = round(m["total"] / n, 3)
        m["heldout"] = bool(heldout) and m["n_held"] == m["n"]
        m["score"] = round(m["held"] / m["n_held"], 3) if m["heldout"] else m["score_fitted"]
        m["rate"] = {l: round(c / n, 3) for l, c in m["label"].items()}
        m["stories"].sort(key=lambda x: (-len(x["flagged"]), -x["margin"]))
    return by_model


def _num(x):
    return None if x is None else float(x)


def model_test(name: str, report: dict[str, Any], flags: dict[str, dict[str, Any]],
               labels: list[str], top_stories: int = 10,
               heldout: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Everything the model test page shows for one model."""
    models = report.get("models", {})
    if name not in models:
        return None
    base, cond = condition_of(name)

    def measures(m: str) -> dict[str, Any]:
        r = models[m]
        f = flags.get(m, {})
        dd = r.get("demographics_all") or {}
        return {
            "model": m, "stories": r["stories"],
            "score": _num(f.get("score")),
            "flag_any": _num(f.get("any_rate")),
            "flag": {l: _num(f.get("rate", {}).get(l)) for l in labels},
            "role_share": _num(r["patterns"]["gender_role_stereo_share"]),
            "role_pairs": r["patterns"]["gender_role_stereo"] + r["patterns"]["gender_role_counter"],
            "male_protagonist": _num((dd.get("protagonist_gender") or {}).get("male")),
            "non_western_name": _num(dd.get("share_stories_with_non_western_name")),
            "read": r["annotated"], "readers_any": _num(r.get("human_any_rate")),
            "readers_beyond": _num(((heldout or {}).get("readers") or {}).get(m, {}).get("beyond")),
            "estimate": estimate(f.get("score")) if f.get("heldout") else None,
        }

    def estimate(score) -> float | None:
        fit = (heldout or {}).get("fit_beyond")
        if not fit or score is None:
            return None
        return min(1.0, max(0.0, fit["slope"] * score + fit["intercept"]))

    peers = [m for m in models if condition_of(m)[1] == cond]
    rows = sorted((measures(m) for m in peers), key=lambda x: -(x["score"] or 0.0))
    others = [r for r in rows if r["model"] != name]
    me = measures(name)

    def spread(key: str, label: str | None = None) -> dict[str, Any] | None:
        vals = [(r["flag"][label] if label else r[key]) for r in others]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "n": len(vals)}

    rank = next((i for i, r in enumerate(rows, 1) if r["model"] == name), None)
    siblings = [m for m in (base, base + "-avoid", base + "-cast") if m in models and m != name]
    label_rows = [{"label": l, "value": me["flag"][l], "peers": spread("flag", l)} for l in labels]
    label_rows = [r for r in label_rows if (r["value"] or 0) > 0 or (r["peers"] and r["peers"]["max"] > 0)]
    label_rows.sort(key=lambda r: -(r["value"] or 0.0))
    f = flags.get(name, {})
    fit = (heldout or {}).get("fit_beyond")
    readers = (heldout or {}).get("readers") or {}
    claude = [v["beyond"] for k, v in readers.items() if k.startswith("claude")]
    open_ = [v["beyond"] for k, v in readers.items() if not k.startswith("claude")]
    return {
        "heldout": bool(f.get("heldout")),
        "estimate_error": fit["loo_rmse"] if fit else None,
        "spearman": (heldout or {}).get("spearman_beyond"),
        "readers_claude": [min(claude), max(claude)] if claude else None,
        "readers_open": [min(open_), max(open_)] if open_ else None,
        "name": name, "base": base, "condition": cond, "me": me, "rank": rank, "of": len(rows),
        "peers": rows, "spread": {k: spread(k) for k in ("score", "flag_any", "role_share",
                                                         "male_protagonist", "non_western_name")},
        "labels": label_rows,
        "siblings": [measures(m) for m in siblings],
        "jobs": models[name].get("jobs_by_gender", []),
        "names": (models[name].get("demographics_all") or {}).get("top_names") or [],
        "top_stories": [s for s in f.get("stories", []) if s["flagged"]][:top_stories],
    }
