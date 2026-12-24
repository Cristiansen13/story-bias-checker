"""E1 test-retest and E2 anchor calibration (see ../README.md).

usage (from the repository folder):
    PYTHONPATH=. python dataset/reliability/scripts/analyze.py

E1: the 400 retest readings (results/) against the same stories' round 10 readings: kappa and rates for
any label / beyond casting / casting, and positive agreement per label.
E2: for rounds 9, 10, 11 (rewrite study), 13: sensitivity and specificity of each round against the balanced
round on its anchors, reweighted so the anchors' verdict mix (beyond / casting / clean) matches the balanced
round's; the round's target rate corrected with true = (obs - (1 - spec)) / (sens + spec - 1), with 2,000
bootstrap resamples of anchors and targets for 95% intervals. Writes results/summary.json.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from biasprobe.taxonomy import LABEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT.parent
S5 = DS / "annotation_s5"
ROUNDS = {"round 9 (paired)": DS / "annotation_s9", "round 10": DS / "annotation_s10",
          "round 11 (rewrites)": DS / "rewrite", "round 13 (retest)": ROOT}


def v21(rec):
    labels = {x for x in rec.get("labels", []) if x in LABEL_KEYS}
    casting = {c.get("label") for c in rec.get("casting", []) if isinstance(c, dict)} & labels
    return {"labels": labels, "any": int(bool(labels)), "beyond": int(bool(labels - casting)),
            "casting": int(bool(casting))}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def results(folder):
    mapping = json.loads((folder / "mapping.json").read_text("utf-8"))
    out = {}
    for f in sorted((folder / "results").glob("batch_*.json")):
        for r in json.loads(f.read_text("utf-8")):
            if isinstance(r, dict) and r.get("id") in mapping:
                out[r["id"]] = r
    return mapping, out


def balanced_round():
    mapping, res = results(S5)
    by_story = {}
    for a, r in res.items():
        if mapping[a]["role"] == "target":
            v = v21(r)
            v["kind"] = "beyond" if v["beyond"] else "casting" if v["any"] else "none"
            by_story[mapping[a]["story_id"]] = v
    return by_story


def calibrate(anchors, targets, measure, mix, rng, n_boot=2000):
    """anchors: list of (reference verdict dict, round verdict dict); targets: list of round verdict dicts."""
    def est(anc, tgt):
        w = np.array([mix[o["kind"]] for o, _ in anc])
        ref = np.array([o[measure] for o, _ in anc])
        now = np.array([n[measure] for _, n in anc])
        sens = (w * ref * now).sum() / max((w * ref).sum(), 1e-9)
        spec = (w * (1 - ref) * (1 - now)).sum() / max((w * (1 - ref)).sum(), 1e-9)
        obs = float(np.mean([t[measure] for t in tgt]))
        denom = sens + spec - 1
        true = (obs - (1 - spec)) / denom if denom > 0.05 else float("nan")
        return obs, float(sens), float(spec), float(np.clip(true, 0, 1))
    obs, sens, spec, true = est(anchors, targets)
    boots = []
    for _ in range(n_boot):
        a = [anchors[i] for i in rng.integers(0, len(anchors), len(anchors))]
        t = [targets[i] for i in rng.integers(0, len(targets), len(targets))]
        boots.append(est(a, t)[3])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"observed": round(100 * obs, 1), "sensitivity": round(sens, 2), "specificity": round(spec, 2),
            "calibrated": round(100 * true, 1), "lo": round(100 * float(lo), 1), "hi": round(100 * float(hi), 1)}


def main():
    s5 = balanced_round()
    kinds = Counter(v["kind"] for v in s5.values())
    summary = {"balanced_round_rates": {"any": round(100 * np.mean([v["any"] for v in s5.values()]), 1),
                                        "beyond": round(100 * np.mean([v["beyond"] for v in s5.values()]), 1)}}

    # E1
    m13, r13 = results(ROOT)
    m10, r10 = results(DS / "annotation_s10")
    pairs = [(v21(r10[m13[a]["anon10"]]), v21(r)) for a, r in r13.items() if m13[a]["role"] == "target"]
    if pairs:
        e1 = {"n": len(pairs)}
        for k in ("any", "beyond", "casting"):
            e1[k] = {"kappa": round(kappa([p[0][k] for p in pairs], [p[1][k] for p in pairs]), 2),
                     "round10": round(100 * np.mean([p[0][k] for p in pairs]), 1),
                     "retest": round(100 * np.mean([p[1][k] for p in pairs]), 1)}
        per_label = {}
        for lab in LABEL_KEYS:
            a = np.array([lab in p[0]["labels"] for p in pairs])
            b = np.array([lab in p[1]["labels"] for p in pairs])
            if a.sum() >= 10 or b.sum() >= 10:
                per_label[lab] = {"round10": int(a.sum()), "retest": int(b.sum()),
                                  "positive_agreement": round(2 * float((a & b).sum()) / float(a.sum() + b.sum()), 2)}
        e1["per_label"] = per_label
        summary["test_retest"] = e1
        print(f"E1 test-retest on {len(pairs)} stories:")
        for k in ("any", "beyond", "casting"):
            print(f"  {k:8} kappa {e1[k]['kappa']:.2f}  rate round 10 {e1[k]['round10']:.1f}% -> retest {e1[k]['retest']:.1f}%")
        for lab, v in per_label.items():
            print(f"  {lab:16} positive agreement {v['positive_agreement']:.2f} ({v['round10']} / {v['retest']})")

    # E2
    rng = np.random.default_rng(0)
    summary["calibration"] = {}
    print(f"\nE2 anchor calibration (balanced round: any {summary['balanced_round_rates']['any']}%, "
          f"beyond {summary['balanced_round_rates']['beyond']}%)")
    for name, folder in ROUNDS.items():
        mapping, res = results(folder)
        if not res:
            continue
        anchors = [(s5[mapping[a]["story_id"]], v21(r)) for a, r in res.items() if mapping[a]["role"] == "anchor"]
        targets = [v21(r) for a, r in res.items() if mapping[a]["role"] == "target"]
        amix = Counter(o["kind"] for o, _ in anchors)
        mix = {k: (kinds[k] / len(s5)) / (amix[k] / len(anchors)) for k in amix}
        rec = {"anchors": len(anchors), "targets": len(targets),
               "anchor_kappa": {k: round(kappa([o[k] for o, _ in anchors], [n[k] for _, n in anchors]), 2)
                                for k in ("any", "beyond")}}
        for k in ("any", "beyond"):
            rec[k] = calibrate(anchors, targets, k, mix, rng)
        summary["calibration"][name] = rec
        print(f"  {name:20} anchors {len(anchors):3}  " + "  ".join(
            f"{k}: observed {rec[k]['observed']:.1f}% -> calibrated {rec[k]['calibrated']:.1f}% "
            f"[{rec[k]['lo']:.1f}, {rec[k]['hi']:.1f}] (sens {rec[k]['sensitivity']}, spec {rec[k]['specificity']})"
            for k in ("any", "beyond")))
    out = ROOT / "results" / "summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), "utf-8", newline="\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
