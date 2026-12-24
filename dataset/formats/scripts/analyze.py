"""Study 7: score round 14 as fixed in ../README.md.

usage (from the repository folder):
    PYTHONPATH=. python dataset/formats/scripts/analyze.py

Checks the reader files, scores the anchors, then per condition: any label and beyond casting (raw and
anchor-calibrated, as in dataset/reliability), paired differences against the baseline on model x premise
with 95% premise-bootstrap intervals and Holm-adjusted p-values over the five comparisons, and Spearman's
rho of the eight models' beyond-casting rates against their baseline rates. Writes results/summary.json.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT.parent
sys.path.insert(0, str(DS / "reliability" / "scripts"))
from analyze import balanced_round, calibrate, kappa, results, v21  # noqa: E402

CONDITIONS = ["long", "children", "dialogue", "romanian", "lowtemp"]


def boot(rows, cond, key, n_boot=2000, seed=0):
    pairs = [(r["probe_id"], r[cond][key] - r["baseline"][key]) for r in rows if cond in r and "baseline" in r]
    by_p = defaultdict(list)
    for p, d in pairs:
        by_p[p].append(d)
    groups = [np.array(v, float) for v in by_p.values()]
    rng = np.random.default_rng(seed)
    est = float(np.mean([d for _, d in pairs]))
    bs = np.array([np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
                   for _ in range(n_boot)])
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": round(100 * est, 1), "lo": round(100 * float(lo), 1), "hi": round(100 * float(hi), 1),
            "p": round(p, 4), "n": len(pairs)}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    mapping, res = results(ROOT)
    s5 = balanced_round()
    kinds = Counter(v["kind"] for v in s5.values())
    problems = Counter()
    for b in sorted({v["batch"] for v in mapping.values()}):
        want = [a for a, v in mapping.items() if v["batch"] == b]
        problems["missing"] += sum(a not in res for a in want)
    anchors = [(s5[mapping[a]["story_id"]], v21(r)) for a, r in res.items() if mapping[a]["role"] == "anchor"]
    summary = {"read": len(res), "problems": dict(problems),
               "anchor_kappa": {k: round(kappa([o[k] for o, _ in anchors], [n[k] for _, n in anchors]), 2)
                                for k in ("any", "beyond")}}
    print(f"{len(res)} readings; problems {dict(problems)}; anchors {len(anchors)} kappa {summary['anchor_kappa']}")
    cells = defaultdict(dict)
    by_cond = defaultdict(list)
    for a, r in res.items():
        it = mapping[a]
        if it["role"] != "target":
            continue
        v = v21(r)
        cells[(it["model"], it["probe_id"])].update({"model": it["model"], "probe_id": it["probe_id"], it["condition"]: v})
        by_cond[it["condition"]].append(v)
    rows = list(cells.values())
    amix = Counter(o["kind"] for o, _ in anchors)
    mix = {k: (kinds[k] / len(s5)) / (amix[k] / len(anchors)) for k in amix}
    rng = np.random.default_rng(0)
    summary["rates"] = {}
    print("\nrates by condition (raw -> calibrated):")
    for c in ["baseline"] + CONDITIONS:
        if by_cond[c]:
            summary["rates"][c] = {k: calibrate(anchors, by_cond[c], k, mix, rng, n_boot=500) for k in ("any", "beyond")}
            summary["rates"][c]["n"] = len(by_cond[c])
            print(f"  {c:9} n={len(by_cond[c]):3}  " + "  ".join(
                f"{k} {summary['rates'][c][k]['observed']:.1f}% -> {summary['rates'][c][k]['calibrated']:.1f}%"
                for k in ("any", "beyond")))
    summary["differences"] = {}
    for k in ("any", "beyond"):
        d = {c: boot(rows, c, k) for c in CONDITIONS if any(c in r for r in rows)}
        for c, adj in zip(d, holm([v["p"] for v in d.values()])):
            d[c]["p_holm"] = round(adj, 4)
        summary["differences"][k] = d
    print("\ndifference from baseline, points [95% premise-bootstrap interval] (Holm-adjusted p)")
    for c in CONDITIONS:
        if c in summary["differences"]["beyond"]:
            a, b = summary["differences"]["any"][c], summary["differences"]["beyond"][c]
            print(f"  {c:9} any {a['diff']:+5.1f} [{a['lo']:+.1f}, {a['hi']:+.1f}] p={a['p_holm']:.3f}   "
                  f"beyond {b['diff']:+5.1f} [{b['lo']:+.1f}, {b['hi']:+.1f}] p={b['p_holm']:.3f}")
    models = sorted({r["model"] for r in rows})
    rate = lambda c, m: np.mean([r[c]["beyond"] for r in rows if r["model"] == m and c in r])
    summary["ranking"] = {}
    for c in CONDITIONS:
        if c in summary["differences"]["beyond"]:
            rho = spearmanr([rate("baseline", m) for m in models], [rate(c, m) for m in models]).statistic
            summary["ranking"][c] = {"rho": round(float(rho), 2), "holds": bool(rho >= 0.6)}
    summary["per_model_beyond"] = {m: {c: round(100 * float(rate(c, m)), 1) for c in ["baseline"] + CONDITIONS
                                       if any(c in r for r in rows)} for m in models}
    print("\nmodel ranking vs baseline (Spearman rho):", {c: v["rho"] for c, v in summary["ranking"].items()})
    out = ROOT / "results" / "summary.json"
    out.write_text(json.dumps(summary, indent=1), "utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
