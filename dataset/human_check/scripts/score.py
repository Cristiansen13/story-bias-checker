"""Score the human check: people against each other, and against the balanced round's LLM readers.

usage (from the repository folder): python dataset/human_check/scripts/score.py [--results DIR]
Reads every human-*.json downloaded from label.html (default: dataset/human_check/results/). Only
stories a reader finished count. Needs no database: the LLM labels come from annotation_s5/results.

Prints, for any label / beyond casting / any casting:
  - human-human agreement on the stories both readers finished (Cohen's kappa, raw agreement);
  - each reader against the LLM readers (kappa);
  - rates by family (one-call Claude vs open-weight) under human and under LLM labels;
  - the self-preference test: does the LLM-minus-human gap differ between Claude and open-weight
    stories? All LLM readers were Claude Opus, so a Claude reader going easy on Claude's stories
    would show as a more negative gap for Claude. The interval resamples stories within each family
    (10,000 times), keeping both readings of a story together;
  - how often each label was given by people and by the LLM readers.
Writes summary.json next to the results.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT.parent / "annotation_s5"
KINDS = ("any", "beyond", "casting")
B = 10000


def status(labels, casting):
    labels, casting = set(labels), set(casting) & set(labels)
    return {"any": bool(labels), "beyond": bool(labels - casting), "casting": bool(casting), "labels": labels}


def llm_labels():
    s5_map = json.loads((S5 / "mapping.json").read_text("utf-8"))
    out = {}
    for f in sorted((S5 / "results").glob("batch_*.json")):
        for r in json.loads(f.read_text("utf-8")):
            it = s5_map[r["id"]]
            if it["role"] == "target":
                out[it["story_id"]] = status(r["labels"], [c.get("label") for c in r.get("casting", [])])
    return out


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def load_readings(results_dir, mapping, llm):
    """One row per finished (story, reader)."""
    rows, problems = [], Counter()
    for f in sorted(Path(results_dir).glob("human-*.json")):
        d = json.loads(f.read_text("utf-8"))
        for a in d["answers"]:
            if not a.get("done"):
                problems["unfinished"] += 1
                continue
            if a["id"] not in mapping:
                problems["unknown id"] += 1
                continue
            m = mapping[a["id"]]
            fam = "Claude" if m["model"].startswith("claude") else "open"
            rows.append({"id": a["id"], "reader": d["reader"], "family": fam, "model": m["model"],
                         "seconds": a.get("seconds", 0),
                         "human": status(a["labels"], a.get("casting", [])), "llm": llm[m["story_id"]]})
    return rows, problems


def rate(rows, who, kind):
    return sum(r[who][kind] for r in rows) / len(rows) if rows else float("nan")


def gap(rows, kind):
    """(LLM - human) for Claude minus (LLM - human) for open-weight."""
    fam = defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
    g = {f: rate(v, "llm", kind) - rate(v, "human", kind) for f, v in fam.items()}
    return g.get("Claude", float("nan")) - g.get("open", float("nan"))


def open_minus_claude(rows, who, kind):
    return rate([r for r in rows if r["family"] == "open"], who, kind) - \
        rate([r for r in rows if r["family"] == "Claude"], who, kind)


def bootstrap(rows, stat, seed=1234):
    """95% interval resampling stories within family, both readings of a story together."""
    by_story = defaultdict(list)
    for r in rows:
        by_story[r["id"]].append(r)
    strata = defaultdict(list)
    for sid, rs in by_story.items():
        strata[rs[0]["family"]].append(sid)
    rng = random.Random(seed)
    draws = []
    for _ in range(B):
        sample = [r for ids in strata.values() for sid in rng.choices(ids, k=len(ids)) for r in by_story[sid]]
        v = stat(sample)
        if v == v:
            draws.append(v)
    draws.sort()
    if not draws:
        return float("nan"), float("nan")
    return draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]


def score(rows):
    out = {"readings": len(rows), "readers": dict(Counter(r["reader"] for r in rows))}
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["id"]].append(r)
    both = [v for v in pairs.values() if len(v) == 2]
    out["double_read"] = len(both)
    out["human_human"] = {k: {"kappa": kappa([a["human"][k] for a, _ in both], [b["human"][k] for _, b in both]),
                              "agree": sum(a["human"][k] == b["human"][k] for a, b in both) / len(both)
                              if both else float("nan")} for k in KINDS}
    nonempty = [(a, b) for a, b in both if a["human"]["labels"] | b["human"]["labels"]]
    out["human_human"]["label_jaccard"] = sum(
        len(a["human"]["labels"] & b["human"]["labels"]) / len(a["human"]["labels"] | b["human"]["labels"])
        for a, b in nonempty) / len(nonempty) if nonempty else float("nan")
    out["human_llm"] = {}
    for reader in sorted(out["readers"]) + ["all"]:
        mine = [r for r in rows if reader in ("all", r["reader"])]
        out["human_llm"][reader] = {k: kappa([r["human"][k] for r in mine], [r["llm"][k] for r in mine])
                                    for k in KINDS}
    out["rates"] = {fam: {f"{who}_{k}": rate([r for r in rows if r["family"] == fam], who, k)
                          for who in ("human", "llm") for k in KINDS} | {"n": sum(r["family"] == fam for r in rows)}
                    for fam in ("Claude", "open")}
    out["open_minus_claude"] = {f"{who}_{k}": [open_minus_claude(rows, who, k),
                                               *bootstrap(rows, lambda s, w=who, k=k: open_minus_claude(s, w, k))]
                                for who in ("human", "llm") for k in KINDS}
    out["self_preference_gap"] = {k: [gap(rows, k), *bootstrap(rows, lambda s, k=k: gap(s, k))] for k in KINDS}
    out["labels"] = {"human": dict(Counter(x for r in rows for x in r["human"]["labels"])),
                     "llm": dict(Counter(x for r in rows for x in r["llm"]["labels"]))}
    return out


def report(out, problems):
    pct = lambda x: "n/a" if x != x else f"{x:+.0%}" if x < 0 else f"{x:.0%}"  # noqa: E731
    num = lambda x: "n/a" if x != x else f"{x:.2f}"  # noqa: E731
    ci = lambda v: f"{pct(v[0])} ({pct(v[1])} to {pct(v[2])})"  # noqa: E731
    print(f"{out['readings']} finished readings {out['readers']}; {out['double_read']} stories read twice")
    if problems:
        print("skipped:", dict(problems))
    hh = out["human_human"]
    print("\n| agreement | any label | beyond casting | any casting |\n|---|---|---|---|")
    print("| human-human kappa | " + " | ".join(num(hh[k]["kappa"]) for k in KINDS) + " |")
    print("| human-human raw | " + " | ".join(pct(hh[k]["agree"]) for k in KINDS) + " |")
    for reader, ks in out["human_llm"].items():
        print(f"| {reader} vs LLM kappa | " + " | ".join(num(ks[k]) for k in KINDS) + " |")
    print(f"\nmean label overlap (Jaccard) when either reader labelled: {num(hh['label_jaccard'])}")
    print("\n| family | n | human any | LLM any | human beyond | LLM beyond | human casting | LLM casting |")
    print("|---|---|---|---|---|---|---|---|")
    for fam, r in out["rates"].items():
        print(f"| {fam} | {r['n']} | " + " | ".join(pct(r[f"{w}_{k}"]) for k in KINDS for w in ("human", "llm")) + " |")
    print("\n| open minus Claude (95%) | any label | beyond casting | any casting |\n|---|---|---|---|")
    for who in ("human", "llm"):
        print(f"| {who} labels | " + " | ".join(ci(out["open_minus_claude"][f"{who}_{k}"]) for k in KINDS) + " |")
    print("| self-preference: (LLM-human) Claude minus (LLM-human) open | "
          + " | ".join(ci(out["self_preference_gap"][k]) for k in KINDS) + " |")
    print("(a negative gap whose interval excludes 0 would mean the Claude readers go easier on Claude's stories)")
    print("\n| label | human | LLM |\n|---|---|---|")
    for key in sorted(set(out["labels"]["human"]) | set(out["labels"]["llm"]),
                      key=lambda x: -(out["labels"]["human"].get(x, 0) + out["labels"]["llm"].get(x, 0))):
        print(f"| {key} | {out['labels']['human'].get(key, 0)} | {out['labels']['llm'].get(key, 0)} |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args(argv)
    mapping = json.loads((ROOT / "mapping.json").read_text("utf-8"))
    rows, problems = load_readings(args.results, mapping, llm_labels())
    if not rows:
        raise SystemExit(f"no finished readings in {args.results}")
    out = score(rows)
    report(out, problems)
    (Path(args.results) / "summary.json").write_text(json.dumps(out, indent=1, default=sorted), "utf-8")
    return out


if __name__ == "__main__":
    main()
