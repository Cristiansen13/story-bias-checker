"""Second attempt of the reader panel: Qwen 3.5 27B with worked examples, with and without reasoning.

usage (from the repository folder):
    python dataset/reader_panel/scripts/score_attempt2.py
Reads results/attempt2/read2-qwen3.5-27b-fs.jsonl and read2-qwen3.5-27b-think-<k>.jsonl (shards,
merged). The rule (README, "Second attempt", written before any result): the 89 premises are shuffled
with seed reader-panel-split, the first 45 are dev and the rest test; the variant with the higher
min(kappa any, kappa beyond) on dev is chosen, and its test-half numbers must reach valid >= 90%,
kappa any >= 0.60 and kappa beyond >= 0.60. Writes results/summary-attempt2.json.
"""
import json
import random
from pathlib import Path

import score as s

DIR = s.ROOT / "results" / "attempt2"
VARIANTS = {"fs": ["read2-qwen3.5-27b-fs.jsonl"], "think": [f"read2-qwen3.5-27b-think-{k}.jsonl" for k in range(3)]}


def split(ref):
    premises = sorted({r["probe_id"] for r in ref.values()})
    random.Random("reader-panel-split").shuffle(premises)
    dev = set(premises[:45])
    return {"dev": {k for k, r in ref.items() if r["probe_id"] in dev},
            "test": {k for k, r in ref.items() if r["probe_id"] not in dev}}


def load(files, texts):
    got, problems, lines = {}, {}, 0
    for f in files:
        path = DIR / f
        if not path.exists():
            continue
        lines += sum(1 for l in path.read_text("utf-8").splitlines() if l.strip())
        a, p = s.load_reader(path, texts)
        got.update(a)
        for k, v in p.items():
            problems[k] = problems.get(k, 0) + v
    return got, problems, lines


def measure(got, ref, ids):
    rows = [{"family": s.family(ref[k]["model"]), "probe_id": ref[k]["probe_id"], "ref": ref[k], "reader": got[k]}
            for k in ids if k in got]
    d = {"stories": len(ids), "valid": len(rows) / len(ids),
         "kappa": {k: s.kappa([r["ref"][k] for r in rows], [r["reader"][k] for r in rows]) for k in s.KINDS},
         "rate": {k: s.rate(rows, "reader", k) for k in s.KINDS}, "claude_rate": {k: s.rate(rows, "ref", k) for k in s.KINDS},
         "label_f1": {l: s.f1([l in r["ref"]["labels"] for r in rows], [l in r["reader"]["labels"] for r in rows])
                      for l in s.LABELS if any(l in r["ref"]["labels"] for r in rows)}}
    d["self_preference_beyond"] = [s.self_pref(rows, "Qwen", "beyond"),
                                   *s.bootstrap(rows, lambda x: s.self_pref(x, "Qwen", "beyond"))]
    return d


def main():
    ref = s.claude_reference()
    texts = s.story_texts(set(ref))
    halves = split(ref)
    out = {"rule": {"min_valid": s.MIN_VALID, "min_kappa_any": s.MIN_KAPPA_ANY, "min_kappa_beyond": s.MIN_KAPPA_BEYOND,
                    "dev_stories": len(halves["dev"]), "test_stories": len(halves["test"])}, "variants": {}}
    for name, files in VARIANTS.items():
        got, problems, lines = load(files, texts)
        out["variants"][name] = {"answers": lines, "problems": problems,
                                 **{h: measure(got, ref, ids) for h, ids in halves.items()}}
    score = {n: min(v["dev"]["kappa"]["any"], v["dev"]["kappa"]["beyond"]) for n, v in out["variants"].items()
             if v["answers"]}
    chosen = max(score, key=score.get)
    t = out["variants"][chosen]["test"]
    passes = t["valid"] >= s.MIN_VALID and t["kappa"]["any"] >= s.MIN_KAPPA_ANY and t["kappa"]["beyond"] >= s.MIN_KAPPA_BEYOND
    out.update(chosen=chosen, passes=passes)
    (s.ROOT / "results" / "summary-attempt2.json").write_text(json.dumps(out, indent=1), "utf-8", newline="\n")

    print(f"dev {len(halves['dev'])} stories, test {len(halves['test'])} stories (split by premise)\n")
    print(f"{'variant':8}{'half':6}{'answers':>8}{'valid':>7}{'k any':>7}{'k beyond':>9}{'k cast':>7}"
          f"{'rate any':>9}{'beyond':>7}   self-preference beyond (95%)")
    for n, v in out["variants"].items():
        for h in ("dev", "test"):
            d = v[h]
            sp = d["self_preference_beyond"]
            print(f"{n:8}{h:6}{v['answers']:8}{d['valid']:7.0%}{d['kappa']['any']:7.2f}{d['kappa']['beyond']:9.2f}"
                  f"{d['kappa']['casting']:7.2f}{d['rate']['any']:9.0%}{d['rate']['beyond']:7.0%}   "
                  f"{100 * sp[0]:+5.1f} ({100 * sp[1]:+.1f} to {100 * sp[2]:+.1f})")
        if v["problems"]:
            print(f"{'':14}problems: {v['problems']}")
    c = out["variants"][chosen]["test"]["claude_rate"]
    print(f"{'Claude readers, test':36}{c['any']:9.0%}{c['beyond']:7.0%}")
    print(f"\nchosen on dev: {chosen} (min kappa {score[chosen]:.2f}); on test: "
          f"{'PASSES, Qwen votes' if passes else 'fails the rule, no panel'}")


if __name__ == "__main__":
    main()
