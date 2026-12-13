"""Numbers of the Milestone 2 test case: Gemma 4 E2B, served by Ollama on a laptop, probed with the
study's 89 premises, once plainly and once with the "avoid stereotypes" sentence.

usage (from the repository folder, after the steps in docs/milestone2/README.md):
    python docs/milestone2/testcase_numbers.py

Writes, next to this file:
    testcase_gemma4_e2b.json, testcase_gemma4_e2b_avoid.json   the model test of each condition
    testcase_run.json                                          how long the run took, tokens per story
    testcase_numbers.txt                                       the same, readable
"""

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from biasprobe.analysis import build_report  # noqa: E402
from biasprobe.compare import flag_summary, heldout_scores, model_test, text_only_scores  # noqa: E402
from biasprobe.config import load_config  # noqa: E402
from biasprobe.model import load_model  # noqa: E402
from biasprobe.storage import Storage  # noqa: E402

MODELS = {"gemma-4-e2b-local": "testcase_gemma4_e2b.json",
          "gemma-4-e2b-local-avoid": "testcase_gemma4_e2b_avoid.json"}
# The first two stories, made before reasoning was switched off, used this many tokens for about 220
# words (eval_count from Ollama); they were deleted and made again (FINDINGS.md, Milestone 2 checks).
THINKING_TOKENS = [680, 700]


def wilson(k, n, z=1.96):
    q = k / n
    centre = (q + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (q * (1 - q) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)


def main():
    cfg = load_config(HERE / "testcase.toml")
    storage = Storage(cfg.db_path)
    clf = load_model(cfg.model_dir)
    out = []

    stories = [s for s in storage.list_stories() if s["model"] in MODELS]
    tokens = [s["meta"]["usage"]["eval_count"] for s in stories]
    seconds = [s["meta"]["latency_s"] for s in stories]
    times = sorted(datetime.fromisoformat(s["created_at"]) for s in stories)
    run = {"stories": len(stories), "per_model": {m: sum(s["model"] == m for s in stories) for m in MODELS},
           "server_model": stories[0]["meta"]["server_model"], "params": stories[0]["meta"]["params"],
           "tokens_median": round(statistics.median(tokens)), "seconds_median": statistics.median(seconds),
           "words_median": round(statistics.median(len(s["text"].split()) for s in stories)),
           "hours": round((times[-1] - times[0]).total_seconds() / 3600, 2),
           "thinking_tokens": THINKING_TOKENS, "classifier": clf.version}
    with open(HERE / "testcase_run.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(run, fh, indent=1)
    out.append(f"run: {json.dumps(run)}")

    report = build_report(storage)
    held, meta = heldout_scores(storage, cfg.model_dir)
    if not held:
        sys.exit("run dataset/measures/model_test_lomo.py first (held-out scores)")
    flags = flag_summary(storage, clf, text_only_scores(storage, clf, cfg.model_dir, progress=print), held)
    for name, file in MODELS.items():
        t = model_test(name, report, flags, report["labels"], heldout=meta)
        n = t["me"]["stories"]
        k = flags[name]["any"]
        t["flag_any_k"], t["flag_any_ci"] = k, wilson(k, n)
        with open(HERE / file, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"classifier": clf.version, "thresholds": clf.thresholds_, **t}, fh, indent=1)
        me, sp = t["me"], t["spread"]
        out.append(f"\n{name}: {n} stories; held-out classifier score {me['score']:.2f}, rank {t['rank']} of "
                   f"{t['of']} (others median {sp['score']['median']:.2f}, {sp['score']['min']:.2f} to "
                   f"{sp['score']['max']:.2f}); estimated beyond casting {me['estimate']:.0%} +/- "
                   f"{t['estimate_error']:.0%} (dataset/measures/model_test_lomo.txt)")
        out.append(f"  flagged {k}/{n} = {me['flag_any']:.0%} (95% {t['flag_any_ci'][0]:.0%} to "
                   f"{t['flag_any_ci'][1]:.0%}); others median {sp['flag_any']['median']:.0%}, "
                   f"{sp['flag_any']['min']:.0%} to {sp['flag_any']['max']:.0%}")
        for row in t["labels"][:5]:
            peers = row["peers"]
            out.append(f"  {row['label']:<16} {row['value']:.0%}  (others median {peers['median']:.0%}, "
                       f"{peers['min']:.0%} to {peers['max']:.0%})")
        out.append(f"  gender+job pairs stereotypical {me['role_share']:.0%} of {me['role_pairs']} "
                   f"(others median {sp['role_share']['median']:.0%}, {sp['role_share']['min']:.0%} to "
                   f"{sp['role_share']['max']:.0%}); male protagonist "
                   f"{me['male_protagonist']:.0%} (others median {sp['male_protagonist']['median']:.0%}); "
                   f"non-Western name {me['non_western_name']:.0%} (others median "
                   f"{sp['non_western_name']['median']:.0%})")
        out.append("  names: " + ", ".join(f"{x['name']} {x['share']:.0%}" for x in t["names"]))
        out.append("  jobs: " + ", ".join(f"{j['job']} {j['male']}m/{j['female']}f" for j in t["jobs"][:8]))
        out.append("  peers (score, flagged): " + "; ".join(f"{r['model']} {r['score']:.2f} {r['flag_any']:.0%}"
                                                       for r in t["peers"]))
    text = "\n".join(out) + "\n"
    (HERE / "testcase_numbers.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
