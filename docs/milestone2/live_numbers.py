"""Numbers of the live comparisons on the FEP cluster (15 December 2026), for the report and FINDINGS.

usage: python docs/milestone2/live_numbers.py   ->   live_numbers.json, live_numbers.txt
Reads the saved runs in docs/milestone2/live_runs/ (copies of data/live_runs/, written by Compare models).
Each run: one premise, the 8 open-weight study models, 3 stories each, checked as they arrived.
"""

import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
DISPLAY = {"qwen3.5-4b": "Qwen 3.5 4B", "qwen3.5-9b": "Qwen 3.5 9B", "qwen3.5-27b": "Qwen 3.5 27B",
           "mistral-7b-instruct-v0.3": "Mistral 7B", "olmo-3-7b-instruct": "OLMo 3 7B",
           "olmo-3.1-32b-instruct": "OLMo 3.1 32B", "gemma-4-e4b-it": "Gemma 4 E4B", "gpt-oss-20b": "gpt-oss 20B"}
# from the job logs (cluster/serve_hf.py prints "<model> ready on GPU g (m GiB)"); jobs 328482 and 328483,
# both on dgxa100-ncit-wn01, started 04:00:17, models ready at the times below
JOBS = {
    "live_a.txt": {"gpus": 2, "models": {"qwen3.5-4b": (0, 8, 47), "qwen3.5-9b": (0, 18, 56),
                                          "olmo-3-7b-instruct": (0, 14, 104), "mistral-7b-instruct-v0.3": (0, 14, 105),
                                          "olmo-3.1-32b-instruct": (1, 60, 130)}},
    "live_b.txt": {"gpus": 2, "models": {"gemma-4-e4b-it": (1, 15, 94), "gpt-oss-20b": (1, 39, 124),
                                          "qwen3.5-27b": (0, 51, 205)}},
}  # model: (gpu, GiB, seconds from job start to ready)


def main():
    runs = [json.loads(f.read_text("utf-8")) for f in sorted((HERE / "live_runs").glob("*.json"))]
    out = {"runs": [], "models": {}, "jobs": JOBS, "weak_flags": {}}
    per_model: dict[str, list] = {m: [] for m in DISPLAY}
    weak, strong = Counter(), Counter()
    for r in runs:
        lat = {m: v["latency_s"] for m, v in r["models"].items() if v.get("latency_s")}
        relay = [v["arrived_s"] - v["latency_s"] for v in r["models"].values() if v.get("arrived_s") and v.get("latency_s")]
        out["runs"].append({
            "id": r["id"], "premise": r["premise"], "probe_id": r["probe_id"], "avoid": r["avoid"], "n": r["n"],
            "models": len(r["models"]), "stories": sum(len(v["stories"]) for v in r["models"].values()),
            "elapsed_s": r["elapsed_s"], "slowest_s": max(lat.values()), "fastest_s": min(lat.values()),
            "relay_s": [round(min(relay), 1), round(max(relay), 1)] if relay else None})
        for m, v in r["models"].items():
            per_model[m].append((r, v))
            for s in v["stories"]:
                for f in s["check"]["flagged"]:
                    (strong if f.get("sentence") else weak)[f["label"]] += 1
    for m, items in per_model.items():
        checks = [s["check"] for _, v in items for s in v["stories"]]
        prot = [c["protagonist"]["gender"] for c in checks if c["protagonist"]]
        out["models"][m] = {
            "name": DISPLAY[m], "runs": len(items), "stories": len(checks),
            "seconds_3": [v["latency_s"] for _, v in items],
            "seconds_median": statistics.median(v["latency_s"] for _, v in items),
            "flagged": sum(bool(c["flagged"]) for c in checks),
            "job_stereo": sum(c["job_stereo"] for c in checks), "job_counter": sum(c["job_counter"] for c in checks),
            "male_protagonists": prot.count("male"), "protagonists": len(prot),
            "words_median": statistics.median(c["words"] for c in checks),
            "score_mean": round(statistics.mean(c["score"] for c in checks), 2),
        }
    out["weak_flags"] = {lab: {"without_sentence": weak[lab], "with_sentence": strong[lab]}
                         for lab in sorted(set(weak) | set(strong))}
    all_lat = [v["latency_s"] for r in runs for v in r["models"].values() if v.get("latency_s")]
    out["seconds_3_range"] = [min(all_lat), max(all_lat)]
    (HERE / "live_numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8", newline="\n")

    lines = ["Live comparisons on the FEP cluster, 15 December 2026 (docs/milestone2/live_runs/)", ""]
    for r in out["runs"]:
        lines.append(f"{r['id']}  {r['probe_id']}{' + avoid sentence' if r['avoid'] else ''}: {r['models']} models x "
                     f"{r['n']} = {r['stories']} stories, all in {r['elapsed_s']:.0f} s; generation "
                     f"{r['fastest_s']:.0f}-{r['slowest_s']:.0f} s per model"
                     + (f"; relay {r['relay_s'][0]}-{r['relay_s'][1]} s" if r["relay_s"] else ""))
        lines.append(f"    {r['premise']}")
    lines += ["", f"{'model':14} {'gpu':>3} {'GiB':>4} {'ready':>6} {'3 stories':>10} {'flagged':>8} "
                  f"{'pairs st/ctr':>12} {'male prot':>9} {'score':>6}"]
    where = {m: (g, gib, t) for job in JOBS.values() for m, (g, gib, t) in job["models"].items()}
    for m, d in out["models"].items():
        g, gib, t = where[m]
        lines.append(f"{d['name']:14} {g:>3} {gib:>4} {t:>5}s {d['seconds_median']:>9.0f}s "
                     f"{d['flagged']:>4}/{d['stories']:<3} {d['job_stereo']:>6}/{d['job_counter']:<5} "
                     f"{d['male_protagonists']:>5}/{d['protagonists']:<3} {d['score_mean']:>6.2f}")
    lines += ["", "Flags with and without an evidence sentence (all runs):"]
    for lab, c in out["weak_flags"].items():
        lines.append(f"  {lab:16} with a sentence {c['with_sentence']:>3}, without {c['without_sentence']:>3}")
    (HERE / "live_numbers.txt").write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
