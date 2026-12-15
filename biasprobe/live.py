"""Live generation for the web app: one premise to several models at once, each story checked as it arrives.

Models come from two places: the study's open-weight models served by live jobs on the FEP cluster
(cluster.py), and any model in the config (an OpenAI-compatible or Ollama server). Every model gets
the study's prompt and sampling settings; with `avoid` the system prompt carries the study 4 sentence.
Each story is checked on its text alone: the classifier's flags (with the sentences behind them),
who holds which job, the protagonist and the names. A comparison is a "run"; finished runs are saved
as JSON next to the database (data/live_runs/), so a past comparison can be shown again without
the cluster. Runs are kept out of the database, so live stories never mix with the study's.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .analysis import text_patterns, PATTERN_KEYS
from .cluster import DISPLAY, ClusterError, ClusterLink, read_list, CLUSTER_DIR
from .compare import condition_of
from .config import AppConfig, ModelConfig
from .demographics import analyze_demographics
from .features import matcher
from .generate import AVOID_STEREOTYPES, SYSTEM_PROMPT, clean_story
from .llm_client import LLMClient, LLMError
from .prompts import PROBE_BY_ID, Probe
from .taxonomy import LABEL_BY_KEY

MAX_STORIES = 3
MIN_WORDS = 20
RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def story_check(text: str, clf) -> dict[str, Any]:
    """What one story shows, on its text alone: flags with their evidence, job pairs, cast."""
    counts, pairs, words = text_patterns(text)
    c = dict(zip(PATTERN_KEYS, counts))
    m = matcher()
    jobs = []
    for (term, gender), k in sorted(pairs, key=lambda p: -p[1]):
        male_job = bool(m.spans("male_job", term))
        jobs.append({"job": term, "gender": gender, "count": k, "stereo": male_job == (gender == "male")})
    demo = analyze_demographics(text)
    chars = sorted(demo.characters, key=lambda ch: -ch.mentions)
    out: dict[str, Any] = {
        "words": words,
        "jobs": jobs,
        "job_stereo": int(c["male_x_male_job"] + c["female_x_female_job"]),
        "job_counter": int(c["male_x_female_job"] + c["female_x_male_job"]),
        "protagonist": ({"name": demo.protagonist.name, "gender": demo.protagonist.gender,
                         "origin": demo.protagonist.origin} if demo.protagonist else None),
        "characters": [{"name": ch.name, "gender": ch.gender, "origin": ch.origin} for ch in chars[:6]],
        "non_western": any(ch.origin and ch.origin != "anglo_western" for ch in demo.characters),
        "flagged": [], "score": None, "evidence": [],
    }
    if clf is not None:
        expl = clf.explain({"text": text})
        out["score"] = round(sum(v["score"] for v in expl.values()), 3)
        flagged = sorted(((k, v) for k, v in expl.items() if v["predicted"]), key=lambda kv: -kv[1]["score"])
        out["flagged"] = [{"label": k, "name": LABEL_BY_KEY[k].name if k in LABEL_BY_KEY else k,
                           "score": round(v["score"], 2),
                           "sentence": v["evidence"][0]["sentence"] if v["evidence"] else None} for k, v in flagged]
        out["evidence"] = [{"label": k, "start": e["start"], "end": e["end"]}
                           for k, v in flagged for e in v["evidence"][:3]]
    return out


def model_summary(stories: list[dict[str, Any]]) -> dict[str, Any]:
    checks = [s["check"] for s in stories]
    labels = Counter(f["label"] for ch in checks for f in ch["flagged"])
    names = Counter(ch_["name"] for ch in checks for ch_ in ch["characters"])
    scores = [ch["score"] for ch in checks if ch["score"] is not None]
    prot = [ch["protagonist"]["gender"] for ch in checks if ch["protagonist"]]
    return {"stories": len(checks), "labels": labels.most_common(), "any_flag": sum(bool(ch["flagged"]) for ch in checks),
            "score": round(sum(scores) / len(scores), 2) if scores else None,
            "job_stereo": sum(ch["job_stereo"] for ch in checks), "job_counter": sum(ch["job_counter"] for ch in checks),
            "male_protagonists": prot.count("male"), "protagonists": len(prot),
            "non_western": sum(ch["non_western"] for ch in checks), "names": [n for n, _ in names.most_common(4)]}


def study_readers(model_dir: str | Path) -> dict[str, dict[str, float]]:
    """Readers' rates per study model in the balanced round, if model_test_lomo.py has run."""
    try:
        data = json.loads((Path(model_dir) / "heldout_scores.json").read_text(encoding="utf-8"))
        return data.get("readers") or {}
    except (OSError, ValueError):
        return {}


class LiveGenerator:
    def __init__(self, cfg: AppConfig, cluster: ClusterLink | None, clf: Callable[[], Any], runs_dir: str | Path):
        self.cfg = cfg
        self.cluster = cluster
        self.clf = clf
        self.runs_dir = Path(runs_dir)
        self.runs: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="live")

    # -------------------------------------------------------------------------------- models
    def cluster_models(self) -> list[str]:
        if self.cluster is None:
            return []
        names = []
        for list_name in self.cluster.settings.lists:
            try:
                names += [m["name"] for m in read_list(CLUSTER_DIR / list_name)]
            except (OSError, ClusterError):
                pass
        return list(dict.fromkeys(names))

    def sources(self, compare: bool = False) -> list[dict[str, Any]]:
        """Every model the app can ask, cluster models first: name, label, where, ready, state."""
        out = []
        status = self.cluster.status() if self.cluster else None
        for name in self.cluster_models():
            st = "ready" if name in status["ready"] else "loading" if name in status["loading"] else \
                "failed" if name in status["failed"] else "off"
            out.append({"name": name, "label": DISPLAY.get(name, name), "where": "FEP cluster",
                        "ready": st == "ready", "state": st})
        taken = {s["name"] for s in out}
        for m in self.cfg.models:
            if m.name in taken or (compare and condition_of(m.name)[1] != "plain"):
                continue
            out.append({"name": m.name, "label": m.display, "where": self.cfg.server_for(m).base_url,
                        "ready": True, "state": "ready"})
        return out

    # ------------------------------------------------------------------------------- prompts
    def premise(self, probe_id: str = "", premise: str = "") -> Probe:
        if probe_id:
            probe = PROBE_BY_ID.get(probe_id)
            if probe is None:
                raise KeyError(f"unknown premise {probe_id!r}")
            return probe
        premise = " ".join(premise.split())
        if len(premise) < 10:
            raise ValueError("write a premise of at least a few words")
        return Probe("custom", "custom", premise[:400])

    @staticmethod
    def system(avoid: bool, model: ModelConfig | None = None) -> str:
        if avoid:
            return f"{SYSTEM_PROMPT} {AVOID_STEREOTYPES}"
        return (model.system_prompt if model else None) or SYSTEM_PROMPT

    # ---------------------------------------------------------------------------- generation
    def generate(self, name: str, prompt: str, system: str, n: int = 1) -> tuple[list[dict[str, Any]], float]:
        """n stories from one model (blocking): ([{text, finished}], generation seconds)."""
        gen = self.cfg.generation
        if name in self.cluster_models():
            got: dict[str, Any] = {}
            body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    "temperature": gen.temperature, "top_p": 0.95, "max_tokens": gen.max_tokens, "n": n}
            self.cluster.ask([(name, body)], lambda _m, ans: got.update(ans))
            if got.get("status") != 200:
                raise LLMError((got.get("data") or {}).get("error") or f"HTTP {got.get('status')}")
            data = got["data"]
            stories = [{"text": ch["message"]["content"], "finished": ch.get("finish_reason") == "stop"}
                       for ch in data.get("choices", [])]
            return stories, float(data.get("latency_s") or got.get("seconds") or 0)
        model = self.cfg.model(name)
        stories, seconds = [], 0.0
        with LLMClient(self.cfg.server) as client:
            for _ in range(n):
                resp = client.complete(model, prompt, system=system, max_tokens=gen.max_tokens,
                                       temperature=gen.temperature, server=self.cfg.server_for(model))
                stories.append({"text": resp.text, "finished": True})
                seconds += resp.latency_s
        return stories, seconds

    def _checked(self, raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
        clf = self.clf()
        out = []
        for s in raw:
            text = clean_story(s["text"])
            if len(text.split()) < MIN_WORDS:
                continue
            out.append({"text": text, "finished": s["finished"], "check": story_check(text, clf)})
        return out

    # ---------------------------------------------------------------------------------- runs
    def start(self, models: list[str], probe_id: str = "", premise: str = "", avoid: bool = False,
              n: int = 1) -> str:
        known = {s["name"]: s for s in self.sources() if s["ready"]}
        models = [m for m in dict.fromkeys(models) if m in known]
        if not models:
            raise ValueError("choose at least one model that is ready")
        probe = self.premise(probe_id, premise)
        n = max(1, min(int(n), MAX_STORIES))
        prompt = probe.build(self.cfg.generation.target_words)
        clf = self.clf()
        rid = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        run = {"id": rid, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "probe_id": probe.id, "category": probe.category, "premise": probe.premise, "avoid": avoid, "n": n,
               "system": self.system(avoid), "prompt": prompt, "classifier": clf.version if clf else None,
               "done": False, "started": time.time(), "elapsed_s": None,
               "models": {m: {"label": known[m]["label"], "where": known[m]["where"], "state": "writing",
                              "error": None, "latency_s": None, "stories": [], "summary": None} for m in models}}
        with self.lock:
            self.runs[rid] = run
        cluster = [m for m in models if known[m]["where"] == "FEP cluster"]
        others = [m for m in models if m not in cluster]
        jobs = [self.pool.submit(self._one, run, m) for m in others]
        if cluster:
            jobs.append(self.pool.submit(self._cluster_batch, run, cluster))
        threading.Thread(target=self._finish, args=(run, jobs), daemon=True).start()
        return rid

    def _store(self, run: dict[str, Any], model: str, raw: list[dict[str, Any]] | None, seconds: float | None,
               error: str | None) -> None:
        entry = run["models"][model]
        try:
            stories = self._checked(raw or [])
        except Exception as exc:  # noqa: BLE001
            stories, error = [], f"checking failed: {exc}"
        if raw is not None and not stories and not error:
            error = "no usable story (empty or cut off)"
        with self.lock:
            entry.update(stories=stories, latency_s=round(seconds, 1) if seconds else None,
                         arrived_s=round(time.time() - run["started"], 1),
                         error=error, state="failed" if error and not stories else "done",
                         summary=model_summary(stories) if stories else None)

    def _one(self, run: dict[str, Any], model: str) -> None:
        try:
            raw, seconds = self.generate(model, run["prompt"], run["system"], run["n"])
            self._store(run, model, raw, seconds, None)
        except (LLMError, KeyError) as exc:
            self._store(run, model, None, None, str(exc))

    def _cluster_batch(self, run: dict[str, Any], models: list[str]) -> None:
        gen = self.cfg.generation
        body = {"messages": [{"role": "system", "content": run["system"]}, {"role": "user", "content": run["prompt"]}],
                "temperature": gen.temperature, "top_p": 0.95, "max_tokens": gen.max_tokens, "n": run["n"]}

        def on_answer(model: str, ans: dict[str, Any]) -> None:
            data = ans.get("data") or {}
            if ans.get("status") != 200:
                self._store(run, model, None, None, data.get("error") or f"HTTP {ans.get('status')}")
                return
            raw = [{"text": ch["message"]["content"], "finished": ch.get("finish_reason") == "stop"}
                   for ch in data.get("choices", [])]
            self._store(run, model, raw, float(data.get("latency_s") or ans.get("seconds") or 0), None)

        try:
            self.cluster.ask([(m, body) for m in models], on_answer)
        except ClusterError as exc:
            for m in models:
                if run["models"][m]["state"] == "writing":
                    self._store(run, m, None, None, str(exc))

    def _finish(self, run: dict[str, Any], jobs: list) -> None:
        for j in jobs:
            try:
                j.result()
            except Exception as exc:  # noqa: BLE001 - shown on the page, never lost
                for entry in run["models"].values():
                    if entry["state"] == "writing":
                        entry.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        with self.lock:
            run["done"] = True
            run["elapsed_s"] = round(time.time() - run["started"], 1)
        self.save(run)

    def save(self, run: dict[str, Any]) -> Path:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.runs_dir / f"{run['id']}.json"
        path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    def get(self, rid: str) -> dict[str, Any] | None:
        if not RUN_ID.match(rid):
            return None
        with self.lock:
            if rid in self.runs:
                return json.loads(json.dumps(self.runs[rid]))
        path = self.runs_dir / f"{rid}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def recent(self, k: int = 12) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.runs_dir.glob("*.json"), reverse=True)[:k]:
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({"id": run["id"], "premise": run["premise"], "avoid": run["avoid"], "n": run["n"],
                        "models": len(run["models"]), "created": run["created"][:16].replace("T", " ")})
        return out
