"""Live models on the FEP cluster: start, watch and stop the serving jobs, and ask them for stories.

`cluster up` submits one job per model list (cluster/live_a.txt, live_b.txt: two A100s each, so the
two jobs the QOS allows can land wherever two GPUs are free). Each job runs cluster/serve_hf.py,
which loads its models once and keeps them on the GPUs until the time limit.

The GPU nodes accept no connections from outside, not even from the login node, so the app talks to
the jobs through the home folder that the login node and the GPU nodes share: it writes a batch of
requests with one ssh call, each model answers in its own file, and the app reads the answers with
one ssh call every 1.5 s. Measured on 15 December 2026: a file written from the laptop reaches the
node in 0.1-0.2 s, an answer is back on the laptop 1.4-2 s after the node writes it. Only `cat`,
`mkdir`, `mv`, `rm`, `sbatch`, `squeue` and `scancel` run on the login node.
"""

from __future__ import annotations

import json
import re
import secrets
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from .config import ClusterConfig

CLUSTER_DIR = Path(__file__).resolve().parent.parent / "cluster"
UPLOAD = ("serve_hf.py", "generate_hf.py", "serve.sbatch")
STATE_FILE = "cluster_live.json"
SAFE = re.compile(r"^[A-Za-z0-9._-]+$")

# How the comparison page names the study's open-weight models.
DISPLAY = {
    "gemma-4-e4b-it": "Gemma 4 E4B", "qwen3.5-4b": "Qwen 3.5 4B", "qwen3.5-9b": "Qwen 3.5 9B",
    "qwen3.5-27b": "Qwen 3.5 27B", "mistral-7b-instruct-v0.3": "Mistral 7B", "olmo-3-7b-instruct": "OLMo 3 7B",
    "olmo-3.1-32b-instruct": "OLMo 3.1 32B", "gpt-oss-20b": "gpt-oss 20B",
}


class ClusterError(RuntimeError):
    pass


def read_list(path: Path) -> list[dict[str, Any]]:
    """A live model list: `name checkpoint gpu [options]` per line (see cluster/live_a.txt)."""
    models = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [] if line.lstrip().startswith("#") else line.split("#", 1)[0].split()
        if parts:
            if len(parts) < 3 or not parts[2].isdigit() or not SAFE.match(parts[0]):
                raise ClusterError(f"bad line in {path.name}: {line.strip()!r}")
            models.append({"name": parts[0], "path": parts[1], "gpu": int(parts[2])})
    return models


def _banner_free(text: str) -> str:
    """ssh errors without the login node's notice (in Romanian, sent before every session)."""
    keep = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith(("*", " ")) and
            not re.search(r"utilizator|profesori|studen|alți|noiemb|Începând|IMPORTANT", ln)]
    return "\n".join(keep[-5:])


class Transport(Protocol):
    def states(self) -> list[dict[str, Any]]: ...
    def put_batch(self, name: str, text: str) -> None: ...
    def read_answers(self, ids: list[str]) -> dict[str, dict[str, Any]]: ...
    def remove(self, batch: str, ids: list[str]) -> None: ...


def _parse_objects(text: str) -> list[dict[str, Any]]:
    """Consecutive JSON objects, as `cat a.json b.json` prints them."""
    dec, out, i = json.JSONDecoder(), [], 0
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            return out
        try:
            obj, i = dec.raw_decode(text, i)
        except ValueError:  # a file being rewritten; the next poll reads it whole
            nxt = text.find("\n{", i)
            if nxt < 0:
                return out
            i = nxt + 1
            continue
        if isinstance(obj, dict):
            out.append(obj)


class SSHTransport:
    """The cluster through `ssh HOST` (passwordless, as in CLUSTER_HOWTO.md)."""

    def __init__(self, host: str = "fep", remote_dir: str = "biasprobe"):
        if not SAFE.match(host) or not re.match(r"^[A-Za-z0-9._/~-]+$", remote_dir):
            raise ClusterError("cluster host and folder may hold only letters, digits, . _ - /")
        self.host, self.remote_dir = host, remote_dir.rstrip("/")
        self.live = f"{self.remote_dir}/live"

    def run(self, cmd: str, input: str | None = None, timeout: float = 60) -> str:
        try:
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.host, cmd],
                               input=input, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        except FileNotFoundError as exc:
            raise ClusterError("ssh is not installed or not on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise ClusterError(f"ssh {self.host} did not answer within {timeout:.0f} s") from exc
        if r.returncode != 0:
            raise ClusterError(f"ssh {self.host}: {_banner_free(r.stderr) or f'exit code {r.returncode}'}")
        return r.stdout

    def upload(self, files: list[Path]) -> None:
        self.run(f"mkdir -p {self.remote_dir}/logs")
        r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *map(str, files), f"{self.host}:{self.remote_dir}/"],
                           capture_output=True, text=True, encoding="utf-8", timeout=120)
        if r.returncode != 0:
            raise ClusterError(f"scp to {self.host}: {_banner_free(r.stderr) or r.returncode}")

    def states(self) -> list[dict[str, Any]]:
        return _parse_objects(self.run(f"cat {self.live}/*.json 2>/dev/null; true"))

    def put_batch(self, name: str, text: str) -> None:
        self.run(f"mkdir -p {self.live}/in && cat > {self.live}/in/{name}.tmp && "
                 f"mv {self.live}/in/{name}.tmp {self.live}/in/{name}.batch", input=text)

    def read_answers(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        files = " ".join(f"{i}.json" for i in ids)
        # short: a poll that stalls (the login node sometimes does, for half a minute) is dropped, the next retries
        out = self.run(f"cd {self.live}/out 2>/dev/null && cat {files} 2>/dev/null; true", timeout=12)
        return {a["id"]: a for a in _parse_objects(out) if a.get("id") in ids}

    def remove(self, batch: str, ids: list[str]) -> None:
        self.run(f"cd {self.live} && rm -f in/{batch}.batch " + " ".join(f"out/{i}.json" for i in ids))

    def squeue(self, jobs: list[str]) -> dict[str, dict[str, str]]:
        if not jobs:
            return {}
        out = self.run(f"squeue -h -j {','.join(jobs)} -o '%i|%T|%L|%R' 2>/dev/null; true")
        rows = {}
        for line in out.splitlines():
            parts = line.strip().split("|")
            if len(parts) == 4:
                rows[parts[0]] = {"slurm": parts[1].lower(), "time_left": parts[2], "where": parts[3]}
        return rows

    def sbatch(self, args: list[str]) -> str:
        out = self.run(f"cd {self.remote_dir} && sbatch --parsable {' '.join(args)} serve.sbatch").strip()
        job = out.split(";")[0].splitlines()[-1] if out else ""
        if not job.isdigit():
            raise ClusterError(f"sbatch gave no job id: {out[:200]}")
        return job

    def scancel(self, jobs: list[str]) -> None:
        if jobs:
            self.run(f"scancel {' '.join(jobs)}")


class LocalTransport:
    """A live folder on this machine: for tests, and for `serve_hf.py --fake --live-dir DIR`."""

    def __init__(self, live_dir: str | Path):
        self.live = Path(live_dir)

    def states(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.live.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        return out

    def put_batch(self, name: str, text: str) -> None:
        (self.live / "in").mkdir(parents=True, exist_ok=True)
        tmp = self.live / "in" / f"{name}.tmp"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.live / "in" / f"{name}.batch")

    def read_answers(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        found = {}
        for i in ids:
            p = self.live / "out" / f"{i}.json"
            try:
                found[i] = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return found

    def remove(self, batch: str, ids: list[str]) -> None:
        for p in [self.live / "in" / f"{batch}.batch", *(self.live / "out" / f"{i}.json" for i in ids)]:
            p.unlink(missing_ok=True)

    def squeue(self, jobs: list[str]) -> dict[str, dict[str, str]]:
        return {}


class ClusterLink:
    """The app's view of the live jobs: which models are ready, and a way to ask them."""

    def __init__(self, settings: ClusterConfig, data_dir: Path, transport: Transport | None = None):
        self.settings = settings
        self.state_path = Path(data_dir) / STATE_FILE
        self.transport = transport or SSHTransport(settings.host, settings.remote_dir)
        self._lock = threading.Lock()
        self._status: dict[str, Any] | None = None
        self._checked = 0.0

    # -------------------------------------------------------------------------------- jobs
    def _jobs(self) -> list[dict[str, Any]]:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8")).get("jobs", [])
        except (OSError, ValueError):
            return []

    def _save_jobs(self, jobs: list[dict[str, Any]]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps({"host": self.settings.host, "jobs": jobs}, indent=1), encoding="utf-8")

    def up(self, lists: list[str] | None = None, hours: float | None = None,
           progress: Callable[[str], None] = print) -> list[str]:
        """Copy the server to the cluster and submit one job per model list."""
        if not isinstance(self.transport, SSHTransport):
            raise ClusterError("jobs can only be submitted over ssh")
        lists = lists or self.settings.lists
        hours = hours or self.settings.hours
        paths = [CLUSTER_DIR / name for name in lists]
        for p in paths:
            if not p.exists():
                raise ClusterError(f"no model list {p}")
        running = [j for j in self.status(force=True)["jobs"] if j["slurm"] in ("running", "pending")]
        if running:
            raise ClusterError(f"live jobs already submitted: {', '.join(j['job'] for j in running)} "
                               "(`cluster status`; `cluster down` to stop them)")
        self.transport.upload([CLUSTER_DIR / f for f in UPLOAD] + paths)
        minutes = max(10, int(round(hours * 60)))
        jobs = []
        for p in paths:
            gpus = max(m["gpu"] for m in read_list(p)) + 1
            args = [f"--gres=gpu:{gpus}", f"--time={minutes // 60}:{minutes % 60:02d}:00",
                    f"--export=ALL,MODELS_FILE={p.name}"]
            if self.settings.exclude:
                args.append(f"--exclude={self.settings.exclude}")
            job = self.transport.sbatch(args)
            jobs.append({"job": job, "list": p.name, "gpus": gpus, "hours": round(minutes / 60, 2),
                         "submitted": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            progress(f"submitted {p.name} as job {job} ({gpus} GPUs, {minutes} min)")
        self._save_jobs(jobs)
        self._status = None
        return [j["job"] for j in jobs]

    def down(self) -> list[str]:
        """Cancel the jobs `up` submitted (and only those)."""
        jobs = [j["job"] for j in self._jobs()]
        if jobs and isinstance(self.transport, SSHTransport):
            self.transport.scancel(jobs)
        self._save_jobs([])
        self._status = None
        return jobs

    def status(self, force: bool = False) -> dict[str, Any]:
        """Jobs (submitted here or found in the live folder) and the state of every model."""
        with self._lock:
            if not force and self._status is not None and time.time() - self._checked < 10:
                return self._status
            try:
                states = {str(s.get("job")): s for s in self.transport.states()}
                recorded = self._jobs()
                ids = list(dict.fromkeys([j["job"] for j in recorded] + list(states)))
                queue = self.transport.squeue([i for i in ids if i.isdigit()]) if hasattr(self.transport, "squeue") else {}
                jobs = []
                for i in ids:
                    s, q = states.get(i, {}), queue.get(i, {})
                    rec = next((j for j in recorded if j["job"] == i), {})
                    slurm = q.get("slurm") or ("running" if s else "ended")
                    jobs.append({"job": i, "list": s.get("models_file") or rec.get("list", ""), "slurm": slurm,
                                 "time_left": q.get("time_left", ""), "where": s.get("node") or q.get("where", ""),
                                 "models": s.get("models", {}) if slurm == "running" else {}})
                ready = sorted({m for j in jobs for m, st in j["models"].items() if st.get("state") == "ready"})
                loading = sorted({m for j in jobs for m, st in j["models"].items() if st.get("state") == "loading"})
                failed = {m: st.get("error") for j in jobs for m, st in j["models"].items() if st.get("state") == "failed"}
                self._status = {"ok": True, "error": None, "jobs": jobs, "ready": ready, "loading": loading,
                                "failed": failed, "checked": datetime.now().strftime("%H:%M:%S")}
            except ClusterError as exc:
                self._status = {"ok": False, "error": str(exc), "jobs": [], "ready": [], "loading": [], "failed": {},
                                "checked": datetime.now().strftime("%H:%M:%S")}
            self._checked = time.time()
            return self._status

    def ready(self) -> list[str]:
        return self.status()["ready"]

    # ----------------------------------------------------------------------------- requests
    def ask(self, requests: list[tuple[str, dict[str, Any]]], on_answer: Callable[[str, dict[str, Any]], None],
            timeout: float | None = None) -> None:
        """Send (model, chat-completion body) pairs as one batch; call on_answer(model, answer) for each as
        it arrives, where answer is {"status", "data", "seconds", "node"}. Models that do not answer within
        the timeout get status 504."""
        batch = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        ids: dict[str, str] = {}
        lines = []
        for model, body in requests:
            if not SAFE.match(model):
                raise ClusterError(f"bad model name {model!r}")
            rid = f"{batch}__{model}"
            ids[rid] = model
            lines.append(json.dumps({"id": rid, "model": model, "body": {**body, "model": model}}, ensure_ascii=False))
        self.transport.put_batch(batch, "\n".join(lines) + "\n")
        pending = set(ids)
        deadline = time.time() + (timeout or self.settings.timeout)
        try:
            while pending and time.time() < deadline:
                time.sleep(self.settings.poll_seconds)
                try:
                    answers = self.transport.read_answers(sorted(pending))
                except ClusterError:
                    continue  # a dropped ssh connection; try again on the next poll
                for rid, ans in answers.items():
                    pending.discard(rid)
                    on_answer(ids[rid], ans)
        finally:
            for rid in sorted(pending):
                on_answer(ids[rid], {"status": 504, "data": {
                    "error": "no answer in time: is the job serving this model running? (`cluster status`)"}})
            try:
                self.transport.remove(batch, list(ids))
            except ClusterError:
                pass
