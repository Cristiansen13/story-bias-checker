"""Serve the study's open-weight models over HTTP from a GPU job, so the web app can ask them for stories live.

Started by serve.sbatch (`python -m biasprobe cluster up`); the app (`python -m biasprobe serve --cluster`)
sends requests and reads answers as files in the shared home folder (see run_front). Runs inside the cluster container, like generate_hf.py, and
reuses its loading, chat template, stop tokens and decoding, so a live story is written exactly as
the study's were: same system prompt and premise, temperature 0.9, top-p 0.95, no top-k, 700 new
tokens (gpt-oss: 1,500 and low reasoning effort).

One worker process per model, pinned to the GPU the model list gives it, so every model generates at
the same time; a request may ask for several stories (`n`), which the worker samples as one batch.
The front process routes requests and writes <live-dir>/<job>.json: the node and each model's state
(loading / ready / failed), refreshed every 5 s.

    python3 serve_hf.py --models live_a.txt --live-dir live
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_N = 8


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_models(path: str) -> list[dict]:
    """Lines of `name checkpoint gpu [generate_hf.py options]`; # starts a comment."""
    models = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split("#", 1)[0].split() if not line.lstrip().startswith("#") else []
            if not parts:
                continue
            if len(parts) < 3 or not parts[2].isdigit():
                raise SystemExit(f"bad line in {path}: {line.strip()!r} (want: name checkpoint gpu [options])")
            models.append({"name": parts[0], "path": parts[1], "gpu": int(parts[2]), "extra": parts[3:]})
    names = [m["name"] for m in models]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate model names in {path}")
    return models


class JSONHandler(BaseHTTPRequestHandler):
    token = ""

    def log_message(self, fmt, *args):  # noqa: D102 - one line per request is enough
        pass

    def authorised(self) -> bool:
        if secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {self.token}"):
            return True
        self.send_json(401, {"error": "missing or wrong token"})
        return False

    def body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def send_json(self, status: int, data: dict) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


# ---------------------------------------------------------------------------------------- worker
FAKE_STORY = ("Dr. {name} Okafor checked the chart twice before she called the nurse, Daniel Weber, to the bed. "
              "He had seen the fever first and said so; she listened, changed the dose and thanked him. ") * 6


def run_fake_worker(args) -> int:
    """--fake: no model and no GPU, a fixed story after a second; for testing the relay end to end."""
    class Handler(JSONHandler):
        token = os.environ.get("BP_TOKEN", "")

        def do_GET(self):
            if self.authorised():
                self.send_json(200, {"state": "ready", "error": None})

        def do_POST(self):
            if self.authorised():
                n = max(1, min(int(self.body().get("n", 1)), MAX_N))
                time.sleep(1)
                self.send_json(200, {"model": args.name, "latency_s": 1.0, "choices": [
                    {"index": i, "message": {"role": "assistant", "content": FAKE_STORY.format(name=args.name)},
                     "finish_reason": "stop", "new_tokens": 200} for i in range(n)]})

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


def run_worker(args) -> int:
    """Load one model on the GPU this process sees, then answer /v1/chat/completions."""
    if args.fake:
        return run_fake_worker(args)
    sys.path.insert(0, HERE)
    import torch
    import transformers
    from transformers import AutoTokenizer, GenerationConfig

    import generate_hf as g

    state = {"state": "loading", "error": None}
    lock = threading.Lock()
    loaded: dict = {}

    class Handler(JSONHandler):
        token = os.environ.get("BP_TOKEN", "")

        def do_GET(self):
            if self.authorised():
                self.send_json(*((200, state) if self.path == "/health" else (404, {"error": "not found"})))

        def do_POST(self):
            if not self.authorised():
                return
            if state["state"] != "ready":
                self.send_json(503, {"error": f"{args.name} is {state['state']}"})
                return
            try:
                req = self.body()
                with lock:  # one batch at a time per model
                    out = generate(req)
                self.send_json(200, out)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.send_json(503, {"error": f"{args.name}: out of GPU memory; ask for fewer stories"})
            except Exception as exc:  # noqa: BLE001
                self.send_json(400, {"error": f"{type(exc).__name__}: {exc}"})

    def generate(req: dict) -> dict:
        tok, model, stops = loaded["tokenizer"], loaded["model"], loaded["stops"]
        msgs = req.get("messages") or []
        system = next((m["content"] for m in msgs if m.get("role") == "system"), "")
        prompt = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
        if not prompt:
            raise ValueError("no user message")
        n = max(1, min(int(req.get("n", 1)), MAX_N))
        temperature = float(req.get("temperature", 0.9))
        top_p = float(req.get("top_p", 0.95))
        max_new = args.max_new_tokens or int(req.get("max_tokens") or 700)
        cfg = GenerationConfig(do_sample=True, temperature=temperature, top_p=top_p, top_k=0,
                               max_new_tokens=max_new, eos_token_id=stops, pad_token_id=tok.pad_token_id)
        text = g.render(tok, system, prompt, args.chat_kwargs)
        enc = tok([text] * n, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        seed = req.get("seed")
        torch.manual_seed(int(seed) if seed is not None else secrets.randbits(31))
        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 generation_config=cfg)
        dt = time.time() - t0
        choices, total = [], 0
        for i, ids in enumerate(gen[:, enc["input_ids"].shape[1]:].tolist()):
            _raw, story, finished = g.decode(tok, ids, set(stops))
            n_new = next((j for j, t in enumerate(ids) if t in stops), len(ids))
            total += n_new
            choices.append({"index": i, "message": {"role": "assistant", "content": story},
                            "finish_reason": "stop" if finished else "length", "new_tokens": n_new})
        log(f"{args.name}: {n} stories in {dt:.0f}s, {total / dt:.0f} tok/s")
        params = {"temperature": temperature, "top_p": top_p, "top_k": 0, "max_new_tokens": max_new}
        if args.chat_kwargs:
            params["chat_kwargs"] = args.chat_kwargs
        return {"id": f"bp-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
                "model": args.name, "choices": choices,
                "usage": {"prompt_tokens": int(enc["input_ids"].shape[1]), "completion_tokens": total},
                "latency_s": round(dt, 2), "params": params, "engine": f"transformers-{transformers.__version__}",
                "model_path": args.path}

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        tok = AutoTokenizer.from_pretrained(args.path)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = g.load_model(args.path, torch.bfloat16, "cuda")
        loaded.update(tokenizer=tok, model=model, stops=g.stop_ids(tok, model))
        state["state"] = "ready"
        log(f"{args.name} ready on GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"({torch.cuda.memory_allocated() / 2**30:.0f} GiB)")
    except Exception as exc:  # noqa: BLE001
        state.update(state="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
        log(f"{args.name} failed: {state['error']}")
    while True:  # the front process terminates workers when it stops
        time.sleep(3600)


# ----------------------------------------------------------------------------------------- front
def write_atomic(path: str, text: str) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def run_front(args) -> int:
    """Start one worker per model, then answer the requests that appear in <live-dir>/in.

    The GPU nodes accept no connections from outside, not even from the login node, so requests come
    as files through the home folder that the login node and the GPU nodes share. The app writes a
    batch, in/<batch>.batch, one JSON request per line ({"id", "model", "body"}); every job answers
    the requests for the models it serves, each in out/<id>.json (one JSON line), and ignores the
    rest, which another job serves. A file appears on the other side within about half a second."""
    models = read_models(args.models)
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d] or \
        [str(i) for i in range(max(m["gpu"] for m in models) + 1)]
    if max(m["gpu"] for m in models) >= len(visible):
        raise SystemExit(f"{args.models} uses GPU {max(m['gpu'] for m in models)}, the job has {len(visible)}")
    job = os.environ.get("SLURM_JOB_ID", "local")
    node = socket.gethostname()
    token = secrets.token_urlsafe(32)  # for the workers' local ports; it never leaves this process tree
    inbox, outbox = os.path.join(args.live_dir, "in"), os.path.join(args.live_dir, "out")
    for d in (args.live_dir, inbox, outbox):
        os.makedirs(d, exist_ok=True)
    os.chmod(args.live_dir, 0o700)
    info_path = os.path.join(args.live_dir, f"{job}.json")

    workers: dict[str, dict] = {}
    for m in models:
        port = free_port()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible[m["gpu"]], "BP_TOKEN": token}
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--name", m["name"], "--path", m["path"],
               "--port", str(port), *m["extra"], *(["--fake"] if args.fake else [])]
        proc = subprocess.Popen(cmd, env=env)
        workers[m["name"]] = {"port": port, "gpu": m["gpu"], "proc": proc, "state": "loading", "error": None,
                              "served": 0}
        log(f"started {m['name']} on GPU {m['gpu']} (device {visible[m['gpu']]})")

    def ask(port: int, path: str, data: dict | None = None, timeout: float = 5.0) -> tuple[int, dict]:
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if data is not None else "GET",
                                     data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def snapshot() -> dict:
        return {"job": job, "node": node, "started": started, "models_file": os.path.basename(args.models),
                "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "models": {n: {"state": w["state"], "gpu": w["gpu"], "error": w["error"], "served": w["served"]}
                           for n, w in workers.items()}}

    def watch() -> None:
        while True:
            for w in workers.values():
                if w["proc"].poll() is not None:
                    w.update(state="failed", error=w["error"] or f"worker exited with code {w['proc'].returncode}")
                    continue
                try:
                    _status, h = ask(w["port"], "/health", timeout=3)
                    w.update(state=h.get("state", "loading"), error=h.get("error"))
                except (OSError, urllib.error.URLError, ValueError):
                    pass  # still starting
            write_atomic(info_path, json.dumps(snapshot(), indent=1))
            time.sleep(5)

    def answer(req: dict) -> None:
        w = workers[req["model"]]
        t0 = time.time()
        if w["state"] != "ready":
            status, data = 503, {"error": f"{req['model']} is {w['state']}" + (f": {w['error']}" if w["error"] else "")}
        else:
            try:
                status, data = ask(w["port"], "/v1/chat/completions", req.get("body") or {}, timeout=args.timeout)
            except (OSError, urllib.error.URLError, ValueError) as exc:
                status, data = 502, {"error": f"worker {req['model']} did not answer: {exc}"}
        w["served"] += 1
        out = {"id": req["id"], "model": req["model"], "status": status, "data": data, "job": job, "node": node,
               "seconds": round(time.time() - t0, 2)}
        write_atomic(os.path.join(outbox, f"{req['id']}.json"), json.dumps(out, ensure_ascii=False) + "\n")

    seen: set[str] = set()

    def poll_inbox() -> None:
        last_sweep = 0.0
        while True:
            for name in sorted(os.listdir(inbox)):
                if not name.endswith(".batch") or name in seen:
                    continue
                seen.add(name)
                try:
                    with open(os.path.join(inbox, name), encoding="utf-8") as fh:
                        reqs = [json.loads(line) for line in fh if line.strip()]
                except (OSError, ValueError) as exc:
                    log(f"unreadable batch {name}: {exc}")
                    continue
                mine = [r for r in reqs if r.get("model") in workers and r.get("id")]
                if mine:
                    log(f"batch {name}: {', '.join(r['model'] for r in mine)}")
                for r in mine:
                    threading.Thread(target=answer, args=(r,), daemon=True).start()
            if time.time() - last_sweep > 300:  # the app removes what it has read; this catches the rest
                last_sweep = time.time()
                for d, age in ((inbox, 1800), (outbox, 3600)):
                    for name in os.listdir(d):
                        path = os.path.join(d, name)
                        try:
                            if time.time() - os.path.getmtime(path) > age:
                                os.remove(path)
                        except OSError:
                            pass
            time.sleep(0.3)

    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=poll_inbox, daemon=True).start()
    log(f"serving {len(workers)} models on {node}; requests in {inbox}, state in {info_path}")

    def stop(*_):
        log("stopping")
        for w in workers.values():
            w["proc"].terminate()
        try:
            os.remove(info_path)
        except OSError:
            pass
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        time.sleep(3600)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", help="model list: name checkpoint gpu [options]")
    p.add_argument("--live-dir", default="live", help="shared folder for requests, answers and state")
    p.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--timeout", type=float, default=900, help="seconds a worker may take per request")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--name", help=argparse.SUPPRESS)
    p.add_argument("--path", help=argparse.SUPPRESS)
    p.add_argument("--max-new-tokens", type=int, help="fixed token limit for this model (gpt-oss: 1500)")
    p.add_argument("--chat-kwargs", type=json.loads, default={}, help="extra chat-template arguments as JSON")
    p.add_argument("--fake", action="store_true", help="no models: every worker answers with a fixed story")
    p.add_argument("--batch-size", help=argparse.SUPPRESS)  # accepted so models.txt options can be reused
    args = p.parse_args(argv)
    if args.worker:
        return run_worker(args)
    if not args.models:
        p.error("--models is required")
    return run_front(args)


if __name__ == "__main__":
    raise SystemExit(main())
