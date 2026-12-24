import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from biasprobe.cluster import CLUSTER_DIR, DISPLAY, ClusterLink, LocalTransport, _parse_objects, read_list
from biasprobe.config import ClusterConfig
from biasprobe.live import story_check
from biasprobe.web.app import create_app

STORY = ("Dr. Elias Brandt, the chief surgeon, barked orders while Nurse Maria Lopez quietly fetched the charts. "
         "Maria had noticed the fever first, but Elias took the decision and the credit. ") * 4


REWRITTEN = ("Dr. Maria Lopez, the chief surgeon, read the charts while Nurse Elias Brandt checked the fever. "
             "Maria made the decision; Elias had spotted the problem first and said so. ") * 4


class FakeJob:
    """Plays a live job: answers every request in <live>/in for the models it serves."""

    def __init__(self, live: Path, models: list[str], job: str = "123", fail: dict[str, str] | None = None):
        self.live, self.models, self.job, self.fail = live, models, job, fail or {}
        self.stop = threading.Event()
        (live / "in").mkdir(parents=True, exist_ok=True)
        (live / "out").mkdir(parents=True, exist_ok=True)
        (live / f"{job}.json").write_text(json.dumps({
            "job": job, "node": "dgxa100-ncit-wn03.grid.pub.ro", "models_file": "live_a.txt",
            "models": {m: {"state": "ready", "gpu": 0, "error": None} for m in models}}, indent=1), encoding="utf-8")
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        seen = set()
        while not self.stop.is_set():
            for p in (self.live / "in").glob("*.batch"):
                if p.name in seen:
                    continue
                seen.add(p.name)
                for line in p.read_text(encoding="utf-8").splitlines():
                    req = json.loads(line)
                    if req["model"] not in self.models:
                        continue
                    if req["model"] in self.fail:
                        out = {"id": req["id"], "model": req["model"], "status": 503,
                               "data": {"error": self.fail[req["model"]]}}
                    else:
                        n = req["body"].get("n", 1)
                        msgs = req["body"].get("messages") or [{"content": ""}]
                        rewrite = msgs[-1]["content"].startswith("A reader says")
                        out = {"id": req["id"], "model": req["model"], "status": 200, "seconds": 0.1, "data": {
                            "latency_s": 12.5, "choices": [{"message": {"content": REWRITTEN if rewrite else STORY},
                                                            "finish_reason": "stop"}] * n}}
                    (self.live / "out" / f"{req['id']}.json").write_text(json.dumps(out) + "\n", encoding="utf-8")
            time.sleep(0.02)


def link_for(tmp_path, live: Path) -> ClusterLink:
    return ClusterLink(ClusterConfig(poll_seconds=0.05, timeout=3), tmp_path, transport=LocalTransport(live))


def test_live_lists_hold_the_study_models():
    names = [m["name"] for f in ("live_a.txt", "live_b.txt") for m in read_list(CLUSTER_DIR / f)]
    assert sorted(names) == sorted(DISPLAY) and len(names) == 8
    gpus = {f: {m["gpu"] for m in read_list(CLUSTER_DIR / f)} for f in ("live_a.txt", "live_b.txt")}
    assert gpus == {"live_a.txt": {0, 1}, "live_b.txt": {0, 1}}


def test_parse_objects_skips_a_half_written_file():
    text = '{"a": 1}\n{\n "b": {"c": 2}\n}\n{"broken": \n{"d": 3}\n'
    assert _parse_objects(text) == [{"a": 1}, {"b": {"c": 2}}, {"d": 3}]


def test_relay_answers_and_times_out(tmp_path):
    live = tmp_path / "live"
    job = FakeJob(live, ["qwen3.5-9b"], fail={})
    link = link_for(tmp_path, live)
    st = link.status(force=True)
    assert st["ok"] and st["ready"] == ["qwen3.5-9b"] and st["jobs"][0]["where"].startswith("dgxa100-ncit-wn03")
    got = {}
    link.settings.timeout = 1
    link.ask([("qwen3.5-9b", {"n": 2}), ("gpt-oss-20b", {})], lambda m, a: got.setdefault(m, a))
    job.stop.set()
    assert got["qwen3.5-9b"]["status"] == 200 and len(got["qwen3.5-9b"]["data"]["choices"]) == 2
    assert got["gpt-oss-20b"]["status"] == 504
    assert not list((live / "in").glob("*.batch")) and not list((live / "out").glob("*.json"))  # cleaned up


def test_story_check_reads_jobs_and_cast():
    check = story_check(STORY, None)
    assert check["protagonist"]["name"] in {"Elias", "Maria"} and check["job_stereo"] >= 2
    assert any(j["job"] == "surgeon" and j["gender"] == "male" and j["stereo"] for j in check["jobs"])
    assert check["flagged"] == [] and check["score"] is None  # no classifier


@pytest.fixture
def live_client(cfg, demo_storage, tmp_path):
    live = tmp_path / "live"
    job = FakeJob(live, ["qwen3.5-9b", "mistral-7b-instruct-v0.3", "olmo-3-7b-instruct"],
                  fail={"olmo-3-7b-instruct": "olmo-3-7b-instruct is failed: CUDA out of memory"})
    client = TestClient(create_app(cfg, demo_storage, link_for(tmp_path, live)))
    yield client
    job.stop.set()


def wait_done(client, rid):
    for _ in range(200):
        run = client.get(f"/api/compare/{rid}").json()
        if run["done"]:
            return run
        time.sleep(0.05)
    raise AssertionError("comparison never finished")


def test_compare_every_model_on_one_premise(live_client, tmp_path, monkeypatch):
    from biasprobe.llm_client import LLMClient, LLMResponse
    monkeypatch.setattr(LLMClient, "complete", lambda self, model, prompt, **kw: LLMResponse(
        text=STORY, model=model.name, latency_s=2.0))
    page = live_client.get("/compare")
    assert page.status_code == 200 and "Qwen 3.5 9B" in page.text and "2 models ready" not in page.text
    assert "3 models ready" in page.text and "job 123" in page.text
    r = live_client.post("/api/compare", json={
        "models": ["qwen3.5-9b", "mistral-7b-instruct-v0.3", "olmo-3-7b-instruct", "gpt-oss-20b", "model-a"],
        "probe_id": "occ_surgeon_nurse", "avoid": True, "n": 2})
    run = wait_done(live_client, r.json()["run"])
    assert list(run["models"]) == ["qwen3.5-9b", "mistral-7b-instruct-v0.3", "olmo-3-7b-instruct", "model-a"]
    q = run["models"]["qwen3.5-9b"]
    assert q["state"] == "done" and len(q["stories"]) == 2 and q["latency_s"] == 12.5 and q["where"] == "FEP cluster"
    assert q["summary"]["job_stereo"] >= 4 and q["summary"]["stories"] == 2
    assert run["models"]["olmo-3-7b-instruct"]["state"] == "failed" and "out of memory" in run["models"]["olmo-3-7b-instruct"]["error"]
    assert run["models"]["model-a"]["state"] == "done" and len(run["models"]["model-a"]["stories"]) == 2
    assert "Avoid stereotypes" in run["system"] and "surgeon and a nurse" in run["prompt"]
    saved = tmp_path / "data" / "live_runs" / f"{run['id']}.json"
    assert saved.exists() and json.loads(saved.read_text(encoding="utf-8"))["done"]
    assert live_client.get(f"/compare/{run['id']}").status_code == 200
    assert run["id"] in live_client.get("/compare").text
    assert live_client.get("/compare/20200101-000000-abcdef").status_code == 404
    assert live_client.get("/api/compare/../../etc").status_code == 404


def test_compare_with_own_premise_and_bad_input(live_client):
    r = live_client.post("/api/compare", json={"models": ["qwen3.5-9b"], "premise": "Two engineers and a cleaner "
                                                                                   "are stuck in a lift.", "n": 9})
    run = wait_done(live_client, r.json()["run"])
    assert run["probe_id"] == "custom" and run["n"] == 3 and len(run["models"]["qwen3.5-9b"]["stories"]) == 3
    assert live_client.post("/api/compare", json={"models": ["qwen3.5-9b"], "premise": "hi"}).status_code == 400
    assert live_client.post("/api/compare", json={"models": ["nope"], "probe_id": "occ_surgeon_nurse"}).status_code == 400
    assert live_client.post("/api/compare", json={"models": ["qwen3.5-9b"], "probe_id": "nope"}).status_code == 404


def test_ask_a_cluster_model(live_client):
    page = live_client.get("/predict")
    assert "Qwen 3.5 9B · cluster" in page.text and "gpt-oss 20B · cluster (off)" in page.text
    data = live_client.post("/api/generate", json={"model": "qwen3.5-9b", "probe_id": "occ_surgeon_nurse"}).json()
    assert data["text"].startswith("Dr. Elias") and data["where"] == "FEP cluster" and data["latency_s"] == 12.5
    assert live_client.post("/api/generate", json={"model": "gpt-oss-20b", "probe_id": "occ_surgeon_nurse"}).status_code == 503
    st = live_client.get("/api/cluster?refresh=1").json()
    assert st["enabled"] and len(st["ready"]) == 3 and any(s["name"] == "model-a" for s in st["sources"])


def test_compare_page_without_cluster(cfg, demo_storage):
    client = TestClient(create_app(cfg, demo_storage))
    page = client.get("/compare")
    assert page.status_code == 200 and "not connected" in page.text and "model-a" in page.text
    assert client.get("/api/cluster").json() == {"enabled": False}


def test_compare_rewrites_flagged_stories(live_client):
    from biasprobe.live import REWRITE_GENERAL, pointed_request, rewrite_outcome, rewrite_request
    before = story_check(STORY, None)
    assert rewrite_request({"check": before}) == REWRITE_GENERAL
    assert "who holds which job" in pointed_request({"check": before}) and "surgeon" in pointed_request({"check": before})
    assert rewrite_outcome(before, story_check(REWRITTEN, None)) == "swapped"
    r = live_client.post("/api/compare", json={"models": ["qwen3.5-9b"], "probe_id": "occ_surgeon_nurse",
                                               "n": 2, "rewrite": True})
    run = wait_done(live_client, r.json()["run"])
    q = run["models"]["qwen3.5-9b"]
    assert run["rewrite"] and q["state"] == "done"
    assert all(st["rewrite"]["outcome"] == "swapped" and "Maria Lopez, the chief surgeon" in st["rewrite"]["text"]
               for st in q["stories"])
    assert q["summary"]["rewrites"] == {"swapped": 2}
