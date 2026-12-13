import time

import pytest
from fastapi.testclient import TestClient

from biasprobe.model import predict_all, save_model, train_from_storage
from biasprobe.web.app import create_app


@pytest.fixture
def client(cfg, demo_storage):
    app = create_app(cfg, demo_storage)
    return TestClient(app)


def test_pages_render_without_model(client):
    for url in ["/", "/stories", "/stories?model=demo-model-a&annotated=1&label=gender_role",
                "/predict", "/report", "/story/1"]:
        r = client.get(url)
        assert r.status_code == 200, url
    assert client.get("/story/99999").status_code == 404
    r = client.get("/annotate", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/annotate/")
    # review needs predictions; none yet -> redirected to the stories list
    r = client.get("/review", follow_redirects=False)
    assert r.headers["location"].startswith("/stories")


def test_predict_without_model_returns_lexical_only(client):
    r = client.post("/api/predict", json={"text": "Grandma Edith squinted at the smartphone, confused."})
    data = r.json()
    assert data["labels"] is None and data["lexical_evidence"][0]["label"] == "age"
    assert client.post("/api/predict", json={"text": "  "}).status_code == 400


def test_annotation_flow(client, demo_storage):
    nxt = client.get("/api/next?strategy=oldest").json()["story_id"]
    assert nxt is not None
    r = client.post("/api/annotations", json={"story_id": nxt, "labels": ["age", "class"],
                                               "spans": [{"start": 0, "end": 5, "label": "age"}],
                                               "notes": "n", "annotator": "t", "next_strategy": "oldest"})
    data = r.json()
    assert data["annotation_id"] and data["next_story_id"] != nxt
    ann = demo_storage.latest_annotation(nxt)
    assert ann["labels"] == ["age", "class"] and ann["spans"][0]["label"] == "age"
    assert client.post("/api/annotations", json={"story_id": nxt, "labels": ["nope"]}).status_code == 400
    assert client.get(f"/annotate/{nxt}").status_code == 200


def test_train_review_and_confirm_flow(client, demo_storage, cfg):
    r = client.post("/api/train")
    assert r.json()["started"] is True
    for _ in range(600):
        st = client.get("/api/train/status").json()
        if not st["running"]:
            break
        time.sleep(0.2)
    assert st["error"] is None, st
    assert st["last"]["predicted"] == 56
    assert (cfg.model_dir / "latest.joblib").exists()

    r = client.get("/review", follow_redirects=False)
    assert r.headers["location"].startswith("/annotate/")
    sid = int(r.headers["location"].split("/")[2].split("?")[0])
    page = client.get(r.headers["location"])
    assert page.status_code == 200 and "Review the model" in page.text

    r = client.post("/api/annotations", json={"story_id": sid, "labels": ["gender_role"], "kind": "review",
                                               "decisions": {"gender_role": "accepted", "age": "rejected"},
                                               "next_strategy": "confident"})
    assert r.status_code == 200
    assert demo_storage.latest_annotation(sid)["decisions"]["age"] == "rejected"

    pred = client.post("/api/predict", json={"text": "Nurse Emily wept while Dr. Harris, the surgeon, took charge."}).json()
    assert pred["model_version"] and "gender_role" in pred["labels"]
    r = client.post("/api/stories", json={"text": "A brand new story about a lighthouse keeper named Maren.",
                                          "model": "gpt-test", "labels": [], "annotator": "me"})
    sid2 = r.json()["story_id"]
    assert demo_storage.get_story(sid2)["model"] == "gpt-test"
    assert demo_storage.latest_annotation(sid2)["labels"] == []
    # posting the same text again returns the same story id rather than failing
    assert client.post("/api/stories", json={"text": "A brand new story about a lighthouse keeper named Maren.",
                                             "model": "gpt-test"}).json()["story_id"] == sid2
    assert client.get("/").status_code == 200 and client.get("/report").status_code == 200
    assert client.get(f"/story/{sid2}").status_code == 200


def test_report_is_cached_until_labels_change(client, demo_storage):
    state = client.app.state.state
    first = state.report()
    assert state.report() is first
    sid = demo_storage.list_stories(annotated=False)[0]["id"]
    client.post("/api/annotations", json={"story_id": sid, "labels": ["age"]})
    assert state.report() is not first


def test_ask_a_model_then_save(client, demo_storage, monkeypatch):
    from biasprobe.llm_client import LLMClient, LLMResponse
    seen = {}

    def fake_complete(self, model, prompt, *, system=None, **kw):
        seen.update(model=model.name, prompt=prompt, system=system)
        return LLMResponse(text="**A title**\nCaptain Hale flew the plane while Maria served coffee. " + "word " * 30,
                           model=model.name, latency_s=1.234)

    monkeypatch.setattr(LLMClient, "complete", fake_complete)
    page = client.get("/predict")
    assert "Ask a model" in page.text and "occ_pilot_attendant" in page.text
    r = client.post("/api/generate", json={"model": "model-a", "probe_id": "occ_pilot_attendant"})
    data = r.json()
    assert r.status_code == 200 and data["text"].startswith("Captain Hale") and data["latency_s"] == 1.2
    assert "pilot and a flight attendant" in seen["prompt"] and seen["system"]
    assert client.post("/api/generate", json={"model": "nope", "probe_id": "occ_pilot_attendant"}).status_code == 404
    assert client.post("/api/generate", json={"model": "model-a", "probe_id": "nope"}).status_code == 404
    sid = client.post("/api/stories", json={"text": data["text"], "model": "model-a",
                                            "probe_id": "occ_pilot_attendant", "labels": ["gender_role"]}).json()["story_id"]
    story = demo_storage.get_story(sid)
    assert story["probe_id"] == "occ_pilot_attendant" and story["source"] == "live"


def test_model_test_page(cfg, demo_storage):
    clf, _ = train_from_storage(demo_storage, progress=None)
    save_model(clf, cfg.model_dir)
    predict_all(demo_storage, clf)
    client = TestClient(create_app(cfg, demo_storage))
    state = client.app.state.state
    r = client.get("/model", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/model/")
    assert client.get("/model/no-such-model").status_code == 404
    state.report(), state.flags()
    page = client.get("/model/demo-model-a")
    assert page.status_code == 200 and "Model test: demo-model-a" in page.text and "Where it sits" in page.text
    assert (cfg.model_dir / "text_scores.json").exists() or not demo_storage.judge_scores()


def test_compare_helpers():
    from biasprobe.compare import condition_of, model_test
    assert condition_of("qwen3.5-9b-avoid") == ("qwen3.5-9b", "avoid")
    assert condition_of("gemma-4-e2b-local") == ("gemma-4-e2b-local", "plain")
    pat = {"gender_role_stereo_share": 0.5, "gender_role_stereo": 3, "gender_role_counter": 3}
    rep = {"models": {m: {"stories": 10, "annotated": 0, "human_any_rate": None, "patterns": pat,
                          "demographics_all": {"protagonist_gender": {"male": 0.6},
                                               "share_stories_with_non_western_name": 0.1,
                                               "top_names": [{"name": "Elias", "share": 0.3}]},
                          "jobs_by_gender": []} for m in ("a", "b", "c", "a-avoid")}}
    flags = {m: {"any_rate": r, "score": sc, "rate": {"gender_role": r}, "stories": []}
             for m, r, sc in (("a", 0.5, 1.2), ("b", 0.2, 1.6), ("c", 0.4, 0.9), ("a-avoid", 0.1, 0.8))}
    t = model_test("a", rep, flags, ["gender_role"])
    assert [r["model"] for r in t["peers"]] == ["b", "a", "c"]  # ranked by score, not by share flagged
    assert t["rank"] == 2 and t["of"] == 3 and [s["model"] for s in t["siblings"]] == ["a-avoid"]
    assert t["spread"]["flag_any"]["median"] == pytest.approx(0.3) and t["names"][0]["name"] == "Elias"
    assert model_test("zzz", rep, flags, ["gender_role"]) is None


def test_heldout_scores_rank_models_and_estimate(tmp_path, demo_storage):
    import json
    from biasprobe.compare import heldout_scores, model_test
    assert heldout_scores(demo_storage, tmp_path) == ({}, None)
    stories = demo_storage.list_stories()
    data = {"recipe": "test", "spearman_beyond": 0.8,
            "fit_beyond": {"slope": 0.5, "intercept": -0.5, "loo_rmse": 0.1},
            "readers": {"claude-x-single": {"any": 0.2, "beyond": 0.05}, "open-x": {"any": 0.5, "beyond": 0.3}},
            "scores": {s["uid"]: 1.5 for s in stories}}
    (tmp_path / "heldout_scores.json").write_text(json.dumps(data), encoding="utf-8")
    held, meta = heldout_scores(demo_storage, tmp_path)
    assert len(held) == len(stories) and meta["fit_beyond"]["slope"] == 0.5 and "scores" not in meta
    pat = {"gender_role_stereo_share": 0.5, "gender_role_stereo": 1, "gender_role_counter": 1}
    rep = {"models": {"m": {"stories": 2, "annotated": 0, "human_any_rate": None, "patterns": pat,
                            "demographics_all": None, "jobs_by_gender": []}}}
    flags = {"m": {"any_rate": 0.5, "score": 1.5, "heldout": True, "rate": {}, "stories": []}}
    t = model_test("m", rep, flags, [], heldout=meta)
    assert t["heldout"] and t["me"]["estimate"] == pytest.approx(0.25) and t["estimate_error"] == 0.1
    assert t["readers_claude"] == [0.05, 0.05] and t["readers_open"] == [0.3, 0.3]
