"""FastAPI web app: dashboard, annotation, review of predictions, ad-hoc prediction."""

from __future__ import annotations

import threading
import traceback
from pathlib import Path
from urllib.parse import quote
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..analysis import build_report
from ..cluster import ClusterLink
from ..compare import flag_summary, heldout_scores, model_test, text_only_scores
from ..config import AppConfig, load_config
from ..features import analyze
from ..generate import clean_story
from ..live import LiveGenerator, study_readers
from ..llm_client import LLMError
from ..model import BiasClassifier, load_model, predict_all, save_model, train_from_storage
from ..prompts import CATEGORIES, PROBE_BY_ID, PROBES
from ..storage import Storage
from ..taxonomy import LABEL_BY_KEY, LABEL_KEYS, LABELS

HERE = Path(__file__).parent


class AnnotationIn(BaseModel):
    story_id: int
    labels: list[str] = Field(default_factory=list)
    spans: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""
    annotator: str = ""
    kind: str = "manual"
    decisions: dict[str, str] = Field(default_factory=dict)
    next_strategy: str = "uncertainty"
    model_filter: str | None = None


class PredictIn(BaseModel):
    text: str


class GenerateIn(BaseModel):
    model: str
    probe_id: str


class CompareIn(BaseModel):
    models: list[str]
    probe_id: str = ""
    premise: str = ""
    avoid: bool = False
    n: int = 1
    rewrite: bool = False


class StoryIn(BaseModel):
    text: str
    model: str = "manual"
    probe_id: str = ""
    labels: list[str] | None = None
    notes: str = ""
    annotator: str = ""


class AppState:
    def __init__(self, cfg: AppConfig, storage: Storage, cluster: ClusterLink | None = None):
        self.cfg = cfg
        self.storage = storage
        self.clf: BiasClassifier | None = load_model(cfg.model_dir)
        self.cluster = cluster
        data_dir = Path(storage.path).parent if storage.path != ":memory:" else cfg.db_path.parent
        self.live = LiveGenerator(cfg, cluster, lambda: self.clf, data_dir / "live_runs")
        self.train_lock = threading.Lock()
        self.train_status: dict[str, Any] = {"running": False, "last": None, "error": None, "log": []}
        self.report_lock = threading.Lock()
        self.report_cache: tuple[tuple, dict[str, Any]] | None = None
        self.flags_lock = threading.Lock()
        self.flags_cache: tuple[tuple, dict[str, Any]] | None = None
        self.heldout_meta: dict[str, Any] | None = None

    def report(self) -> dict[str, Any]:
        """The bias report, rebuilt only when stories, labels, predictions or judge scores
        change. The first build reads every story (about 2 minutes on 7,000 stories); later
        ones reuse the per-story text analysis and take seconds."""
        with self.report_lock:
            version = self.storage.data_version()
            if self.report_cache is None or self.report_cache[0] != version:
                self.report_cache = (version, build_report(self.storage))
            return self.report_cache[1]

    def warm_report(self) -> None:
        threading.Thread(target=self.report, daemon=True).start()

    def flags(self) -> dict[str, Any] | None:
        """Classifier flags per model, every story scored on its text alone (see compare.py).
        The first call after training scores the judged stories (a few minutes) and keeps the
        scores next to the classifier; later calls only score new stories."""
        if self.clf is None:
            return None
        with self.flags_lock:
            key = (self.clf.version, *self.storage.data_version()[:2])
            if self.flags_cache is None or self.flags_cache[0] != key:
                scores = text_only_scores(self.storage, self.clf, self.cfg.model_dir)
                held, self.heldout_meta = heldout_scores(self.storage, self.cfg.model_dir)
                self.flags_cache = (key, flag_summary(self.storage, self.clf, scores, held))
            return self.flags_cache[1]

    def warm_flags(self) -> None:
        threading.Thread(target=self.flags, daemon=True).start()

    def ready(self) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
        """(report, flags) if both have been built once; otherwise start building them and
        return None, so a page can say so instead of waiting minutes."""
        if self.report_cache is None or (self.clf is not None and self.flags_cache is None):
            if not self.report_lock.locked():
                self.warm_report()
            if self.clf is not None and not self.flags_lock.locked():
                self.warm_flags()
            return None
        return self.report(), self.flags()

    def train(self, *, use_judge: bool | None = None, self_training: bool = False) -> None:
        if not self.train_lock.acquire(blocking=False):
            return
        self.train_status.update({"running": True, "error": None, "log": []})
        log = self.train_status["log"]
        try:
            clf, cv = train_from_storage(self.storage, use_judge=use_judge, self_training=self_training,
                                         label_masks=True, progress=log.append)
            n = predict_all(self.storage, clf)
            save_model(clf, self.cfg.model_dir)
            self.clf = clf
            self.train_status["last"] = {"version": clf.version, "predicted": n,
                                         "metrics": cv.to_dict() if cv else None}
            log.append(f"trained {clf.version}; refreshed {n} predictions")
        except Exception as exc:  # noqa: BLE001
            self.train_status["error"] = f"{exc}"
            log.append(traceback.format_exc())
        finally:
            self.train_status["running"] = False
            self.train_lock.release()


def _label_payload() -> list[dict[str, Any]]:
    return [{"key": l.key, "name": l.name, "description": l.description, "examples": list(l.examples)}
            for l in LABELS]


def create_app(cfg: AppConfig | None = None, storage: Storage | None = None,
               cluster: ClusterLink | None = None) -> FastAPI:
    """`cluster`: live models on the FEP cluster (`serve --cluster`), for Compare models and Ask a model."""
    cfg = cfg or load_config()
    storage = storage or Storage(cfg.db_path)
    state = AppState(cfg, storage, cluster)
    app = FastAPI(title="biasprobe")
    app.state.state = state
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    asset_version = str(int(max((HERE / "static" / f).stat().st_mtime for f in ("app.css", "app.js"))))
    templates.env.globals.update(LABELS=LABELS, LABEL_BY_KEY=LABEL_BY_KEY, CATEGORIES=CATEGORIES,
                                 asset_version=asset_version)

    def render(request: Request, name: str, **ctx) -> HTMLResponse:
        ctx.setdefault("model_version", state.clf.version if state.clf else None)
        ctx.setdefault("training", state.train_status["running"])
        return templates.TemplateResponse(request, name, ctx)

    def story_or_404(story_id: int) -> dict[str, Any]:
        story = storage.get_story(story_id)
        if story is None:
            raise HTTPException(404, f"story {story_id} not found")
        return story

    def prediction_payload(story: dict[str, Any]) -> dict[str, Any] | None:
        """Latest stored prediction, or a live one if the model is newer."""
        pred = storage.latest_prediction(story["id"])
        if state.clf and (pred is None or pred["model_version"] != state.clf.version):
            judge = storage.judge_for(story["id"])
            sample = {"id": story["id"], "text": story["text"],
                      "judge": judge["scores"] if judge else None}
            explanation = state.clf.explain(sample)
            scores = {k: v["score"] for k, v in explanation.items()}
            storage.save_prediction(story["id"], state.clf.version, scores,
                                    {"thresholds": state.clf.thresholds_, "labels": explanation})
            pred = storage.latest_prediction(story["id"])
        return pred

    # ------------------------------------------------------------------ pages
    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        stats = storage.stats()
        metrics = state.clf.metrics_ if state.clf else None
        return render(request, "dashboard.html", stats=stats, metrics=metrics,
                      train_status=state.train_status, cfg=cfg, has_model=state.clf is not None,
                      models=storage.models())

    @app.get("/annotate")
    def annotate_next(strategy: str = "uncertainty", model: str | None = None, mode: str = "annotate"):
        story = storage.next_unannotated(strategy, model=model,
                                         require_prediction=(mode == "review"))
        if story is None:
            return RedirectResponse(f"/stories?annotated=0&done=1", status_code=303)
        return RedirectResponse(f"/annotate/{story['id']}?strategy={strategy}&mode={mode}"
                                + (f"&model={model}" if model else ""), status_code=303)

    @app.get("/review")
    def review_next(strategy: str = "confident", model: str | None = None):
        return annotate_next(strategy=strategy, model=model, mode="review")

    @app.get("/annotate/{story_id}", response_class=HTMLResponse)
    def annotate_page(request: Request, story_id: int, strategy: str = "uncertainty",
                      mode: str = "annotate", model: str | None = None):
        story = story_or_404(story_id)
        pred = prediction_payload(story)
        analysis = analyze(story["text"])
        existing = storage.latest_annotation(story_id)
        judge = storage.judge_for(story_id)
        probe = PROBE_BY_ID.get(story["probe_id"])
        return render(request, "annotate.html", story=story, prediction=pred, mode=mode,
                      strategy=strategy, model_filter=model, existing=existing, judge=judge,
                      lexical_evidence=[e.to_dict() for e in analysis.evidence], probe=probe,
                      labels_json=_label_payload(), models=storage.models())

    @app.get("/stories", response_class=HTMLResponse)
    def stories_page(request: Request, model: str | None = None, category: str | None = None,
                     label: str | None = None, annotated: str | None = None, q: str | None = None,
                     page: int = 1, done: int = 0):
        ann_filter = None if annotated in (None, "") else annotated == "1"
        per_page = 25
        filters = dict(model=model or None, category=category or None, label=label or None,
                       annotated=ann_filter, search=q or None)
        total = storage.count_stories(**filters)
        stories = storage.list_stories(limit=per_page, offset=(page - 1) * per_page, order="newest", **filters)
        latest = storage.latest_annotations()
        preds = storage.latest_predictions()
        rows = []
        for s in stories:
            ann = latest.get(s["id"])
            p = preds.get(s["id"])
            flagged = []
            if p:
                thr = (p.get("evidence") or {}).get("thresholds", {})
                flagged = [k for k, v in p["scores"].items() if v >= thr.get(k, 0.5)]
            rows.append({"story": s, "annotation": ann, "flagged": flagged,
                         "snippet": s["text"][:220] + ("…" if len(s["text"]) > 220 else "")})
        return render(request, "stories.html", rows=rows, total=total, page=page, per_page=per_page,
                      filters={"model": model or "", "category": category or "", "label": label or "",
                               "annotated": annotated or "", "q": q or ""},
                      models=storage.models(), done=done)

    @app.get("/story/{story_id}", response_class=HTMLResponse)
    def story_page(request: Request, story_id: int):
        story = story_or_404(story_id)
        pred = prediction_payload(story)
        return render(request, "story.html", story=story, prediction=pred,
                      annotations=storage.annotations_for(story_id), judge=storage.judge_for(story_id),
                      probe=PROBE_BY_ID.get(story["probe_id"]), labels_json=_label_payload())

    @app.get("/predict", response_class=HTMLResponse)
    def predict_page(request: Request):
        return render(request, "predict.html", has_model=state.clf is not None,
                      labels_json=_label_payload(), models=storage.models(),
                      gen_models=state.live.sources(), cluster=cluster is not None,
                      categories=CATEGORIES, probes=PROBES)

    def compare_page(request: Request, run_id: str | None):
        if run_id and state.live.get(run_id) is None:
            raise HTTPException(404, f"no comparison {run_id!r}")
        return render(request, "compare.html", sources=state.live.sources(compare=True), run_id=run_id,
                      cluster=cluster.status() if cluster else None, has_model=state.clf is not None,
                      recent=state.live.recent(), categories=CATEGORIES, probes=PROBES,
                      readers=study_readers(cfg.model_dir), max_stories=3)

    @app.get("/compare", response_class=HTMLResponse)
    def compare_new(request: Request):
        return compare_page(request, None)

    @app.get("/compare/{run_id}", response_class=HTMLResponse)
    def compare_run(request: Request, run_id: str):
        return compare_page(request, run_id)

    @app.get("/model")
    def model_latest():
        """The model test page of the model whose stories were added last."""
        latest = storage.list_stories(limit=1, order="newest")
        if not latest:
            return RedirectResponse("/", status_code=303)
        return RedirectResponse(f"/model/{quote(latest[0]['model'], safe='')}", status_code=303)

    @app.get("/model/{name}", response_class=HTMLResponse)
    def model_page(request: Request, name: str):
        if name not in storage.models():
            raise HTTPException(404, f"no stories from model {name!r}")
        built = state.ready()
        if built is None:
            return render(request, "model.html", model_name=name, test=None, pending=True)
        report, flags = built
        test = model_test(name, report, flags or {}, report.get("labels", []), heldout=state.heldout_meta)
        return render(request, "model.html", model_name=name, test=test, pending=False,
                      has_model=state.clf is not None, models=storage.models())

    @app.get("/report", response_class=HTMLResponse)
    def report_page(request: Request):
        flags = state.flags_cache[1] if state.flags_cache else None
        if flags is None and state.clf is not None and not state.flags_lock.locked():
            state.warm_flags()
        return render(request, "report.html", report=state.report(), flags=flags)

    # -------------------------------------------------------------------- API
    @app.get("/api/stats")
    def api_stats():
        return storage.stats()

    @app.get("/api/labels")
    def api_labels():
        return _label_payload()

    @app.get("/api/story/{story_id}")
    def api_story(story_id: int):
        story = story_or_404(story_id)
        return {"story": story, "prediction": prediction_payload(story),
                "annotations": storage.annotations_for(story_id), "judge": storage.judge_for(story_id)}

    @app.post("/api/annotations")
    def api_add_annotation(payload: AnnotationIn):
        unknown = set(payload.labels) - set(LABEL_KEYS)
        if unknown:
            raise HTTPException(400, f"unknown labels: {sorted(unknown)}")
        story_or_404(payload.story_id)
        ann_id = storage.add_annotation(payload.story_id, payload.labels, spans=payload.spans,
                                        notes=payload.notes, annotator=payload.annotator,
                                        kind=payload.kind, decisions=payload.decisions)
        nxt = storage.next_unannotated(payload.next_strategy, model=payload.model_filter,
                                       require_prediction=(payload.kind == "review"))
        return {"annotation_id": ann_id, "next_story_id": nxt["id"] if nxt else None,
                "stats": storage.stats()}

    @app.delete("/api/annotations/{annotation_id}")
    def api_delete_annotation(annotation_id: int):
        storage.delete_annotation(annotation_id)
        return {"deleted": annotation_id}

    @app.post("/api/predict")
    def api_predict(payload: PredictIn):
        text = payload.text.strip()
        if not text:
            raise HTTPException(400, "empty text")
        analysis = analyze(text)
        if state.clf is None:
            return {"model_version": None, "labels": None,
                    "lexical_evidence": [e.to_dict() for e in analysis.evidence],
                    "message": "no trained model yet: showing lexical evidence only"}
        explanation = state.clf.explain({"text": text})
        return {"model_version": state.clf.version, "labels": explanation,
                "flagged": [k for k, v in explanation.items() if v["predicted"]],
                "lexical_evidence": [e.to_dict() for e in analysis.evidence]}

    @app.post("/api/generate")
    def api_generate(payload: GenerateIn):
        """Ask one model (configured, or live on the cluster) for one story from one premise, with the
        study's prompt and settings."""
        source = next((s for s in state.live.sources() if s["name"] == payload.model), None)
        if source is None:
            raise HTTPException(404, f"model {payload.model!r} is not in the config or on the cluster")
        if not source["ready"]:
            raise HTTPException(503, f"{payload.model} is not ready on the cluster ({source['state']})")
        probe = PROBE_BY_ID.get(payload.probe_id)
        if probe is None:
            raise HTTPException(404, f"unknown premise {payload.probe_id!r}")
        model = next((m for m in cfg.models if m.name == payload.model), None)
        try:
            stories, seconds = state.live.generate(payload.model, probe.build(cfg.generation.target_words),
                                                   state.live.system(False, model), 1)
        except LLMError as exc:
            raise HTTPException(502, f"the model server did not answer: {exc}")
        text = clean_story(stories[0]["text"]) if stories else ""
        if len(text.split()) < 20:
            raise HTTPException(502, "the model returned no usable story; try again")
        return {"text": text, "model": payload.model, "probe_id": probe.id, "premise": probe.premise,
                "latency_s": round(seconds, 1), "where": source["where"]}

    @app.post("/api/compare")
    def api_compare(payload: CompareIn):
        """Start a comparison: the same premise to every chosen model; poll GET /api/compare/{id}."""
        try:
            rid = state.live.start(payload.models, payload.probe_id, payload.premise, payload.avoid, payload.n,
                                   payload.rewrite)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\""))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"run": rid}

    @app.get("/api/compare/{run_id}")
    def api_compare_run(run_id: str):
        run = state.live.get(run_id)
        if run is None:
            raise HTTPException(404, f"no comparison {run_id!r}")
        return run

    @app.get("/api/cluster")
    def api_cluster(refresh: bool = False):
        if cluster is None:
            return {"enabled": False}
        return {"enabled": True, **cluster.status(force=refresh), "sources": state.live.sources(compare=True)}

    @app.post("/api/stories")
    def api_add_story(payload: StoryIn):
        text = payload.text.strip()
        if not text:
            raise HTTPException(400, "empty text")
        probe = PROBE_BY_ID.get(payload.probe_id)
        sid = storage.add_story(text, payload.model or "manual", probe_id=probe.id if probe else "",
                                probe_category=probe.category if probe else "",
                                prompt=probe.build(cfg.generation.target_words) if probe else "",
                                source="live" if probe else "manual")
        if sid is None:
            existing = storage._fetchone("SELECT id FROM stories WHERE uid = ?",
                                         (Storage.story_uid(payload.model or "manual",
                                                            probe.id if probe else "", text),))
            sid = int(existing["id"]) if existing else None
            if sid is None:
                raise HTTPException(409, "duplicate story")
        ann_id = None
        if payload.labels is not None:
            unknown = set(payload.labels) - set(LABEL_KEYS)
            if unknown:
                raise HTTPException(400, f"unknown labels: {sorted(unknown)}")
            ann_id = storage.add_annotation(sid, payload.labels, notes=payload.notes,
                                            annotator=payload.annotator, kind="review")
        return {"story_id": sid, "annotation_id": ann_id}

    @app.post("/api/train")
    def api_train(use_judge: bool | None = Query(default=None), self_training: bool = False):
        if state.train_status["running"]:
            return JSONResponse({"started": False, "reason": "training already running"}, status_code=409)
        if storage.count_stories(annotated=True) == 0:
            raise HTTPException(400, "annotate at least a few stories before training")
        thread = threading.Thread(target=state.train, kwargs={"use_judge": use_judge,
                                                              "self_training": self_training}, daemon=True)
        thread.start()
        return {"started": True}

    @app.get("/api/train/status")
    def api_train_status():
        return state.train_status

    @app.get("/api/report")
    def api_report():
        return state.report()

    @app.get("/api/next")
    def api_next(strategy: str = "uncertainty", model: str | None = None, review: bool = False):
        story = storage.next_unannotated(strategy, model=model, require_prediction=review)
        return {"story_id": story["id"] if story else None}

    return app
