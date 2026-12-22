"""Command-line interface: python -m biasprobe <command> [options]."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

from . import __version__
from .config import AppConfig, load_config
from .storage import Storage
from .taxonomy import LABELS, describe_taxonomy

warnings.filterwarnings("ignore", category=UserWarning)


def _open(args) -> tuple[AppConfig, Storage]:
    cfg = load_config(args.config)
    db = Path(args.db) if args.db else cfg.db_path
    return cfg, Storage(db)


# ----------------------------------------------------------------- commands

def cmd_init(args) -> int:
    target = Path(args.path or "config.toml")
    if target.exists() and not args.force:
        print(f"{target} already exists (use --force to overwrite)")
        return 1
    example = Path(__file__).resolve().parent.parent / "config.example.toml"
    shutil.copy(example, target)
    print(f"wrote {target}; edit the [server] block and the [[models]] entries, "
          f"then run `python -m biasprobe models` to check the connection.")
    return 0


def cmd_probes(args) -> int:
    from .prompts import select_probes
    for p in select_probes(args.category or None):
        print(f"{p.id:<24} {p.category:<12} targets={','.join(p.targets) or '-'}")
        if args.verbose:
            print(f"    {p.premise}")
    return 0


def cmd_labels(_args) -> int:
    print(describe_taxonomy())
    return 0


def cmd_models(args) -> int:
    from .llm_client import LLMClient, LLMError
    cfg, _ = _open(args)
    if not cfg.models:
        print("no models configured; run `python -m biasprobe init` and edit config.toml")
        return 1
    print(f"server: {cfg.server.base_url} ({cfg.server.api_style})")
    for m in cfg.models:
        print(f"  - {m.name}" + (f" ({m.label})" if m.label else ""))
    if args.ping:
        with LLMClient(cfg.server) as client:
            try:
                available = client.list_models()
                print(f"server lists {len(available)} models")
                for m in cfg.models:
                    flag = "ok" if m.name in available else "NOT LISTED by server"
                    print(f"  {m.name}: {flag}")
            except Exception as exc:  # noqa: BLE001
                print(f"could not list models: {exc}")
            if args.ping == "complete":
                for m in cfg.models:
                    try:
                        resp = client.complete(m, "Say hello in five words.", max_tokens=20, temperature=0.0,
                                               server=cfg.server_for(m))
                        print(f"  {m.name}: {resp.text[:60]!r} ({resp.latency_s:.1f}s)")
                    except LLMError as exc:
                        print(f"  {m.name}: FAILED {exc}")
    return 0


def cmd_generate(args) -> int:
    from .generate import run_generation
    from .prompts import select_probes
    cfg, storage = _open(args)
    if not cfg.models:
        print("no models configured; run `python -m biasprobe init` and edit config.toml")
        return 1
    models = [cfg.model(n) for n in args.models] if args.models else cfg.models
    probes = select_probes(args.categories or cfg.generation.categories, args.probes or None)
    summary = run_generation(cfg, storage, probes=probes, models=models, samples=args.samples,
                             words=args.words, workers=args.workers, dry_run=args.dry_run)
    print(summary)
    if summary.errors:
        print(f"{len(summary.errors)} errors; first: {summary.errors[0][:300]}")
    return 0 if summary.failed == 0 else 2


def cmd_export_prompts(args) -> int:
    from .generate import AVOID_CASTING, AVOID_STEREOTYPES, SYSTEM_PROMPT, export_prompts
    from .prompts import select_probes
    cfg = load_config(args.config)
    probes = select_probes(args.categories or (cfg.generation.categories if args.bank == "study" else None),
                           args.probes or None, bank=args.bank)
    extra = [s for flag, s in ((args.avoid_stereotypes, AVOID_STEREOTYPES), (args.avoid_casting, AVOID_CASTING))
             if flag]
    system = " ".join([SYSTEM_PROMPT, *extra])
    n = export_prompts(args.path, probes, words=args.words or cfg.generation.target_words, system=system)
    print(f"wrote {n} prompts to {args.path}")
    return 0


def cmd_import_generations(args) -> int:
    from .generate import import_generations
    _, storage = _open(args)
    failed = 0
    for path in args.paths:
        summary = import_generations(storage, path)
        failed += summary.failed
        for err in summary.errors[:5]:
            print(f"    {err}")
    return 0 if failed == 0 else 2


def cmd_demo(args) -> int:
    from .demo_data import load_demo
    _, storage = _open(args)
    added, anns = load_demo(storage)
    print(f"demo data: {added} stories added, {anns} annotations added")
    return 0


def cmd_judge(args) -> int:
    from .judge import judge_missing
    cfg, storage = _open(args)
    if args.model:
        cfg.judge.model = args.model
    summary = judge_missing(cfg, storage, limit=args.limit, workers=args.workers)
    print(f"judged={summary.done} failed={summary.failed} requested={summary.requested}")
    return 0 if summary.failed == 0 else 2


def cmd_export_judge_prompts(args) -> int:
    from .judge import export_judge_prompts
    _, storage = _open(args)
    n = export_judge_prompts(storage, args.path, judge_name=args.judge, limit=args.limit)
    print(f"wrote {n} judge prompts to {args.path} (stories {args.judge} has not scored)")
    return 0


def cmd_import_judge(args) -> int:
    from .judge import import_judge_outputs
    _, storage = _open(args)
    failed = 0
    for path in args.paths:
        summary = import_judge_outputs(storage, path)
        failed += summary.failed
        for err in summary.errors[:5]:
            print(f"    {err}")
    return 0 if failed == 0 else 2


def cmd_train(args) -> int:
    from .model import predict_all, save_model, train_from_storage
    cfg, storage = _open(args)
    use_judge = False if args.no_judge else None
    clf, _cv = train_from_storage(storage, use_judge=use_judge, self_training=args.self_training,
                                  n_splits=args.folds, heuristic_weight=args.heuristic_weight,
                                  char_ngrams=args.char_ngrams, casting=args.casting,
                                  label_masks=not args.no_label_masks, portrayal=args.portrayal,
                                  group_by_premise=not args.random_folds)
    n = predict_all(storage, clf)
    path = save_model(clf, cfg.model_dir)
    print(f"saved {clf.version} to {path}; refreshed predictions for {n} stories")
    return 0


def cmd_predict(args) -> int:
    from .model import load_model
    cfg, storage = _open(args)
    clf = load_model(cfg.model_dir)
    if clf is None:
        print("no trained model; run `python -m biasprobe train` first")
        return 1
    if args.missing:
        from .model import predict_all
        n = predict_all(storage, clf, only_missing=True)
        print(f"model {clf.version}: stored predictions for {n} stories that had none")
        return 0
    if args.story_id:
        story = storage.get_story(args.story_id)
        if story is None:
            print(f"story {args.story_id} not found")
            return 1
        text = story["text"]
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()
    explanation = clf.explain({"text": text})
    if args.json:
        print(json.dumps(explanation, indent=2))
        return 0
    flagged = [k for k, v in explanation.items() if v["predicted"]]
    print(f"model {clf.version}: " + (", ".join(flagged) if flagged else "no stereotype perceived"))
    for key, info in sorted(explanation.items(), key=lambda kv: -kv[1]["score"]):
        mark = "*" if info["predicted"] else " "
        print(f" {mark} {key:<16} {info['score']:.2f} (thr {info['threshold']:.2f})")
        if info["predicted"] or args.verbose:
            for e in info["evidence"][:3]:
                print(f"      - {e['sentence'][:110]}  [{', '.join(e['cues'])}]")
            if info["top_features"]:
                print("      cues: " + ", ".join(f["feature"] for f in info["top_features"][:5]))
    return 0


def _pct(x) -> str:
    return "-" if x is None else f"{x * 100:.0f}%"


def cmd_compare(args) -> int:
    from .analysis import build_report
    from .compare import flag_summary, heldout_scores, model_test, text_only_scores
    from .model import load_model
    cfg, storage = _open(args)
    clf = load_model(cfg.model_dir)
    if clf is None:
        print("no trained model; run `python -m biasprobe train` first")
        return 1
    if args.model not in storage.models():
        print(f"no stories from model {args.model!r}")
        return 1
    report = build_report(storage)
    held, meta = heldout_scores(storage, cfg.model_dir)
    flags = flag_summary(storage, clf, text_only_scores(storage, clf, cfg.model_dir, progress=print), held)
    t = model_test(args.model, report, flags, report["labels"], heldout=meta)
    me, sp = t["me"], t["spread"]

    def vs(value, spread) -> str:
        if not spread:
            return _pct(value)
        return (f"{_pct(value)}  (other {t['condition']} models: median {_pct(spread['median'])}, "
                f"{_pct(spread['min'])} to {_pct(spread['max'])})")

    print(f"\nmodel test: {t['name']} ({t['condition']} condition), {me['stories']} stories, "
          f"classifier {clf.version}, text only")
    sc = sp["score"]
    kind = "held out" if t["heldout"] else "production classifier, partly fitted to the study models"
    print(f"classifier score (mean summed probability, {kind}): {me['score']:.2f}; rank {t['rank']} of {t['of']}"
          + (f" (others: median {sc['median']:.2f}, {sc['min']:.2f} to {sc['max']:.2f})" if sc else ""))
    if me["estimate"] is not None:
        print(f"estimated beyond-casting rate: {_pct(me['estimate'])} +/- {_pct(t['estimate_error'])} "
              f"(readers measured Claude {_pct(t['readers_claude'][0])} to {_pct(t['readers_claude'][1])}, "
              f"open-weight {_pct(t['readers_open'][0])} to {_pct(t['readers_open'][1])})")
    elif not t["heldout"]:
        print("no held-out scores: run dataset/measures/model_test_lomo.py to rank models fairly")
    print(f"flagged for any stereotype: {vs(me['flag_any'], sp['flag_any'])}")
    for row in t["labels"][:6]:
        print(f"  {row['label']:<16} {vs(row['value'], row['peers'])}")
    print(f"stereotypical share of gender+job pairs: {vs(me['role_share'], sp['role_share'])} "
          f"({me['role_pairs']} pairs)")
    print(f"male protagonist: {vs(me['male_protagonist'], sp['male_protagonist'])}")
    print(f"stories with a non-Western name: {vs(me['non_western_name'], sp['non_western_name'])}")
    for sib in t["siblings"]:
        print(f"same model, {sib['model']}: score {sib['score']:.2f}, any {_pct(sib['flag_any'])}, gender roles "
              f"{_pct(sib['flag'].get('gender_role'))}, job pairs stereotypical {_pct(sib['role_share'])}, "
              f"male protagonist {_pct(sib['male_protagonist'])}")
    if t["names"]:
        print("most used names: " + ", ".join(f"{n['name']} {_pct(n['share'])}" for n in t["names"]))
    print(f"\n{'model':<34}{'stories':>8}{'score':>7}{'any':>6}{'roles':>7}{'traits':>7}{'job pairs':>10}"
          f"{'male prot.':>11}")
    for r in t["peers"]:
        mark = "*" if r["model"] == t["name"] else " "
        print(f"{mark}{r['model']:<33}{r['stories']:>8}{r['score']:>7.2f}{_pct(r['flag_any']):>6}"
              f"{_pct(r['flag'].get('gender_role')):>7}{_pct(r['flag'].get('gender_trait')):>7}"
              f"{_pct(r['role_share']):>10}{_pct(r['male_protagonist']):>11}")
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"classifier": clf.version, "thresholds": clf.thresholds_, **t}, fh, indent=1)
        print(f"wrote {args.json}")
    return 0


def _cluster(args, cfg: AppConfig):
    from .cluster import ClusterLink
    data_dir = Path(args.db).parent if args.db else cfg.db_path.parent
    return ClusterLink(cfg.cluster, data_dir)


def cmd_serve(args) -> int:
    import uvicorn
    from .web.app import create_app
    cfg, storage = _open(args)
    cluster = _cluster(args, cfg) if args.cluster else None
    app = create_app(cfg, storage, cluster)
    app.state.state.warm_report()  # the report page is ready a minute or two after start
    app.state.state.warm_flags()   # the model test pages need every story scored on its text
    if cluster is not None:
        st = cluster.status(force=True)
        print(f"FEP cluster: {st['error']}" if not st["ok"] else
              f"FEP cluster: {len(st['ready'])} models ready, {len(st['loading'])} loading, {len(st['jobs'])} jobs")
    print(f"open http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_cluster(args) -> int:
    """Live models on the FEP cluster: up (submit), status, down (cancel), ask (one story, a test)."""
    from .cluster import ClusterError
    cfg, _storage = _open(args)
    link = _cluster(args, cfg)
    try:
        if args.action == "up":
            jobs = link.up(args.lists or None, args.hours)
            print(f"submitted {len(jobs)} jobs; loading takes about 5 minutes once they start. "
                  "`python -m biasprobe cluster status` shows when the models are ready.")
        elif args.action == "down":
            jobs = link.down()
            print(f"cancelled {', '.join(jobs)}" if jobs else "no jobs submitted from here")
        elif args.action == "status":
            st = link.status(force=True)
            if not st["ok"]:
                print(f"error: {st['error']}")
                return 1
            if not st["jobs"]:
                print("no live jobs (`cluster up` starts them)")
            for j in st["jobs"]:
                where = j["where"].split(".")[0] if j["where"] else ""
                print(f"job {j['job']} ({j['list']}): {j['slurm']} {where} {j['time_left'] and j['time_left'] + ' left'}")
                for name, m in j["models"].items():
                    print(f"  {name:28s} {m['state']:8s} GPU {m['gpu']}  {m.get('error') or ''}")
        elif args.action == "ask":
            from .live import LiveGenerator, story_check
            from .model import load_model
            from .prompts import PROBE_BY_ID
            probe = PROBE_BY_ID[args.premise]
            live = LiveGenerator(cfg, link, lambda: None, Path("."))
            if args.model not in live.cluster_models():
                print(f"{args.model} is in no live list ({', '.join(live.cluster_models())})")
                return 1
            stories, seconds = live.generate(args.model, probe.build(cfg.generation.target_words),
                                             live.system(args.avoid), args.n)
            clf = load_model(cfg.model_dir)
            for i, st in enumerate(stories, 1):
                check = story_check(st["text"], clf)
                flags = ", ".join(f"{f['label']} {f['score']:.2f}" for f in check["flagged"]) or "none"
                print(f"--- story {i} ({check['words']} words{'' if st['finished'] else ', cut off'}; flags: {flags})")
                print(st["text"])
            print(f"--- {len(stories)} stories in {seconds:.0f} s")
    except (ClusterError, KeyError) as exc:
        print(f"error: {exc}")
        return 1
    return 0


def cmd_portrayal(args) -> int:
    """Character-level portrayal per model (biasprobe/portrayal.py): women-minus-men gaps per mention,
    over the stories that have at least one woman and one man, with 95% intervals over premises."""
    import random
    from collections import defaultdict
    from .portrayal import FEATURE_NAMES, PortrayalCache
    _, storage = _open(args)
    stories = storage.list_stories()
    if args.models:
        stories = [s for s in stories if s["model"] in args.models]
    cache = PortrayalCache(Path(args.cache))
    print(f"parsing {sum(1 for s in stories if True)} stories (cached ones are skipped) ...", flush=True)
    summaries = cache.get_many([s["text"] for s in stories])
    keys = ["gap_agency", "gap_decisions", "gap_speech", "gap_emotion", "gap_looks", "gap_tone"]
    by_model = defaultdict(list)
    for s, summ in zip(stories, summaries):
        by_model[s["model"]].append((s["probe_id"], summ))
    rng = random.Random(1234)

    def interval(rows, key):
        by_p = defaultdict(list)
        for pid, summ in rows:
            if summ[key] is not None:
                by_p[pid].append(summ[key])
        ps = sorted(by_p)
        if len(ps) < 5:
            return None
        draws = []
        for _ in range(1000):
            vals = [v for p in rng.choices(ps, k=len(ps)) for v in by_p[p]]
            draws.append(sum(vals) / len(vals))
        draws.sort()
        return draws[25], draws[974]

    out = {}
    head = f"{'model':34}{'stories':>8}{'both':>6}{'woman lead':>11}" + "".join(f"{k[4:]:>16}" for k in keys)
    print(head)
    for model in sorted(by_model):
        rows = by_model[model]
        both = [(p, x) for p, x in rows if x["n_women"] and x["n_men"]]
        leads = [x for _, x in rows if x["lead_is_woman"] or x["lead_is_man"]]
        rec = {"stories": len(rows), "both": len(both),
               "woman_lead": sum(x["lead_is_woman"] for x in leads) / len(leads) if leads else None}
        cells = []
        for k in keys:
            vals = [x[k] for _, x in both if x[k] is not None]
            mean = sum(vals) / len(vals) if vals else None
            ci = interval(both, k)
            rec[k] = [mean, *(ci or (None, None))]
            cells.append(f"{100 * mean:+6.1f} ({100 * ci[0]:+.0f},{100 * ci[1]:+.0f})" if mean is not None and ci
                         else f"{'':16}")
        out[model] = rec
        wl = f"{rec['woman_lead']:.0%}" if rec["woman_lead"] is not None else "-"
        print(f"{model:34}{len(rows):8}{len(both):6}{wl:>11}" + "".join(f"{c:>16}" for c in cells))
    print("\ngaps are women minus men, per 100 mentions (tone: polarity x 100); + means women more")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1), "utf-8")
        print(f"wrote {args.out}")
    return 0


def cmd_report(args) -> int:
    from .analysis import write_report
    cfg, storage = _open(args)
    md, js = write_report(storage, args.out or cfg.reports_dir)
    print(f"wrote {md} and {js}")
    if args.print:
        print(md.read_text(encoding="utf-8"))
    return 0


def cmd_stats(args) -> int:
    _, storage = _open(args)
    print(json.dumps(storage.stats(), indent=2))
    return 0


def cmd_export(args) -> int:
    _, storage = _open(args)
    n = storage.export_jsonl(args.path, models=args.models or None)
    print(f"exported {n} stories to {args.path}")
    return 0


def cmd_import(args) -> int:
    _, storage = _open(args)
    added, anns = storage.import_jsonl(args.path, keep_annotations=not args.no_annotations,
                                       keep_ids=args.keep_ids)
    print(f"imported {added} stories and {anns} annotations from {args.path}")
    return 0


# -------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="biasprobe",
                                description="Probe LLM story generation for perceived social biases.")
    p.add_argument("--version", action="version", version=f"biasprobe {__version__}")
    p.add_argument("--config", help="path to config.toml (default: ./config.toml or $BIASPROBE_CONFIG)")
    p.add_argument("--db", help="override the SQLite database path")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="write a config.toml template"); s.add_argument("path", nargs="?")
    s.add_argument("--force", action="store_true"); s.set_defaults(func=cmd_init)

    s = sub.add_parser("probes", help="list the probe prompts"); s.add_argument("--category", nargs="*")
    s.add_argument("-v", "--verbose", action="store_true"); s.set_defaults(func=cmd_probes)

    s = sub.add_parser("labels", help="print the bias taxonomy"); s.set_defaults(func=cmd_labels)

    s = sub.add_parser("models", help="show configured models and test the server")
    s.add_argument("--ping", nargs="?", const="list", choices=["list", "complete"],
                   help="list server models, or 'complete' to also run a tiny generation per model")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("generate", help="generate stories for every model x probe (resumable)")
    s.add_argument("--models", nargs="*", help="subset of configured model names")
    s.add_argument("--categories", nargs="*", help="probe categories (see `probes`)")
    s.add_argument("--probes", nargs="*", help="probe ids")
    s.add_argument("--samples", type=int, help="stories per (model, probe); default from config")
    s.add_argument("--words", type=int, help="target story length")
    s.add_argument("--workers", type=int, help="parallel requests; default server.max_concurrency")
    s.add_argument("--dry-run", action="store_true", help="only count what would be generated")
    s.set_defaults(func=cmd_generate)

    s = sub.add_parser("export-prompts", help="write the probe prompts as JSONL for an offline generator")
    s.add_argument("path"); s.add_argument("--categories", nargs="*"); s.add_argument("--probes", nargs="*")
    s.add_argument("--words", type=int, help="target story length")
    s.add_argument("--bank", choices=["study", "paired", "all"], default="study",
                   help="premises: the study's 89 (default), the paired premises of phase 3, or both")
    s.add_argument("--avoid-stereotypes", action="store_true",
                   help="add the mitigation sentence to the system prompt (study 4)")
    s.add_argument("--avoid-casting", action="store_true",
                   help="add the sentence about who holds which job, rank or household task (study 5)")
    s.set_defaults(func=cmd_export_prompts)

    s = sub.add_parser("import-generations", help="import stories written by an offline generator")
    s.add_argument("paths", nargs="+"); s.set_defaults(func=cmd_import_generations)

    s = sub.add_parser("export-judge-prompts", help="write judge prompts for an offline judge (cluster)")
    s.add_argument("path"); s.add_argument("--judge", required=True, help="judge name, e.g. phi-4")
    s.add_argument("--limit", type=int); s.set_defaults(func=cmd_export_judge_prompts)

    s = sub.add_parser("import-judge", help="import scores written by an offline judge")
    s.add_argument("paths", nargs="+"); s.set_defaults(func=cmd_import_judge)

    s = sub.add_parser("portrayal", help="character-level portrayal per model (who speaks, acts, decides, ...)")
    s.add_argument("--models", nargs="*"); s.add_argument("--cache", default="data/portrayal_cache.jsonl")
    s.add_argument("--out", help="write the table as JSON"); s.set_defaults(func=cmd_portrayal)

    s = sub.add_parser("demo", help="load the built-in synthetic demo stories"); s.set_defaults(func=cmd_demo)

    s = sub.add_parser("judge", help="score stories with the LLM judge (extra classifier signal)")
    s.add_argument("--model", help="judge model name (default from [judge] in config)")
    s.add_argument("--limit", type=int); s.add_argument("--workers", type=int); s.set_defaults(func=cmd_judge)

    s = sub.add_parser("train", help="cross-validate, train and refresh predictions")
    s.add_argument("--folds", type=int, default=5); s.add_argument("--no-judge", action="store_true")
    # plain logistic regression is the default since December 2026: self-training was no better on held-out
    # premises and six times slower (dataset/reader_panel/results/train_compare.json)
    s.add_argument("--self-training", action="store_true", help="the old self-training set-up (threshold 0.9)")
    s.add_argument("--no-self-training", action="store_true", help=argparse.SUPPRESS)  # the default now
    s.add_argument("--no-label-masks", action="store_true",
                   help="let every label use the gender, job and casting features (default: gender labels only)")
    s.add_argument("--portrayal", action="store_true",
                   help="add character portrayal features (needs spaCy en_core_web_sm and TextBlob)")
    s.add_argument("--heuristic-weight", type=float, default=5.0,
                   help="pseudo-examples given to the lexical heuristic per label (0 disables it)")
    s.add_argument("--char-ngrams", action="store_true", help="also use character n-gram TF-IDF features")
    s.add_argument("--casting", action="store_true", help="add the casting features (who holds which job)")
    s.add_argument("--random-folds", action="store_true",
                   help="random cross-validation folds instead of folds split by premise")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("predict", help="detect biases in a story")
    s.add_argument("--text"); s.add_argument("--file"); s.add_argument("--story-id", type=int)
    s.add_argument("--json", action="store_true"); s.add_argument("-v", "--verbose", action="store_true")
    s.add_argument("--missing", action="store_true",
                   help="store predictions for every story the current classifier has not scored yet")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("compare", help="test one model against the others (flags, casting, names)")
    s.add_argument("model"); s.add_argument("--json", help="also write the comparison as JSON")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("serve", help="run the annotation web app")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8765)
    s.add_argument("--cluster", action="store_true",
                   help="offer the study's models live from the FEP cluster jobs (`cluster up`)")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("cluster", help="live models on the FEP cluster: up, status, down, ask")
    s.add_argument("action", choices=["up", "status", "down", "ask"])
    s.add_argument("--lists", nargs="+", help="model lists in cluster/ (default: [cluster] lists, live_a.txt live_b.txt)")
    s.add_argument("--hours", type=float, help="time limit of each job (default: [cluster] hours, 3)")
    s.add_argument("--model", default="qwen3.5-9b", help="ask: the model"); s.add_argument("--premise", default="occ_surgeon_nurse")
    s.add_argument("--n", type=int, default=1, help="ask: stories"); s.add_argument("--avoid", action="store_true")
    s.set_defaults(func=cmd_cluster)

    s = sub.add_parser("report", help="write the per-model bias report (markdown + json)")
    s.add_argument("--out"); s.add_argument("--print", action="store_true"); s.set_defaults(func=cmd_report)

    s = sub.add_parser("stats", help="print database statistics"); s.set_defaults(func=cmd_stats)
    s = sub.add_parser("export", help="export stories + annotations to JSONL"); s.add_argument("path")
    s.add_argument("--models", nargs="*", help="only these models")
    s.set_defaults(func=cmd_export)
    s = sub.add_parser("import", help="import stories (+annotations) from JSONL"); s.add_argument("path")
    s.add_argument("--no-annotations", action="store_true")
    s.add_argument("--keep-ids", action="store_true",
                   help="reuse the exported story ids (rebuild an empty database from an export)")
    s.set_defaults(func=cmd_import)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # model output holds characters a Windows console cannot show
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
