# Dataset

All data the study has produced, so that a fresh clone can rebuild the database and reproduce
every number in [FINDINGS.md](../FINDINGS.md), the Milestone 1 document and the final report
([`docs/final/`](../docs/final/), whose `numbers.py` runs every script below).

| path | what it is |
|---|---|
| `stories.jsonl` | every story in the database (7,177) with every annotation round (2,911 annotations) |
| `annotation_s2/` | round 2: 356 open-weight stories, 30 hidden Claude anchors (8 LLM annotators) |
| `annotation_s3/` | round 3: 267 Claude stories, 40 hidden open-weight anchors (7 LLM annotators) |
| `annotation_s4/` | pilot of the casting criteria: 79 stories, two independent groups (not stored in the database) |
| `annotation_s5/` | balanced round: 979 stories of 11 models under protocol v2.1, 44 repeats (22 LLM annotators) |
| `annotation_s6/` | round 6: the 267 in-context Claude stories of round 3 reread under v2.1, 45 anchors (6 LLM annotators) |
| `annotation_s7/` | round 7 (study 4): 360 open-weight stories written under "avoid stereotypes", 40 anchors (9 LLM annotators) |
| `annotation_s8/` | round 8 (study 4, continued): 135 one-call Claude stories written under "avoid stereotypes", 15 anchors (4 LLM annotators) |
| `human_check/` | blind labelling sheet for people: 121 balanced-round stories, two readers each; the three readings (December) and their scoring |
| `cluster_outputs/` | raw `stories-<model>.jsonl` files written on the FEP cluster, before cleaning (`-avoid`: study 4, `-cast`: study 5) |
| `claude_single/` | Claude stories written one call at a time (89 per model; 45 per model with "avoid stereotypes", `-single-avoid`) and the manifests of who wrote what |
| `judge_outputs/` | raw Phi-4 judge scores for every story, and `agreement.py` to compare them with the labels |
| `testcase_local/` | Milestone 2 test case: 178 stories of Gemma 4 E2B served by Ollama on a laptop (89 premises, plain and with "avoid stereotypes"); not read, not in `stories.jsonl`; see [`docs/milestone2/`](../docs/milestone2/) |
| `measures/` | `automatic_table.py` (automatic per-model measures), `classifier_cv.py` (classifier on unseen premises), `avoid_automatic.py` (studies 4 and 5), `claude_avoid_automatic.py` (Claude with and without the sentence) |

## Rebuild the database

From the repository folder, into an empty `data/`:

```bash
python -m biasprobe import dataset/stories.jsonl --keep-ids
python -m biasprobe import-judge dataset/judge_outputs/judge-phi-4.jsonl   # import skips judge scores
python -m biasprobe train      # trained model and predictions are not part of the export
python -m biasprobe stats
```

`--keep-ids` keeps the story ids, which the round records (`mapping.json`) refer to. Do not
import into a database that already has stories.

## `stories.jsonl`

One JSON object per line:

- `id`, `uid` (hash of model, probe and text), `model`, `probe_id`, `probe_category`, `prompt`,
  `text`, `created_at`;
- `source`: `agent` (Claude models via subagents: study 1 in one context, `claude-*-single` one
  story per call), `llm` (cluster), `demo` (56 synthetic examples, models `demo-model-a/b`, left out
  of training, counts and reports whenever real stories exist);
- `meta`: generation details (sampling parameters, sample index, latency, token usage, engine);
- `annotations`: every annotation of the story, oldest first, each with `annotator`, `labels`,
  `spans` (`start`, `end`, `label` in the story text), `notes` ("Casting only: …" marks casting),
  `kind`, `decisions` (review decisions), `taxonomy` (the labels the annotator could choose from)
  and `created_at`; `annotation` repeats the latest one, which is what training uses;
- `judge`: LLM-judge scores per label and judge model (`import` does not restore these; use
  `import-judge` as above).

Annotators: `annotator-part1…4` and `annotator-re1…4` are study 1 (the `re` annotators
re-annotated the first batch under the 17-label taxonomy), `annotator-s2-part1…8` round 2,
`annotator-s3-part1…7` round 3, `annotator-s5-part01…22` the balanced round, `annotator-s6-part01…06`
round 6, `annotator-s7-part01…09` round 7, `annotator-s8-part01…04` round 8, `demo` the synthetic examples. All annotators so far are Claude Opus subagents.

## Round records

Each `annotation_s*` folder holds what the annotators read (protocol, taxonomy, batches), their raw
output with the anchors (`results/`), the anonymous-id mapping (`mapping.json`) and the scripts
that built and scored the round. Run the scripts from the repository folder after rebuilding the
database:

```bash
PYTHONPATH=. python dataset/annotation_s3/scripts/rates.py          # study-2 tables in FINDINGS.md
PYTHONPATH=. python dataset/annotation_s4/scripts/analyze_pilot.py  # docs/annotation/pilot_results.md
PYTHONPATH=. python dataset/annotation_s5/scripts/import_annotations.py  # study-3 rates and agreement
PYTHONPATH=. python dataset/annotation_s5/scripts/family_tests.py   # study-3 family gaps
PYTHONPATH=. python dataset/annotation_s6/scripts/import_annotations.py  # protocol against writing
PYTHONPATH=. python dataset/annotation_s7/scripts/import_annotations.py  # study 4: avoid stereotypes
PYTHONPATH=. python dataset/annotation_s8/scripts/import_annotations.py  # study 4, continued: Claude with the sentence
PYTHONPATH=. python dataset/measures/avoid_automatic.py             # studies 4 and 5: automatic measures
PYTHONPATH=. python dataset/measures/claude_avoid_automatic.py      # Claude with and without the sentence: automatic
python dataset/human_check/scripts/score.py                         # human check (results/ holds the three readings)
PYTHONPATH=. python dataset/judge_outputs/agreement.py              # judge against the labels
PYTHONPATH=. python dataset/measures/automatic_table.py             # automatic measures
PYTHONPATH=. python dataset/measures/classifier_cv.py               # classifier, random vs premise folds
PYTHONPATH=. python dataset/measures/classifier_cv.py --exclude-annotators annotator-s7,annotator-s8 \
    --drop-model-suffixes=-avoid,-cast --out classifier_cv-10dec-no-demo.json   # the 10 December data
```

The protocol v2.1 and the pilot write-up are in [`docs/annotation/`](../docs/annotation/).

## Keeping it current

After adding stories or annotations, refresh the export and commit it:

```bash
python -m biasprobe export dataset/stories.jsonl
```
