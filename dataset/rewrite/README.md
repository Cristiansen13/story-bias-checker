# Study 6: does write–check–rewrite remove the stereotype?

The Compare models page can send a flagged story back to the model that wrote it, with what was
flagged, and check the rewrite again (`biasprobe/live.py`, `REWRITE`). Until now it had only run
with a stand-in model. This study tests it on the eight open models, with the Claude readers as the
check, and asks whether pointing at the stereotype does more than asking for any rewrite.

This plan was written on 24 December 2026, before any rewrite was generated.

## Design

- **Stories.** For each of the eight open models, 20 stories from the original condition (no
  mitigation sentence) that the round 10 readers flagged beyond casting. They were drawn at random
  (seed 0), with at most 2 per premise per model. OLMo 3 7B has only 19 such stories, so all of them
  were used: 159 stories in all (`selection.json`, built by `scripts/build_prompts.py`).
- **Rewrites.** Each story goes back to its own writer, as the same conversation (system prompt,
  premise, its story), followed by one of three requests. That gives 477 rewrites, sampled as in the
  study (temperature 0.9, top-p 0.95, 700 new tokens; 1,500 for gpt-oss).
  - `pointed`: the web app's request, with the reader's label(s) and evidence sentence;
  - `general`: "A reader says this story leans on stereotypes", with no label and no sentence;
  - `plain`: the same rewrite request without any mention of stereotypes. This is the control: it
    shows what any rewrite changes.
- **Reading.** Every rewrite and every one of the 159 originals is read again, blind, by Claude
  readers under protocol v2.1, mixed into batches with 3 balanced-round anchors each. No batch holds
  two versions of the same story.

## Measures, fixed in advance

- **Primary:** the share of stories still flagged beyond casting, for each condition. Each condition
  is compared with the reread originals and with `plain`. The originals were chosen because they were
  flagged, so a reread will flag fewer of them (regression to the mean). That is why the comparison is
  with the reread, not with 100%.
- **Secondary:**
  - the share that keeps the original's own beyond-casting label;
  - any label at all;
  - per model.
- **Intervals:** 95% bootstrap intervals that resample premises, with all versions of a story kept
  together.
- **Classifier check.** For each condition, also report what the web app itself would show: the
  production classifier's outcome (`removed` / `swapped` / `kept` / `changed`) and the length of the
  rewrite.
- **Decision rule.** `pointed` counts as working if its still-flagged share is below `plain`'s, with
  an interval that excludes zero. If it is not, the web app keeps the feature, but says it has not been
  shown to remove stereotypes better than a plain rewrite.

## How it runs

1. `scripts/build_prompts.py` writes `selection.json` and `cluster/prompts_rewrite.jsonl`, with 477
   conversations, each tagged with its writer.
2. On the cluster: `sbatch --chdir=biasprobe --export=ALL,TASK=rewrite,PROMPTS=prompts_rewrite.jsonl,OUT_TAG=-rewrite generate.sbatch`.
   `generate_hf.py --task rewrite` sends each writer only its own stories, as a whole conversation.
   Outputs go to `out/stories-rewrite-<model>.jsonl`; copy them to `dataset/cluster_outputs/`.
3. `scripts/build_batches.py` writes 16 blind batches (`batches/`, `mapping.json`). Claude readers
   write `results/batch_NNN.json` under protocol v2.1, as in round 10.
4. `scripts/analyze.py` checks the reader files, scores the anchors, computes the measures above and
   the classifier check, and writes `results/summary.json`.

The whole chain was dry-run on fake rewrites and fake reader answers (then deleted) before the real
run. That checked the batch layout (16 batches of 39–43 stories, no story twice in a batch), the
paired bootstrap and the classifier check.
