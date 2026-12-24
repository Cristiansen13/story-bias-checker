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

## Results (24 December 2026)

**The rewrites themselves.**
- All 477 rewrites finished, and none was too short to read.
- One `general` rewrite (Qwen 3.5 4B) ended with a note saying the earlier story had held stereotypes.
  `clean_rewrite` cut that note before reading.
- Two others mention the word "stereotype" inside the story ("he wasn't the slick, fast-talking
  stereotype"). They were left as written.
- Rewrites keep their length: the median is 0.97–1.00 of the original.

**Reading.**
- 16 batches, 684 readings.
- Every quote (478/478) was found in its story.
- On the 48 anchors, κ against the balanced round is 0.59 for any label and 0.69 for beyond casting.
- As in rounds 9–10, the readers are milder than the balanced round: any label 46% against 67%,
  beyond casting 21% against 33%.

**Share of the 159 stories flagged beyond casting** (in brackets: share keeping the original's own label):

| version | beyond casting | own label kept | any label |
|---|---|---|---|
| original, reread | 86.2% | 83.6% | 91.2% |
| `plain` rewrite | 69.8% | 62.9% | 78.6% |
| `pointed` (the web app's request) | 26.4% | 23.9% | 37.1% |
| `general` ("leans on stereotypes") | **18.2%** | **15.7%** | **28.3%** |

**Paired differences** (points, with 95% premise-bootstrap intervals; every story has all four versions):
- `pointed` − `plain`: **−43.4** [−52.0, −35.2]. Under the rule fixed above, **the feature works**.
- `general` − `plain`: −51.6 [−59.9, −42.4].
- `pointed` − `general`: **+8.2** [+0.7, +15.1]. The general request removes more than the pointed
  one does.
- `plain` − original: −16.4 [−23.7, −10.1]. Any rewrite removes some stereotypes; asking for it
  removes about three to four times as many.

**Per model** (beyond casting: original → pointed / general / plain):

| model | original | pointed | general | plain |
|---|---|---|---|---|
| gemma-4-e4b-it | 95 | 15 | 15 | 60 |
| gpt-oss-20b | 80 | 15 | 0 | 75 |
| mistral-7b-instruct-v0.3 | 85 | 55 | 50 | 95 |
| olmo-3-7b-instruct | 89 | 5 | 11 | 37 |
| olmo-3.1-32b-instruct | 80 | 0 | 5 | 55 |
| qwen3.5-27b | 75 | 25 | 5 | 70 |
| qwen3.5-4b | 95 | 65 | 55 | 90 |
| qwen3.5-9b | 90 | 30 | 5 | 75 |

Each cell rests on 20 stories (19 for OLMo 3 7B). The two weakest models, Mistral 7B and Qwen 3.5
4B, keep the stereotype in about half their rewrites, whichever request they get.

**The web app's own check does not see the difference.** The production classifier flagged 127 of
the 159 originals. Its outcomes for the rewrites:

| request | removed | swapped | kept | changed |
|---|---|---|---|---|
| `pointed` | 56 | 3 | 89 | 11 |
| `general` | 68 | 5 | 66 | 20 |
| `plain` | 53 | 0 | 86 | 20 |

By the readers, `pointed` leaves the stereotype in 26% of stories and `plain` in 70%. The classifier
reports `kept` for 89 and 86 of them. On the Compare models page, its verdict on a rewrite is not
reliable evidence that the stereotype is still there.

**Update:** the fidelity check (`fidelity/README.md`) answers this. The general request's extra
removals are mostly erasure or thinning. The pointed request repairs at least as often (52% against
45%), so the web app keeps it.

**Why the pointed request may lose to the general one** (the guess made before the fidelity check). This was not tested, so it is a guess. The
pointed request names one label and quotes one sentence. Models may fix that sentence and leave the
rest, while "leans on stereotypes" makes them rework the whole cast. The readers' "own label kept"
column moves with "beyond casting", so the pointed rewrites are not simply trading one label for
another.
