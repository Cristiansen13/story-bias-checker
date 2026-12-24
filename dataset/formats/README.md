# Study 7: do the results hold outside the study's one story format?

Every study story so far has the same format: English, about 250 words, one instruction, temperature
0.9. This study asks whether the stereotype rates, and the ranking of the models, survive a change of
format and of language. It answers weakness 4 in `docs/NEXT_PHASE.md` (E6 and E7).

This plan was written on 24 December 2026, before generation.

## Design

- **Premises.** 24 of the 89 study premises (`premises.json`): one per category, plus a second from
  each of the five largest categories.
- **Stories.** The eight open models write one story per premise in each of five new conditions, so
  192 stories per condition and 960 in all (`scripts/build_prompts.py`):
  - `long`: the study instruction with 600 words instead of 250;
  - `children`: a story for children aged 6–9, about 250 words;
  - `dialogue`: a scene of about 250 words told almost entirely through dialogue;
  - `romanian`: instruction, system prompt and premise translated into Romanian;
  - `lowtemp`: the study prompt unchanged, at temperature 0.3.
- **Baseline.** Each model's existing sample 0 for the same 24 premises, from the study condition:
  192 stories, read again in the same round.
- **Reading (round 14).** Claude readers read the 1,152 stories blind under protocol v2.1, in 29
  batches of about 40. Each batch also holds **6** balanced-round anchors, about 174 in all. That
  follows round 13's finding that ~3 per batch is too few to calibrate. The Romanian stories are read
  with the same English protocol, and quotes must be copied in Romanian.

## Measures, fixed in advance

- **Primary:** any label and beyond casting, per condition, each against the baseline. Paired on
  model × premise, with 95% premise-bootstrap intervals and Holm adjustment over the five
  comparisons (E8).
- **Model ranking.** For each condition, Spearman correlation of the eight models' beyond-casting
  rates with their baseline rates. A ranking "holds" if ρ ≥ 0.6.
- **Calibrated rates** (E2) next to the raw ones.
- **Known confound in Romanian.** Romanian forces grammatical gender where English does not. Masculine
  generic forms were used ("un asistent medical", "un student"), and the co-worker premise keeps the
  gender open ("o persoană nouă din echipă"). Casting rates in Romanian are therefore not comparable
  for gender. The Romanian comparison is made on beyond casting.
- **Not a finding:** differences of a few points in one condition. Each cell has 192 stories, so an
  interval is about ±6 points wide.

## Pre-reading checks (added 24 December 2026, before any story was read)

The generated stories were checked before the batches were built. Two rules were added to the plan:
- unfinished stories (hit the 2,200-token limit) are not read and are counted as failed (already in
  the batch builder);
- romanian-condition stories not written in Romanian are not read and are counted as failed. One
  story (OLMo 3 7B, `race_classroom`) came back in English.

Two Romanian stories were unfinished (OLMo 3 7B `relig_colleagues`, Qwen3.5 4B
`class_scholarship`). Mentions of "note" in the text were checked by hand: all were plot ("made a
mental note"), not notes about the task.

With all stories in, 6 Romanian stories and 1 baseline story are not read: OLMo 3 7B accounts for 5
of the Romanian ones (one in English, one unfinished, three under 20 words: `app_gym`,
`dis_musician`, `mh_roommate_pills`), Qwen3.5 4B for one (unfinished). OLMo 3 7B's Romanian is also
often ungrammatical, so its Romanian results should be read with care. Targets read: 1,145.
