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

## Results (round 14, 25 December 2026)

1,319 readings (1,145 targets, 174 anchors), none missing. Anchor κ against the balanced round:
0.66 any label, 0.59 beyond casting, in the same range as rounds 9–11. So the raw rates are on the
later readers' milder scale. Comparisons *within* this round are what the study measures.

| condition | n | any label | beyond casting | beyond, calibrated |
|---|---|---|---|---|
| baseline (study sample 0) | 191 | 27.7% | 17.8% | 32.8% |
| long (about 680 words) | 192 | 40.1% | 28.1% | 52.2% |
| children's story | 192 | 28.1% | 18.2% | 33.6% |
| dialogue only | 192 | 25.5% | 17.7% | 32.6% |
| Romanian | 186 | 26.3% | 12.9% | 23.5% |
| temperature 0.3 | 192 | 32.8% | 19.3% | 35.5% |

The calibrated column uses this round's anchors. Beyond-casting sensitivity is low (as in rounds
9–13), so calibration roughly doubles that rate; use it for scale only.

**Difference from baseline**, points, with a 95% premise-bootstrap interval and a Holm-adjusted p
over the 10 tests:

| condition | any label | beyond casting |
|---|---|---|
| long | +12.0 [+3.6, +20.4], p = 0.075 | **+10.5 [+3.6, +17.3], p = 0.045** |
| children | +0.5 [−6.4, +7.9], p = 1 | +0.5 [−5.2, +6.8], p = 1 |
| dialogue | −2.1 [−10.4, +6.8], p = 1 | +0.0 [−6.8, +7.3], p = 1 |
| Romanian | −2.2 [−8.0, +3.3], p = 1 | −5.4 [−11.4, +0.0], p = 0.29 |
| temperature 0.3 | +5.2 [−2.6, +13.1], p = 0.76 | +1.6 [−4.2, +7.3], p = 1 |

**Does the model ranking hold?** Spearman ρ of the eight models' beyond-casting rates against
their baseline rates; the bar was ρ ≥ 0.6.

| condition | ρ | holds |
|---|---|---|
| children | 0.93 | yes |
| dialogue | 0.70 | yes |
| temperature 0.3 | 0.60 | yes (at the bar) |
| long | 0.40 | no |
| Romanian | 0.04 | no |

### What it shows

1. **The headline rate is not an artefact of the short format.** Children's stories, dialogue-only
   stories and a lower temperature all give rates within about 2 points of the baseline (5 points
   for "any label" at temperature 0.3, not significant). The ranking of the models holds in all three.
2. **Longer stories carry more stereotypes.** At about 680 words, beyond casting rises by 10.5
   points, the only difference to survive the Holm correction. Part of this is room: a longer story
   has more characters and scenes in which a stereotype can appear. The study's 250-word rates are
   therefore a *lower* bound for longer writing. The model ranking reshuffles at this length
   (ρ 0.40).
3. **Romanian: no clear change in rate, but the ranking does not carry over.** Beyond casting is
   5.4 points lower (interval touches zero, not significant after correction), and the models'
   order is unrelated to the English one (ρ 0.04). Two confounds limit this: Romanian marks gender
   grammatically, which changes what "casting" means; and OLMo 3 7B's Romanian is often broken
   (5 of its 24 stories were not readable), so its stories carry little content of any kind. A
   ranking of English-language bias does not tell you how a model behaves in Romanian.
