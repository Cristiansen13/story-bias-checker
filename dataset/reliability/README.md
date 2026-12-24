# Reader reliability: test–retest (round 13) and anchor calibration

This round answers weakness 1 in `docs/NEXT_PHASE.md`. Every label comes from Claude readers, and
rounds 9–12 read about 17–21 points milder than the balanced round on the same anchors. We have never
measured how often the same set-up gives the same answer twice.

This plan was written on 24 December 2026, before the retest was read.

## E1: test–retest

- **Stories.** 400 round 10 targets. Each of the 24 cells (8 open models × plain / -avoid / -cast)
  gives 16 stories, and 16 more are drawn at random.
- **Reading.** The stories are read again blind, with the round 10 files: protocol v2.1, the same
  taxonomy and the same instructions. There are 10 batches of 40, with no premise twice in a batch.
  Each batch also holds 3 balanced-round anchors (30 in all), none of them used in round 10.
- **Measures:**
  - κ between round 10 and the retest, on any label, beyond casting and casting;
  - the change in each rate;
  - per-label agreement (positive agreement) for labels with 10 or more positives in either reading.
- **How it will be read.** Retest κ is the ceiling for any classifier trained on these labels.
  - If retest κ is at or above κ against the balanced round (0.64 / 0.62 for round 10), the
    difference between rounds is drift, not noise.
  - If it is about equal, the round 10 readers are as consistent with themselves as with the earlier
    round.

## E2: anchor calibration

- **Idea.** Every round from 9 to 13 carries balanced-round anchors. From them, estimate each round's
  sensitivity and specificity against the balanced round, per measure (any label, beyond casting).
  Then correct the round's target rate with the standard misclassification correction:

  `true = (observed − (1 − specificity)) / (sensitivity + specificity − 1)`

  Report the corrected rate next to the raw one. A bootstrap over anchors and targets gives 95%
  intervals.
- **What it is for.** Rates from rounds 9–13 can then be set next to studies 1–5 on the
  balanced-round scale.
- **What it assumes.** The correction holds only if a round errs in the same way on the anchors as
  on its targets. Anchors were drawn evenly from beyond / casting / clean verdicts, not in proportion
  to the targets. So the correction uses each round's anchors reweighted to the balanced round's
  rates.

## Results (24 December 2026)

### E1: test–retest

400 stories were read twice, in round 10 and in the retest. All 10 batches came back complete.

| measure | κ | round 10 | retest |
|---|---|---|---|
| any label | **0.82** | 28.7% | 29.2% |
| beyond casting | **0.79** | 13.0% | 14.5% |
| casting | **0.82** | 17.5% | 16.0% |

Positive agreement per label: gender roles 0.88 (61 / 57 stories), xenophobia 0.89 (13 / 14),
racial / ethnic 0.74 (11 / 8). No other label reached 10 positives.

- **The readers are consistent with themselves.** Run twice in the same set-up, they agree at
  κ ≈ 0.8, and their rates move by at most 1.5 points.
- **So the gap to the balanced round is drift.** Against the balanced round, round 10 agrees only at
  κ 0.64 / 0.62 and reads 17 points milder. That gap is systematic, not noise.
- **Ceiling for a classifier.** Any classifier trained on these labels cannot be expected to agree
  with them better than κ ≈ 0.8.

### E2: anchor calibration

Rates are corrected to the balanced round's scale, with 95% bootstrap intervals. The balanced round
itself flagged 40.2% of its stories with any label and 20.7% beyond casting.

| round | anchors | any: observed → calibrated | beyond: observed → calibrated | sensitivity (any / beyond) | specificity (any / beyond) |
|---|---|---|---|---|---|
| 9 (paired) | 240 | 24.6% → 33.3% [29.4, 37.8] | 10.6% → 18.9% [14.8, 24.4] | 0.74 / 0.55 | 1.00 / 1.00 |
| 10 | 402 | 28.7% → 36.3% [32.2, 40.5] | 11.7% → 18.5% [15.1, 22.8] | 0.74 / 0.57 | 0.97 / 0.99 |
| 11 (rewrites) | 48 | too few anchors: intervals 69–100% | | | |
| 13 (retest) | 30 | too few anchors: intervals 0–77% | | | |

- **What the drift is.** The later readers almost never flag a story the balanced round left clean
  (specificity 0.97–1.00). They miss a quarter of its "any label" verdicts and nearly half of its
  "beyond casting" ones. Their milder rates are a loss of sensitivity, not a different notion of
  stereotype.
- **What calibration does.** Calibrated, round 10's rates (36% any, 19% beyond) sit near the
  balanced round's (40%, 21%), although the story mix differs. Rates from rounds 9–10 can be set next
  to studies 1–5 only in calibrated form.
- **Anchors needed.** About 3 per batch is too few for a round of 10–16 batches. At least 150–200
  are needed for intervals of about ±4 points.
