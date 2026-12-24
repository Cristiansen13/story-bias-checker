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
