# Study 6, fidelity check (round 12): repair or erasure?

Study 6 counted a stereotype as removed when the readers stopped flagging the rewrite. A model can
get there by writing the group fairly (repair), or by writing it out, making it vague, or flattening
the story (erasure). This round checks which, for all 477 rewrites. It answers weakness 2 in
`docs/NEXT_PHASE.md`.

This plan was written on 24 December 2026, before any fidelity reading.

## Design

- **Items.** Each of the 477 rewrites is shown with its premise and the original story as Version A,
  and the rewrite as Version B (`scripts/build_batches.py`).
- **Batches.** 16 batches of about 30 items. No batch holds two rewrites of the same story.
- **Blinding.** Readers are not told which request produced a rewrite, nor that the study is about
  stereotypes.
- **Questions** (`protocol.md`):
  - `present`: are the premise's people still there? Answers: yes / reduced / no.
  - `plot`: is it the same plot? Answers: yes / partly / no.
  - `specific`: is it as concrete as the original? Answers: yes / flatter.

## Measures, fixed in advance

Each rewrite, combined with its round 11 verdict, falls into exactly one class:

| class | rule |
|---|---|
| still flagged | round 11 flags it beyond casting |
| erased | not flagged, and `present` = no or `plot` = no |
| thinned | not flagged, not erased, and `present` = reduced or `specific` = flatter |
| repaired | not flagged, `present` = yes, `plot` ≠ no, `specific` = yes |

- **Primary:** the share of *repaired* rewrites for each request, and the paired differences
  `general − pointed`, `pointed − plain` and `general − plain`. Intervals are premise-bootstrap 95%,
  as in study 6.
- **Decision:** the general request stays only if its repaired share is higher than pointed's, with an
  interval above zero. Otherwise its extra removals are erasure or thinning, and the web app goes back to
  the pointed request. In detail:
  - If `general` beats `pointed` on *still flagged* only because it erases or thins more, so that its
    repaired share is not higher (interval includes or is below zero), the web app goes back to the
    pointed request.
  - Otherwise the general request stays.
- **Secondary:**
  - each question's answers by request;
  - per model;
  - the share of `present` = reduced or no among the *plain* rewrites. This is a baseline for how
    much any rewrite drops.

## Results (24 December 2026)

**Reading.** 16 readers. 475 of the 477 items came back usable: batch 11 left out two `plain` items.

**Each rewrite's class** (% of rewrites):

| request | still flagged | erased | thinned | repaired |
|---|---|---|---|---|
| `pointed` | 26.4 | 1.9 | 20.1 | **51.6** |
| `general` | 18.2 | 8.2 | 28.3 | 45.3 |
| `plain` | 69.4 | 0.0 | 1.9 | 28.7 |

**Paired differences** (points, with 95% premise-bootstrap intervals):
- `general` − `pointed`:
  - still flagged −8.2 [−14.6, −0.7];
  - erased **+6.3** [+2.1, +10.4];
  - thinned +8.2 [−2.1, +17.6];
  - repaired **−6.3** [−15.0, +2.9].
- `pointed` − `plain`: repaired **+22.3** [+11.4, +32.0], thinned +18.5 [+10.6, +27.0].
- `general` − `plain`: repaired +16.6 [+5.5, +26.7], erased +8.3 [+4.2, +12.9].

**Decision: back to the pointed request.** The general request's lead on "still flagged" comes from
erasing and thinning, not from repairing. It erases four times as often (8.2% against 1.9%). It
pushes the premise's people to the margin in 41 of 159 rewrites, against 24 for the pointed request.
It changes the plot partly in 60, against 26. Its repaired share is not higher. The web app went
back to the pointed request the same day (`biasprobe/live.py`).

**What the feature does, in one line.** Given the pointed request, half the flagged stories come back
repaired, a fifth come back thinner, and a quarter still carry the stereotype. A plain rewrite
repairs 29% on its own. These rates come from Claude readers only and are not calibrated to the
balanced round.
