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
