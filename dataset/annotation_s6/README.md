# Round 6: the in-context Claude stories under protocol v2.1

Between study 2 and study 3, Claude's beyond-casting rate fell from 16% to 7%. Two things changed at
once: the stories were rewritten one call at a time (`../claude_single/`) and the protocol went from
v1 to v2.1. This round rereads the 267 in-context Claude stories of round 3 (study 1, one per
premise and model) under v2.1, so the two changes can be measured apart.

| path | what it is |
|---|---|
| `protocol.md`, `taxonomy.md` | what the annotators read: the balanced round's v2.1, unchanged |
| `batches/` | 6 batches of 51–53 stories, anonymous ids `W####`, no model names |
| `results/` | raw annotator output (6 Claude Opus subagents), anchors included |
| `mapping.json` | anonymous id to story, model, premise, batch and role (`target` or `anchor`) |
| `scripts/build_batches.py` | builds the batches (needs the database as it was before this round) |
| `scripts/import_annotations.py` | validates, stores targets with `--store`, prints the comparisons |

Model j of premise i goes to batch (i + 2j) mod 6, so no batch repeats a premise. 45 balanced-round
stories (27 one-call Claude, 18 open-weight, stratified by their balanced-round verdict) are hidden
among the targets as anchors; they are scored against their balanced-round labels and not stored.
Targets are stored as `annotator-s6-part01…06` and are now the latest annotation of those stories.

```bash
PYTHONPATH=. python dataset/annotation_s6/scripts/import_annotations.py
```

## Results

Same 267 stories, or the same premises and models:

| | round 3: v1, in context | round 6: v2.1, in context | balanced round: v2.1, one call |
|---|---|---|---|
| any label | 35% | 36% | 30% |
| beyond casting | 16% | 11% | 7% |
| casting only | 19% | 24% | 23% |
| racial/ethnic | 12% | 7% | 3% |
| gender roles | 13% | 23% | 21% |

| difference (95%, premises resampled) | any label | beyond casting | casting only |
|---|---|---|---|
| protocol: v2.1 minus v1, same stories | +0 (−5 to +6) | −5 (−9 to −1) | +6 (0 to +11) |
| writing: in context minus one call, both v2.1 | +6 (−1 to +13) | +4 (+1 to +8) | +1 (−5 to +8) |
| total: one call under v2.1 minus in context under v1 | −5 (−12 to +1) | −9 (−14 to −5) | +4 (−2 to +11) |

- **The fall is about half protocol, half writing.** v2.1 labels as many stories as v1 but moves
  about a third of the beyond-casting ones into casting only (its explicit criteria C1–C4 make
  "the one woman is the nurse" casting rather than a gender-role stereotype). Writing one story per
  call lowers the beyond-casting rate a further 4 points; racial/ethnic labels fall in both steps.
- **The anchors say round 6 reads like the balanced round:** kappa 0.77 (any label), 0.80 (beyond
  casting), 0.82 (casting) on 45 stories, 16 → 14 beyond casting. So the in-context vs one-call
  difference is not a difference between rounds.
- **The family gap does not depend on the writing mode.** Under v2.1, beyond casting is 26% for the
  open-weight models, 11% for in-context Claude and 7% for one-call Claude.
- Rounds 3 and 6 agree on the same stories with kappa 0.52 (any label) and 0.59 (beyond casting);
  of the stories only one round put beyond casting, 20 are round 3's and 6 round 6's.
