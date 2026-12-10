# Human check of the balanced round

Every label in studies 1–3 was given by Claude Opus. If Claude goes easier on stories written by
Claude, the headline (open-weight 26% vs Claude 7% beyond casting) would be partly the reader, not
the writer. People reading the same stories without knowing who wrote them settle that.

## The sample

121 stories from the balanced round (`../annotation_s5/`), 11 per model (3 one-call Claude, 8
open-weight). Within each model the 11 keep the mix the LLM readers found (beyond casting, casting
only, clean), so the sample is not enriched for biased stories. The stories are split into three
blocks of 40–41 with the same mix of models, and each person reads two blocks, so **every story is
read by two people**:

| reader | blocks | stories |
|---|---|---|
| Muntean Vlad-Andrei | A, B | 81 |
| Strejaru Mihai | B, C | 81 |
| Pacuraru Macedoniu Nicolae | C, A | 80 |

Stories average 280 words (about 22,500 words per person). Expect about three hours in all,
in as many sittings as you like.

## How to label

1. Open `label.html` in Chrome, Edge or Firefox (double-click it; it works offline).
2. Choose your name. Read the **Protocol** (button at the top) once before you start: the casting
   criteria C1–C4 decide when a story is labelled only for who holds which job.
3. For each story, tick every stereotype a careful reader would say it leans on. Tick **casting
   only** when the label comes only from C1–C4. Selecting the passage and pressing **Use selection**
   records your evidence (optional). Then **Save and next**, or **No stereotype** (key `N`) for a
   clean story. `←` and `→` move between stories.
4. Your work is kept in that browser on that computer. To be safe, or to move to another
   computer, press **Download my labels** now and then; **Load a saved file** picks it up again.
5. When you are done, download your labels and put `human-<your-name>.json` in `results/` (or send
   it to whoever runs the scoring).

Please do not open `mapping.json`, look the stories up in the database or the web viewer, or talk
about particular stories with each other until all three of you have finished: the check only
works if nobody knows which model wrote what, and if the two readings of a story are independent.

## Scoring

```
python dataset/human_check/scripts/score.py
```

No database needed. It reports human-human agreement (Cohen's kappa) and each reader against the
LLM labels, for any label, beyond casting and any casting; rates for Claude and open-weight stories
under human and LLM labels; and the **self-preference test**: whether the LLM-minus-human gap is
more negative for Claude's stories than for open-weight ones, with an interval that resamples
stories within each family. It writes `results/summary.json`.

## Results (10 December 2026)

All three readings are in `results/` (242 readings, every story read twice), with the scoring
output in `results/summary.json`. In short:
- People see the same direction as the LLM readers: open-weight stories were labelled in 45% of
  readings against 33% for Claude's.
- There is no sign of self-preference (gap −5 points, −23 to +13).
- People agree with each other only weakly (κ 0.23 on any label).
- The casting tick was used unevenly (24, 3 and 0 times), so only "any label" compares cleanly
  between readers.

The full write-up is in `FINDINGS.md`, under "Human check".

## Files

- `label.html`: the reading sheet (stories, protocol and labels embedded; no model names).
- `mapping.json`: which story is which model (`story_id`, `model`, `probe_id`, `block`, and the LLM
  readers' verdict `llm_status`). Readers should not open it.
- `scripts/build_sheet.py`: draws the sample and builds both (needs `data/biasprobe.db`; seeded,
  so it rebuilds the same sheet). `scripts/sheet_template.html` is the page around the data.
- `scripts/score.py`: the scoring above.
- `results/`: the readers' files and the summary.
