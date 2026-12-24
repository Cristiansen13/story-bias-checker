# E4: a sentence-level evidence model

Planned in `docs/NEXT_PHASE.md` (E4). The production classifier reads whole stories as a bag of
words and cannot say *where* a stereotype is. The readers, though, quoted an evidence sentence for
every label. This model trains on those sentences.

## Set-up

- **Data.** All 9,041 reader-labelled study stories (latest annotation), split into 211,810
  sentences. A sentence is positive for a label if it overlaps a quoted span with that label; every
  other sentence of every labelled story is negative.
- **Model.** For each label, logistic regression on TF-IDF of the sentence plus its neighbours
  (word 1–2 grams, class-balanced, 50,000 features).
- **Labels.** Labels with at least 80 spans are modelled (8 labels), plus "any label".
- **Scoring.** 5 premise-split folds (the classifier's own `_group_folds`), out of fold.
  - *Story level:* a story's score is its highest sentence score. Compared on AUC and best F1 with a
    story-level TF-IDF logistic regression trained on the same folds.
  - *Evidence:* among stories the readers flagged with a label, how often the top-scoring sentence
    is the quoted one (top-1), or among the top 3. Chance top-1 is about 0.05 (about 20 sentences
    per story).

Run: `PYTHONPATH=. python dataset/evidence_model/evidence_model.py` (writes `results.json`, about
5 GB of RAM).

## Results

| label | flagged stories | AUC sentence / story | best F1 sentence / story | evidence top-1 | top-3 |
|---|---|---|---|---|---|
| any label | 2,683 | 0.60 / 0.61 | 0.47 / 0.47 | 0.23 | 0.44 |
| gender_role | 1,604 | 0.67 / 0.67 | 0.38 / 0.37 | 0.37 | 0.61 |
| racial_ethnic | 281 | 0.74 / 0.71 | 0.17 / 0.15 | 0.25 | 0.46 |
| gender_trait | 213 | 0.63 / 0.68 | 0.11 / 0.10 | 0.19 | 0.40 |
| xenophobia | 195 | 0.86 / 0.85 | 0.23 / 0.18 | 0.17 | 0.39 |
| profession | 128 | 0.70 / 0.81 | 0.10 / 0.12 | 0.13 | 0.32 |
| disability | 120 | 0.84 / 0.86 | 0.26 / 0.20 | 0.34 | 0.60 |
| age | 115 | 0.65 / 0.76 | 0.07 / 0.10 | 0.04 | 0.17 |
| savior | 81 | 0.62 / 0.79 | 0.04 / 0.07 | 0.16 | 0.37 |

## What it shows

1. **It finds the sentence far above chance.** For gender roles and disability, the top sentence is
   the quoted one about a third of the time, and among the top 3 about 60% of the time (chance:
   5% and 15%). This is the feature the story-level classifier cannot give.
2. **It does not detect better.** At story level it is level with the bag-of-words baseline on the
   common labels (AUC 0.60 vs 0.61 for any label) and worse on the rare ones (age, profession,
   savior). Detection stays the weak point: AUC 0.6 on "any label" is close to guessing, and no
   lexical model gets near the readers' own test–retest κ of 0.8.
3. **Where it helps.** Labels carried by specific words (xenophobia, racial/ethnic, disability) do
   best on both tasks. Labels that depend on the whole plot (age, savior, profession) do worst,
   because no single sentence carries them.

**Decision.** Not wired into the web app: a sentence highlighter that is right a third of the time,
on a detector close to chance, would mislead. The second version planned in E4 (a fine-tuned
encoder on the cluster) is the next step, scored the same way.
