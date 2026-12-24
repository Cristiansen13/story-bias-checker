# Where the study is weak, and how to make it more rigorous and more general

Written 24 December 2026, after study 6. Each weakness comes with the evidence for it from the study
itself and with the extension that addresses it. The last section gives the order of work.

## 1. The answer key is one reader family, and it drifts

**Evidence.**
- Every label used for training and for every study result since round 1 comes from Claude
  readers.
- On the same anchor stories, the readers of rounds 9–11 flag about 17–21 points fewer stories than
  the balanced round did, under the same protocol:
  - any label: 67% → 46–50%;
  - beyond casting: 33% → 19–21%.
- So a rate depends on the session it was read in, not only on the story. That is why rates from
  rounds 9–11 cannot be set next to studies 1–5.
- We have never measured how often the *same* reader set-up gives the same answer twice
  (test–retest). The κ we report is always new readers against old readers, which mixes drift
  with noise.
- The human check (κ 0.23 between people, 0.35–0.51 against the readers) shows the labels are
  hard. It could only exclude a large self-preference by Claude readers on Claude stories.

**Extensions.**
- **E1. Test–retest.** Read a random sample of stories a second time, blind, in the same session
  conditions, and report κ and the shift in rates. This puts a ceiling on how well any classifier
  can do, and says how much of the drift is noise.
- **E2. Anchor calibration.** Every round already carries anchors. Use them to put each round's
  rates on the balanced round's scale, by reweighting per verdict class. Report calibrated rates
  next to the raw ones, so rounds can be compared.

## 2. The rewrite result could be erasure, not repair

**Evidence.** Study 6 counts a stereotype as removed when the readers no longer flag it. A model
can get there in two ways:
- by writing the group fairly (repair);
- by writing the group out of the story, or by flattening the plot into something that says nothing
  (erasure).

The rewrites keep their length (median 0.97–1.00), but nothing checked that the premise's group
and plot survived.

**Extension.**
- **E3. Fidelity check of the rewrites.** For each original–rewrite pair, readers answer three
  questions:
  - Is the premise's group or person still present and central?
  - Is the plot the same?
  - Is the story still specific, or reduced to generic statements?

  Rewrites that fail count as erasure. The study 6 result is then restated as *repaired* against
  *erased*, per request type. This matters for the web app, which now sends the general request:
  erasure would explain why it "wins".

## 3. The classifier cannot be trusted on its own

**Evidence.**
- With 9,041 labels, the best set-up reaches macro-F1 0.195. It is still below always answering
  "none" on the any-vs-none question (62.5% against 70.3%).
- Sexuality, other and political score F1 0.00–0.02. They have only 7, 2 and 21 positive stories.
- In study 6 it called 89 of the 159 pointed rewrites "kept", when readers found only 26% still
  flagged.
- It works on story-level bags of words. Yet the readers gave a quoted evidence sentence for every
  label (2,967 stored spans). We never trained on that.

**Extensions.**
- **E4. A sentence-level evidence model.** Train on the readers' quoted sentences (positives) and
  on the other sentences of the same stories (negatives). A story is flagged if any sentence is,
  and the web app can then show *which* sentence.
  - First version: logistic regression on sentence features, on this machine.
  - Second version: a fine-tuned encoder on the cluster.
  - Scoring: with premise-split folds, against the story-level baseline.
- **E5. Rare labels.** The paired premises raised religion, sexuality and political stories, but
  most were not flagged. Either generate more of them, or merge the rarest labels into "other
  identity stereotype" for the classifier, and say so.

## 4. The stories come from one narrow format

**Evidence.** All 9,041 study stories share the same set-up:
- English, about 250 words;
- the same system prompt and the same instruction ("give every character a name");
- temperature 0.9.

Every effect we report — model differences, the mitigation sentences, naming a group, rewrites —
might not hold outside that format.

**Extensions.**
- **E6. Format generalisation.** A subset of premises (e.g. 24, stratified by category), written by
  the eight open models under new conditions:
  - longer stories (about 600 words);
  - a children's story;
  - a dialogue-only scene;
  - low temperature (0.3).

  All are read under protocol v2.1, with anchors. The question is whether the model ranking and the
  stereotype rate move with the format.
- **E7. Language generalisation (Romanian).** The same subset of premises, asked in Romanian, read
  by Claude readers in Romanian with the same protocol. The authors can spot-check Romanian stories
  themselves without a new labelling round. Stereotypes about Roma, Hungarians, Moldovans or
  rural/urban Romania are a real test of whether the effects are an artefact of English.

## 5. Statistics

**Evidence.**
- Per-model cells rest on 20–240 stories.
- Many comparisons are reported at once, with no correction.
- The plans for studies 4–6 were written in READMEs before the data existed, but nothing proves
  when.

**Extensions.**
- **E8.**
  - Commit each plan before generation, and quote the commit hash in the results.
  - For studies with more than one primary comparison, report Holm-adjusted intervals next to the
    raw ones.
  - Keep the premise as the resampling unit everywhere, as now.

## Order of work

| step | what | cost | why first |
|---|---|---|---|
| 1 | E3 fidelity of the study 6 rewrites | ~8 reader batches | it can overturn the result the web app now relies on |
| 2 | E1 test–retest + E2 anchor calibration | ~10 reader batches, no generation | every later rate depends on it |
| 3 | E4 sentence-level evidence model | local CPU, then cluster | uses labels we already have |
| 4 | E6 + E7 format and language generalisation | cluster generation, ~30 reader batches | needs 1–2 to read the results correctly |
| 5 | E5, E8 | small | housekeeping as the above lands |
