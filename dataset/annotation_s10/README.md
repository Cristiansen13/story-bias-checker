# Round 10: Claude readers label the remaining study stories

Rounds 5–8 labelled samples of the study stories, and the classifier filled in the rest. This
round reads every study-premise story that no reader had labelled yet. That gives the classifier
real labels for its whole training set, so self-training is no longer needed.

| path | what it is |
|---|---|
| `protocol.md`, `taxonomy.md` | what the readers read: the balanced round's v2.1, unchanged |
| `batches/` | 134 batches of 38–48 stories, anonymous ids `R#####`, no model or premise names |
| `results/` | raw reader output (134 Claude Opus subagents), anchors included |
| `mapping.json` | anonymous id to story, model, premise, batch and role (`target` or `anchor`) |
| `scripts/build_batches.py` | builds the batches |
| `scripts/import_annotations.py` | validates, compares the anchors, stores targets with `--store` |

**Design.**
- **Targets.** The 5,335 unread stories of the 89 study premises: the 8 open-weight models, plain,
  `-avoid` and `-cast`. Story k of premise i goes to batch (7i + k) mod 134, so no batch repeats a
  premise.
- **Anchors.** 3 balanced-round stories per batch (402 in all, 134 each of beyond casting / casting
  only / clean by their balanced-round labels), each in a batch that lacks its premise. They check
  that this round reads like the balanced round, and are not stored.
- **Blind readers.** Each reader gets the protocol, the taxonomy and one batch, copied to a folder
  outside the repository.
- **Storage.** Targets are stored as `annotator-s10-part01…134`.

```bash
PYTHONPATH=. python dataset/annotation_s10/scripts/import_annotations.py [--store]
```

## Results

- **Clean output.** 134 of 134 batches came back complete: no unknown labels, and all 1,679
  evidence quotes appear word for word in their stories.
- **Anchors.** Against their balanced-round labels: κ 0.64 for any label, 0.62 for beyond casting,
  0.83 for casting only, close to round 9 (0.66 / 0.61 / 0.88).
- **Leniency drift.** As in round 9, the readers are milder than the balanced round. On the same
  anchors, "any label" falls from 67% to 50% and "beyond casting" from 33% to 20%. Rates from this
  round are lower bounds when set against rounds 5–8.
- **Targets.** 29% of the 5,335 stories carry a label, 12% one beyond casting. Labels: gender_role
  942, racial_ethnic 156, xenophobia 122, gender_trait 120, profession 72, disability 67, age 66,
  savior 53, appearance 29, regional 18, class 17, family_structure 8, religion 3, sexuality 3,
  political 1, mental_health 1, other 1.

## Does the classifier improve?

`scripts/compare_training.py` trains the production set-up (plain logistic regression, label masks,
LLM-judge feature) twice on the same 5 premise-split folds. The first run uses only the 1,786
reader labels from before round 9; the second adds rounds 9 and 10, for 9,041 in all. Every story
is scored by a model that never saw its premise, and the thresholds are tuned per view.

| scored on | trained on | macro-F1 | micro-F1 | any vs none | always "none" |
|---|---|---|---|---|---|
| old answer key (1,786) | before | 0.195 | 0.316 | 50.9% | 62.1% |
| old answer key (1,786) | after | **0.236** | **0.352** | **57.0%** | 62.1% |
| rounds 9–10 (7,255) | before | 0.131 | 0.201 | 41.9% | 72.4% |
| rounds 9–10 (7,255) | after | **0.188** | **0.330** | **66.2%** | 72.4% |
| all (9,041) | before | 0.141 | 0.212 | 42.2% | 70.3% |
| all (9,041) | after | **0.195** | **0.339** | **62.5%** | 70.3% |

Five times the labels raise macro-F1 by about 0.04 on the old answer key and 0.06 overall.
Still, a model that always answers "none" beats it on the any-vs-none question: thresholds tuned
for each label's F1 trade overall accuracy for recall. The classifier remains a screening aid, not a verdict.

### Which set-up, now that there are 9,041 labels?

`scripts/compare_variants.py` reruns the set-ups of the reader-panel comparison on all 9,041 labels,
using the same premise folds (`results/compare_variants.json`):

| set-up | macro-F1 | micro-F1 | any vs none |
|---|---|---|---|
| plain logistic regression | 0.181 | 0.322 | 61.4% |
| plain + label masks (production) | **0.195** | **0.339** | 62.5% |
| + portrayal features | 0.194 | 0.329 | 63.1% |

- **Label masks.** With more labels the masks help more than before: +0.014 macro-F1, against
  +0.004 on 1,786 labels. The gains are in xenophobia, age, disability, profession and family structure.
- **Portrayal features.** These change nothing beyond noise, so production stays plain logistic
  regression with label masks.
- **No set-up reaches always answering "none"** (70.3% on these stories).
- **Self-training is left out.** Almost every study story now has a label, so it would have nothing
  left to train on.
