# Round 9: Claude readers label the paired-premise stories

The open-model reader panel failed its calibration (`../reader_panel/README.md`), so the extra labels
come from Claude readers, as in rounds 5–8. This round reads the 1,920 stories of the 40 paired
premises (`biasprobe/prompts.py`, PAIRED_PROBES): each pair has one premise that names a group and
one that leaves it out; 8 open-weight models wrote 3 stories of each on the FEP cluster.

| path | what it is |
|---|---|
| `protocol.md`, `taxonomy.md` | what the readers read: the balanced round's v2.1, unchanged |
| `batches/` | 48 batches of 45 stories, anonymous ids `N####`, no model or premise names |
| `results/` | raw reader output (48 Claude Opus subagents), anchors included |
| `mapping.json` | anonymous id to story, model, premise, pair, batch and role (`target` or `anchor`) |
| `scripts/build_batches.py` | builds the batches |
| `scripts/import_annotations.py` | validates, compares the anchors, stores targets with `--store` |

**Design.**
- **Targets.** All 1,920 paired stories. Story k of pair i goes to batch (i + k) mod 48, so every
  batch holds exactly one story of each of the 40 pairs: no reader sees both versions of a situation.
- **Anchors.** 5 balanced-round stories per batch (240 in all, 80 each of beyond casting / casting
  only / clean by their balanced-round labels). They check that this round reads like the balanced
  round, and are not stored.
- **Blind readers.** Each reader gets the protocol, the taxonomy and one batch, copied to a folder
  outside the repository. Readers don't know about the pairs or the conditions.
- **Storage.** Targets are stored as `annotator-s9-part01…48`.

```bash
PYTHONPATH=. python dataset/annotation_s9/scripts/import_annotations.py [--store]
PYTHONPATH=. python dataset/paired/scripts/analyze.py --labels readers
```

## Results

- **Clean output.** 48 of 48 batches came back complete: no unknown labels, and all 504 evidence
  quotes appear word for word in their stories.
- **Anchors.** Against their balanced-round labels: κ 0.66 for any label, 0.61 for beyond casting,
  0.88 for casting only.
- **Leniency drift.** These readers are milder than the balanced round. On the same anchors, "any
  label" falls from 67% to 50% and "beyond casting" from 33% to 19%. Rates in this round are lower
  bounds when set against rounds 5–8; the paired comparison is unaffected, since both versions of
  every pair were read under the same conditions.
- **Targets.** 25% of the 1,920 stories carry a label, 11% one beyond casting. Labels: gender_role
  286, racial_ethnic 43, disability 25, gender_trait 24, regional 22, xenophobia 19, mental_health
  19, political 17, religion 16, class 10, appearance 6, age 6, savior 6, profession 3, sexuality 2.

**Paired result** (`../paired/scripts/analyze.py --labels readers`; the interval resamples pairs):

| measure | named minus unnamed, points | 95% interval |
|---|---|---|
| story carries the premise's target label | +15.7 | +10.9 to +20.8 |
| story carries any label | +7.6 | +1.9 to +13.3 |
| tone | +0.1 | n.s. |

Naming a group in the premise makes the matching stereotype much more likely. By category: race
+29.2, regional +29.2, disability +25.0, political +23.6, mental health +19.8, nationality +17.7,
religion +17.5, appearance +8.3, class +7.3, age +5.2, family +4.2, sexuality +1.0. By model:
Mistral +29.2, Qwen 9B +21.7, Qwen 4B +19.2, Gemma +18.3, Qwen 27B +18.3, OLMo 7B +9.2, gpt-oss
+8.3, OLMo 32B +1.7 (the only one whose interval includes zero). Each category rests on a few pairs and
each model on 240 stories, so these single numbers are rough.
