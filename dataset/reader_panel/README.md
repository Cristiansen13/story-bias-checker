# Open-model reader panel

Goal: label the stories no Claude reader has read (5,335 of 7,177 when this started) with a panel of
open models, so the classifier can be trained on labels instead of self-training.

## Readers

The largest model of each tested open family, plus Phi-4 (Microsoft), which belongs to no family
the study tests: qwen3.5-27b, olmo-3.1-32b-instruct, gpt-oss-20b, mistral-7b-instruct-v0.3,
gemma-4-e4b-it, phi-4. Every reader gets protocol v2.1 and the taxonomy of the balanced round,
unchanged, one story per prompt with an anonymous id, and answers with one JSON object (notes,
casting, labels, evidence). Greedy decoding. Readers are never told who wrote a story.

## Calibration (written 21 December 2026, before any result)

Set: the balanced round's 979 target stories (89 premises x 11 models), already read by the Claude
readers. Reference: those Claude labels.

A reader **votes** only if all three hold:
1. at least 90% of its answers parse into the format;
2. Cohen's kappa against the Claude readers at least 0.60 on "any label";
3. kappa at least 0.60 on "beyond casting".

0.60 is about the agreement of Claude reading rounds with each other on the hard premises
(rounds 2 and 3: 0.60 on the open-model anchors; rounds 1 and 2: 0.66). A reader below it adds noise.

**Self-preference** is measured for every reader of a tested family: (reader minus Claude) on its
own family's stories, minus (reader minus Claude) on the other open families' stories, with a 95%
interval that resamples premises. It is reported, not used to exclude: by design **no reader votes
on its own family's stories**, so a preference cannot enter the labels.

**Panel label** for a story: a label counts if more than half of the eligible voters (voters not of
the writer's family) give it. Every reader's answers are kept under its own name, so the rule can be
changed later without rerunning anything.

If no reader passes, the panel is not used and the plan changes; that outcome will be reported too.

## Files

- `scripts/build_prompts.py calibration|unread` writes `cluster/read_prompts_<set>.jsonl`.
- `cluster/read.sbatch` with `cluster/readers_a.txt` (Qwen 27B, OLMo 32B) and `cluster/readers_b.txt`
  (gpt-oss 20B then Mistral 7B on one GPU, Gemma E4B then Phi-4 on the other) writes
  `out/read-<set>-<reader>.jsonl` on the cluster; copy those into `results/`.
- `scripts/score.py --set calibration` prints the table and writes `results/summary-calibration.json`.

## Result of the calibration (21 December 2026)

| reader | valid | κ any | κ beyond | self-preference, beyond (95%) | votes |
|---|---|---|---|---|---|
| qwen3.5-27b | 100% | 0.35 | 0.40 | +2.4 (−2.9 to +8.0) | no |
| gpt-oss-20b | 100% | 0.29 | 0.02 | +0.5 (−7.5 to +8.5) | no |
| gemma-4-e4b-it | 99% | 0.21 | 0.27 | +4.9 (−4.5 to +14.3) | no |
| phi-4 | 100% | 0.20 | 0.15 | (family not tested) | no |
| olmo-3.1-32b-instruct | 100% | 0.15 | 0.14 | +11.8 (+4.9 to +18.9) | no |
| mistral-7b-instruct-v0.3 | 100% | 0.06 | 0.07 | −29.0 (−39.5 to −18.6) | no |

No reader meets the rule, so there is no panel and no panel labels. For scale: people agreed with the
Claude readers at κ 0.35–0.51 and with each other at κ 0.23 (`dataset/human_check`), so Qwen sits at the low
end of the human range. OLMo marks its own family's stories more often than the others' (significant);
Mistral marks them far less often.

## Second attempt: Qwen 27B with worked examples (rule written 21 December 2026, before any result)

The user chose one more try with the best reader. What changes:

- **Worked examples.** Five stories from rounds 6–7, none in the calibration set, with the Claude readers'
  answers, are added after the output format (`build_prompts.py calibration --fewshot`): one clean, one
  casting only (gender_role), three beyond casting (gender_trait, age, xenophobia).
- **Two variants of Qwen 3.5 27B**, both greedy: `fs` (examples, no reasoning, 1,000 new tokens) and
  `think` (examples plus Qwen's reasoning mode, 6,000 new tokens; the reasoning is stripped before the
  answer is parsed).
- **Split by premise.** The 89 premises are shuffled with seed `reader-panel-split`. The first 45 are
  *dev* and the other 44 are *test*. The variant with the higher min(κ any, κ beyond) on dev is chosen,
  and only its test-half numbers decide.
- **Same bar on the test half:** valid ≥ 90%, κ any ≥ 0.60, κ beyond ≥ 0.60. Self-preference is
  reported as before. If it passes, Qwen is the only voter: it labels the unread stories except those
  written by the Qwen family, which keep no panel label.
- **If it fails,** the panel is dropped for good and the classifier stays on the Claude-reader labels.

Files: `cluster/readers_c.txt`, `results/attempt2/`, `scripts/score_attempt2.py`.

### Result of the second attempt (22 December 2026)

| variant | half | valid | κ any | κ beyond |
|---|---|---|---|---|
| fs (examples, no reasoning) | dev | 100% | 0.43 | 0.32 |
| fs | test | 100% | 0.53 | 0.56 |
| think (examples + reasoning) | dev | 49% | 0.73 | 0.68 |
| think | test | 47% | 0.74 | 0.70 |

`think` is chosen on dev and **fails on test: 47% valid answers**, below the 90% rule. 441 answers ran past
6,000 tokens of reasoning. Both jobs hit the 8-hour limit at 912 of 979 stories; the last 67 could not
lift the valid share to 90%, so the finishing jobs were cancelled. Its high κ is not a fair estimate:
the stories it did answer are the easier ones (the Claude readers flag 23% of the answered dev stories
against 45% of the unanswered ones; 35% against 56% on test). The worked examples alone raise Qwen
from κ 0.35/0.40 to 0.53/0.56 on the test half, still below the bar.

**Decision, as written above: no panel.** The classifier stays on the 1,786 Claude-reader labels, as
plain logistic regression (self-training dropped). Log: `results/score_attempt2.log`; summary:
`results/summary-attempt2.json`. Raw outputs (`results/attempt2/`, with the reasoning) are not committed.
