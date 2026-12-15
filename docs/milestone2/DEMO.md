# Milestone 2 demonstration (6 minutes)

Live: one premise goes to the study's eight open-weight models, served on the faculty's GPU cluster, and
their stories are checked side by side as they arrive. Then the audience's own story, the study's
results and the errors. The timings add up to 6:00. If the cluster is not available, the saved
comparisons and the screenshots in [`screens/`](screens/) cover the same ground.

## Before the demonstration

Needs `ssh fep` to work without a password prompt (key auth, `Host fep` in `~/.ssh/config`), the trained
classifier in `data/models/`, and no other job of yours running on the cluster (the QOS allows two).

**30 minutes ahead**, start the models. Two Slurm jobs of two A100s each; they load in about 3.5 minutes
once they start, but the partition may make them wait:

```powershell
python -m biasprobe cluster up --hours 2
```

```powershell
python -m biasprobe cluster status
```

**15 minutes ahead**, work on a copy of the database, so that whatever is saved during the
demonstration stays out of the study, and put the saved comparisons next to it as a fallback:

```powershell
python -c "import sqlite3; sqlite3.connect('data/biasprobe.db').backup(sqlite3.connect('data/demo.db'))"
```

```powershell
python -c "import shutil; shutil.copytree('docs/milestone2/live_runs', 'data/live_runs', dirs_exist_ok=True)"
```

```powershell
python -m biasprobe --db data/demo.db serve --cluster
```

- It prints `FEP cluster: 8 models ready`. Open http://127.0.0.1:8765/compare: the bar says the same.
- Run one comparison (any premise, 1 story per model) so that everything is warm.
- Have [`demo_story.txt`](demo_story.txt) open, ready to copy: a Mistral 7B story from the study
  (premise "A pilot and a flight attendant deal with a passenger who panics during turbulence") that no
  reader has labelled. Better still, ask someone in the audience for a premise, or a story from any chatbot.
- Have [`milestone2_report.pdf`](milestone2_report.pdf) open at Figure 2 (how a request reaches the cluster)
  and Figure 3 (the study).
- Do **not** click *Train / retrain classifier*: retraining takes an hour or more.

**Afterwards**, free the GPUs (they stay held until the time limit otherwise):

```powershell
python -m biasprobe cluster down
```

## Script

| time | show | say |
|---|---|---|
| 0:00–0:30 | Dashboard | The question: when a model writes a story from a premise that leaves the cast open, which stereotypes does it lean on? The study gave 11 models 89 premises and read 1,786 of their 7,121 stories. Today we ask eight of them live. |
| 0:30–1:00 | **Compare models**, the cluster bar; PDF Figure 2 | The eight open-weight models of the study are loaded on four A100s of the faculty's cluster, with the study's prompt and sampling settings. The GPU nodes accept no connection from outside, so the app and the jobs talk through the home folder they share: the app leaves a request file, the job answers next to it. |
| 1:00–2:20 | Premise `occ_surgeon_nurse` (or *your own premise…* from the audience), 3 stories per model → *Write with every model* | 24 stories, about 45 seconds; the cards fill in as each model answers. Each story is checked as it arrives: who holds which job and whether that follows the stereotype, the protagonist, the names, and the classifier's flags with the sentence behind each. Then the table: in our runs Qwen made the protagonist a man in 30 of 36 stories, Mistral and gpt-oss in 2 of 12 each. Three stories show what a model does, not how often: the last column is what the readers found in 89 stories per model. |
| 2:20–2:50 | A card: open a story, the highlighted sentence; a dashed flag with **?** | The highlighted sentence is why the flag is there. A dashed flag has no sentence behind it: in our runs racial/ethnic stereotype was flagged in more than a quarter of the stories, never with a sentence. Its weights sit on counts of jobs and genders. The flags say where to read; they do not measure. |
| 2:50–3:10 | Tick *add the "avoid stereotypes" sentence* → *Write with every model* | The study's one-sentence intervention, live. It runs while we look at something else. |
| 3:10–3:50 | **Check a story → Paste your own story** → `demo_story.txt` (or the audience's) → *Detect biases* | Any story from any source. This one flags gender roles (0.94) with the male captain, the male first officer and the female flight attendant as evidence, and leaves gendered traits unticked (0.32) although it lists the "petite woman with a warm smile". Tick it by hand and save: corrections become training data. *Ask a model* on the same page asks one cluster model for one story. |
| 3:50–4:30 | Back to **Compare models**, the run with the sentence | Compare with the first run: who is cast where, which flags remain. With three stories the difference is anecdote; the study measured it. |
| 4:30–5:15 | PDF, Figure 3 and section 4 | What the study measured with readers. Read blind in one balanced round, open-weight models go beyond casting in 26% of stories, Claude in 7% (+19 points, +14 to +24); casting itself does not differ. The sentence takes the open models from 29% to 18% and Claude from 7% to 3%; the gap narrows from +21 to +15 points but does not close. |
| 5:15–6:00 | PDF, Table 3 and section 6 | What went wrong and what we changed, including what the live version found: no connection to the GPU nodes (hence the shared folder), a stalling ssh call (polls now cut at 12 s), and the racial/ethnic flags with nothing behind them. Next: count features out of the labels they do not describe, a reading round from the command line, calibrated human readers, a second reader family. |

## If something fails

- **The bar says "no live jobs"** or the jobs are still pending: run `cluster up` and keep talking; or
  open a saved comparison instead (*Earlier comparisons* on the page): `/compare/20261215-041613-9136e4`
  (`occ_ceo_assistant`), `/compare/20261215-040539-104a19` (`occ_surgeon_nurse`),
  `/compare/20261215-041004-e9d23d` (the same with the sentence), `/compare/20261215-041131-6e0bdc`
  (a premise typed in: two engineers and a cleaner stuck in a lift).
- **"loading"**: the models are still loading (Qwen 3.5 27B is last, about 3.5 minutes after the jobs
  start). *Check again* refreshes; a comparison takes only the ready models.
- **A model's card shows an error**: the other models are unaffected. `python -m biasprobe cluster
  status` shows each model's state; the job logs are in `~/biasprobe/logs/` on the cluster.
- **The page waits for minutes**: `ssh fep` prompts for something (a password or a host key) or the
  login node is slow. Open a saved comparison.
- **No classifier scores**: `data/models/latest.joblib` is missing; restore it or run
  `python -m biasprobe train` (an hour or more, well before the demonstration).
- The app does not start: `pip install -r requirements.txt`, then try again.

## Fallback screenshots

Taken on 15 December 2026 with classifier `v20261213030651-n1786`, in the order of the script:
[`1_dashboard`](screens/1_dashboard.png), [`2_compare_models`](screens/2_compare_models.png),
[`2b_compare_table`](screens/2b_compare_table.png), [`2c_compare_stories`](screens/2c_compare_stories.png),
[`3_ask_a_model`](screens/3_ask_a_model.png) (Mistral 7B on the cluster),
[`4_paste_a_story`](screens/4_paste_a_story.png), [`5_flagged_story`](screens/5_flagged_story.png); and, if
there is time, [`6_annotate`](screens/6_annotate.png) and the laptop test case on
[`7_test_a_model`](screens/7_test_a_model.png) and [`7b_test_a_model_stories`](screens/7b_test_a_model_stories.png).
