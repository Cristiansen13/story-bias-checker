# Probing Social Stereotypes in LLM-Generated Stories: Milestone 2

Muntean Vlad-Andrei · Strejaru Mihai · Pacuraru Macedoniu Nicolae

The prototype, **biasprobe**, tests language models for the social stereotypes they lean on when they
write short stories. It gives a model the study's 89 premises ("a surgeon and a nurse disagree about a
patient") with the study's prompt and settings, flags each story with a classifier that shows the
sentences behind every flag, counts who gets which job and which names the model reaches for, and
places the model among the 11 that the study has read. The report,
[`milestone2_report.pdf`](milestone2_report.pdf) (4 pages), covers the implementation, the preliminary
results, the errors we found and the next steps.

## Contents

| | |
|---|---|
| `milestone2_report.pdf` | the report: prototype, implementation, live comparison, results of the study, errors, next steps |
| `biasprobe/` | the Python package: command line (`python -m biasprobe`) and web app (FastAPI) |
| `cluster/` | generation on the FEP GPU cluster: offline batches (`generate_hf.py`, `generate.sbatch`) and the live server (`serve_hf.py`, `serve.sbatch`, model lists `live_a.txt`, `live_b.txt`) |
| `tests/` | 76 unit tests (pytest; a mock LLM server, no network) |
| `dataset/stories.jsonl` | the study's 7,121 stories from 11 models with every reading round (2,864 readings), plus 56 synthetic tutorial stories that the app leaves out |
| `data/models/` | the trained classifier (`v20261213030651-n1786`) and the held-out scores the model test uses |
| `data/live_runs/` | four live comparisons run on the cluster on 15 December 2026 (8 models × 3 stories each) |
| `screens/` | screenshots of the web app |
| `config.example.toml` | configuration template for any OpenAI-compatible or Ollama server |

The full repository, with the annotation rounds, the measure scripts and the final report of the study:
https://github.com/Cristiansen13/story-bias-checker

## Run it

Python 3.11 or newer. From the unzipped folder:

```bash
pip install -r requirements.txt
python -m biasprobe import dataset/stories.jsonl --keep-ids    # builds data/biasprobe.db, about a minute
python -m biasprobe serve                                       # http://127.0.0.1:8765
```

The first start reads and scores every story once in the background (about 5 minutes); pages open slowly until
it is done, then in under a second.

- **Check a story**: paste any story; the classifier lists the stereotypes it perceives, with scores
  and the sentences behind each flag. Correct the labels and save: the story becomes training data.
- **Compare models**: one premise sent to the study's eight open-weight models at once, each story
  checked as it arrives. Without the cluster, the page shows the four saved comparisons under
  *Earlier comparisons*.
- **Test a model**: where a model sits among the study's 11, by a classifier trained without it.
- **Annotate**, **Review predictions**, **Stories**, **Report**: reading and labelling, and per-model
  rates, jobs by gender and default names.

Run the tests with `python -m pytest`.

## Live models on the FEP cluster

Compare models and *Ask a model* can use the study's eight open-weight models live (Qwen 3.5 4B, 9B,
27B; Mistral 7B; OLMo 3 7B, OLMo 3.1 32B; Gemma 4 E4B; gpt-oss 20B). This needs an account on the
faculty's FEP cluster with `ssh fep` working by key:

```bash
python -m biasprobe cluster up --hours 2    # two Slurm jobs of 2 A100s each; all 8 ready about 3.5 min after they start
python -m biasprobe serve --cluster
python -m biasprobe cluster down            # frees the GPUs
```

The GPU nodes accept no connection from outside, so the app and the jobs exchange request and answer
files through the home folder they share (Figure 2 of the report). A comparison of 8 models × 3 stories
takes about 45 seconds.

## Test another model

Copy `config.example.toml` to `config.toml`, point it at any OpenAI-compatible or Ollama server, then:

```bash
python -m biasprobe generate --samples 1     # the 89 premises with the study's prompt and settings
python -m biasprobe predict --missing        # classifier flags for the new stories
python -m biasprobe compare MODEL            # where it sits among the study's models (also the Test a model page)
```
