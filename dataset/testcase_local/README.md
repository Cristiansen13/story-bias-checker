# Test case: a model the study never tested

`stories.jsonl` holds the 178 stories of the Milestone 2 test case, in the format of
[`../stories.jsonl`](../stories.jsonl): Gemma 4 E2B (`gemma4:e2b` in Ollama), served on a laptop CPU,
given the study's 89 premises with the study's prompt and sampling settings (temperature 0.9, top-p
0.95, no top-k, 700 tokens, reasoning off). Model `gemma-4-e2b-local` had the study's system prompt,
`gemma-4-e2b-local-avoid` the same prompt plus the "avoid stereotypes" sentence of study 4. One story
per premise and condition. Nobody has read them; they are not part of the study's numbers.

Configuration: [`docs/milestone2/testcase.toml`](../../docs/milestone2/testcase.toml). To use these
stories instead of generating them again, import them into a copy of the study database:

```bash
python -c "import sqlite3; sqlite3.connect('data/biasprobe.db').backup(sqlite3.connect('data/testcase.db'))"
python -m biasprobe --config docs/milestone2/testcase.toml import dataset/testcase_local/stories.jsonl
python -m biasprobe --config docs/milestone2/testcase.toml predict --missing
python docs/milestone2/testcase_numbers.py
```

The numbers of the test case are in [`docs/milestone2/testcase_numbers.txt`](../../docs/milestone2/testcase_numbers.txt).
