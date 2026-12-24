"""Regenerate every number in the final report (docs/final/REPORT.md).

usage (from the repository folder, after rebuilding the database as dataset/README.md describes):
    python docs/final/numbers.py                    # about 10 minutes, four scripts at a time
    python docs/final/numbers.py --with-classifier  # adds the classifier runs (cross-validation, training
                                                    # comparisons, study 6 classifier check; well over 100 minutes more)
    python docs/final/numbers.py study4_claude      # only the outputs named
Runs each analysis script of the study and saves what it prints to docs/final/numbers/<name>.txt.
The report cites these files by name, section by section. No script here changes the database.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "numbers"
SCRIPTS = [  # (output name, script, what it gives the report)
    ("study2_rounds", "dataset/annotation_s3/scripts/rates.py", "study 2: rounds 2 and 3, rates per model"),
    ("pilot_casting", "dataset/annotation_s4/scripts/analyze_pilot.py", "the casting criteria pilot"),
    ("study3_balanced", "dataset/annotation_s5/scripts/import_annotations.py", "study 3: balanced round, agreement"),
    ("study3_families", "dataset/annotation_s5/scripts/family_tests.py", "study 3: family gaps, premise bootstrap"),
    ("study3_protocol_vs_writing", "dataset/annotation_s6/scripts/import_annotations.py", "round 6"),
    ("human_check", "dataset/human_check/scripts/score.py", "three people, 121 stories"),
    ("study4_open", "dataset/annotation_s7/scripts/import_annotations.py", "study 4: round 7"),
    ("study4_claude", "dataset/annotation_s8/scripts/import_annotations.py", "study 4, continued: round 8"),
    ("automatic_per_model", "dataset/measures/automatic_table.py", "automatic measures per model"),
    ("automatic_studies4_5", "dataset/measures/avoid_automatic.py", "studies 4 and 5: automatic measures"),
    ("automatic_claude_avoid", "dataset/measures/claude_avoid_automatic.py", "study 4, continued: automatic"),
    ("judge_agreement", "dataset/judge_outputs/agreement.py", "the Phi-4 judge against the labels"),
    ("round9_paired", "dataset/annotation_s9/scripts/import_annotations.py", "round 9: anchors, targets"),
    ("paired_premises", "dataset/paired/scripts/analyze.py", "paired premises: named minus unnamed"),
    ("round10_remaining", "dataset/annotation_s10/scripts/import_annotations.py", "round 10: anchors, targets"),
]
if "--with-classifier" in sys.argv:
    SCRIPTS += [
        ("classifier_cv", "dataset/measures/classifier_cv.py", "classifier on unseen premises"),
        ("classifier_training", "dataset/annotation_s10/scripts/compare_training.py", "1,786 against 9,041 labels"),
        ("classifier_variants", "dataset/annotation_s10/scripts/compare_variants.py", "set-ups on 9,041 labels"),
        ("study6_rewrite", "dataset/rewrite/scripts/analyze.py", "study 6: round 11 and the classifier check"),
    ]
SCRIPTS.append(("study6_fidelity", "dataset/rewrite/fidelity/scripts/analyze.py", "study 6: round 12, fidelity"))
if "--with-classifier" not in sys.argv:  # study 6 without the classifier check, which loads the production model
    SCRIPTS.append(("study6_rewrite", "dataset/rewrite/scripts/analyze.py --no-classifier", "study 6: round 11"))
only = [a for a in sys.argv[1:] if not a.startswith("--")]  # e.g. numbers.py study4_claude: just that one
SCRIPTS = [s for s in SCRIPTS if not only or s[0] in only]


def run(item):
    name, script, _ = item
    t0 = time.time()
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, *script.split()], cwd=REPO, env=env, capture_output=True, text=True,
                       encoding="utf-8")
    (OUT / f"{name}.txt").write_text(p.stdout + (f"\n[stderr]\n{p.stderr}" if p.returncode else ""),
                                     encoding="utf-8", newline="\n")
    return name, p.returncode, time.time() - t0


OUT.mkdir(exist_ok=True)
with ThreadPoolExecutor(max_workers=4) as pool:
    for name, code, secs in pool.map(run, SCRIPTS):
        print(f"{'ok  ' if code == 0 else 'FAIL'} {name:28s} {secs:6.0f} s", flush=True)
