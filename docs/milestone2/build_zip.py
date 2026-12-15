"""Build the Milestone 2 upload: code, report, README, the study's stories and the trained classifier.

usage: python docs/milestone2/build_zip.py   ->   docs/milestone2/milestone2_prototype.zip
The demonstration script (DEMO.md) stays out. The zip unpacks into one folder, biasprobe-milestone2/,
which runs as described in its README (docs/milestone2/moodle_README.md here).
"""

import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT = HERE / "milestone2_prototype.zip"
TOP = "biasprobe-milestone2"
MODEL_FILES = ["latest.joblib", "metrics.json", "heldout_scores.json", "heldout_all.joblib", "text_scores.json"]


def tracked(*dirs: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", *dirs], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def main() -> None:
    files: list[tuple[Path, str]] = [
        (HERE / "moodle_README.md", "README.md"),
        (HERE / "milestone2_report.pdf", "milestone2_report.pdf"),
        *[(ROOT / f, f) for f in ("requirements.txt", "pyproject.toml", "config.example.toml")],
        # test_human_check.py tests a script of the study's dataset, which is not in the zip
        *[(ROOT / f, f) for f in tracked("biasprobe", "cluster", "tests") if f != "tests/test_human_check.py"],
        (ROOT / "dataset/stories.jsonl", "dataset/stories.jsonl"),
        *[(ROOT / "data/models" / f, f"data/models/{f}") for f in MODEL_FILES],
        *[(f, f"data/live_runs/{f.name}") for f in sorted((HERE / "live_runs").glob("*.json"))],
        *[(f, f"screens/{f.name}") for f in sorted((HERE / "screens").glob("*.png"))],
    ]
    missing = [str(src) for src, _ in files if not src.exists()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for src, name in files:
            z.write(src, f"{TOP}/{name}")
    size = sum(src.stat().st_size for src, _ in files)
    print(f"wrote {OUT}: {len(files)} files, {size / 1e6:.1f} MB -> {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
