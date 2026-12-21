"""Sequentially run teacher_main then student_main with the same overrides.

Usage: python scripts/run_stage.py <tag> [hydra overrides...]
Writes logs/<tag>_teacher.log, logs/<tag>_student.log, logs/<tag>_status.txt
and touches logs/<tag>_done when finished.
"""
import pathlib
import subprocess
import sys
import time

root = pathlib.Path(__file__).resolve().parent.parent
py = root / ".venv" / "Scripts" / "python.exe"
tag = sys.argv[1] if len(sys.argv) > 1 else "run"
extra = sys.argv[2:]
logdir = root / "logs"
logdir.mkdir(exist_ok=True)

res = {}
for stage in ("teacher", "student"):
    log = logdir / f"{tag}_{stage}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        f.write(f"CMD: {py} -m src.{stage}_main {' '.join(extra)}\n")
        f.flush()
        res[stage] = subprocess.run(
            [str(py), "-m", f"src.{stage}_main", *extra],
            cwd=str(root), stdout=f, stderr=subprocess.STDOUT,
        ).returncode

(logdir / f"{tag}_status.txt").write_text(
    "".join(f"{k}_rc={v}\n" for k, v in res.items())
    + f"finished={time.strftime('%Y-%m-%d %H:%M:%S')}\n",
    encoding="utf-8",
)
(logdir / f"{tag}_done").touch()
