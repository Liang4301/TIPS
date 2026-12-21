"""Wait for S1 to finish cleanly, then run S2 (all 4 markets x seed 0).

S1's runner (run_stage.py s1 ...) writes logs/s1_done and logs/s1_status.txt
when it finishes. If S1 ended with non-zero return codes, halt and leave a
logs/chain_halted.txt instead of starting S2.
"""
import pathlib
import subprocess
import sys
import time

root = pathlib.Path(__file__).resolve().parent.parent
py = root / ".venv" / "Scripts" / "python.exe"
logs = root / "logs"


def wait_for(path: pathlib.Path, hours: float) -> bool:
    t0 = time.time()
    while not path.exists():
        if time.time() - t0 > hours * 3600:
            return False
        time.sleep(20)
    return True


if not wait_for(logs / "s1_done", 8):
    (logs / "chain_halted.txt").write_text("timeout waiting for s1_done\n", encoding="utf-8")
    sys.exit(1)

status = (logs / "s1_status.txt").read_text(encoding="utf-8")
if "teacher_rc=0" not in status or "student_rc=0" not in status:
    (logs / "chain_halted.txt").write_text("s1 not clean:\n" + status, encoding="utf-8")
    sys.exit(1)

with open(logs / "chain_s2.log", "w", encoding="utf-8") as f:
    f.write(f"starting S2 at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.flush()
    subprocess.run(
        [str(py), "scripts/run_stage.py", "s2", "seeds=[0]", "device=cuda:0", "wandb=false"],
        cwd=str(root), stdout=f, stderr=subprocess.STDOUT,
    )
(logs / "chain_done").touch()
