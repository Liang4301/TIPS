"""Run ONE cross-sectional gated teacher (bias `cs_gate` / `cs_gate_placebo`).

Usage: python scripts/run_gate_teacher.py <bias> <seed> <market>
"""
import os
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

bias = sys.argv[1]
seed = int(sys.argv[2])
market = sys.argv[3]
assert bias.startswith("cs_gate"), bias

import src.teacher_main as tm  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

tm.TEACHERS = [(bias, "cs_gate_transformer")]

overrides = [f"seeds=[{seed}]", f"markets=[{market}]", "device=cuda:0", "wandb=false"]
if os.environ.get("TIPS_BATCH"):
    overrides.append(f"batch_size={os.environ['TIPS_BATCH']}")

with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    cfg = compose(config_name="teacher", overrides=overrides)
tm.main(cfg)
