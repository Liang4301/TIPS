"""Fixed-shuffle paired teacher runs: `none_det` / `cs_gate_const_det` (csi300).

Usage: python scripts/run_det_teacher.py <bias> <seed> <market>
The `_det` suffix selects a deterministic DataLoader shuffle generator seeded
with the run seed, so different model variants see identical batch order.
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
assert bias.endswith("_det"), bias

import src.teacher_main as tm  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

if bias.startswith("cs_gate"):
    model_name = "cs_gate_transformer"
elif bias.startswith("scale"):
    model_name = "scale_transformer"
elif bias.startswith("bias"):
    model_name = "bias_transformer"
elif bias.startswith("resmlp"):
    model_name = "resmlp_transformer"
else:
    model_name = "new_transformer"
tm.TEACHERS = [(bias, model_name)]
os.environ["TIPS_DET_SHUFFLE"] = "1"

overrides = [f"seeds=[{seed}]", f"markets=[{market}]", "device=cuda:0", "wandb=false"]
if os.environ.get("TIPS_BATCH"):
    overrides.append(f"batch_size={os.environ['TIPS_BATCH']}")

with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    cfg = compose(config_name="teacher", overrides=overrides)
tm.main(cfg)
