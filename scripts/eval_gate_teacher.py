"""Evaluate the cs_gate teacher against seed-0 csi300 teachers/ensemble."""
import pathlib
import sys

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir

root = pathlib.Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.eval_utils import calculate_portfolio_returns_sliding, get_metrics  # noqa: E402
from src.utils import prepare_market_data  # noqa: E402

MARKET = sys.argv[1] if len(sys.argv) > 1 else "csi300"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
OLD = ["none", "causal_past", "causal_future", "alibi", "penguin", "rpb", "patch"]
NEW = sys.argv[3] if len(sys.argv) > 3 else "cs_gate"

with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    cfg = compose(config_name="student")

target = f"cumret_{cfg.target_range}"
data_path = f"data/{MARKET}_stock.pkl"
date_column = "datetime" if "csi" in MARKET else "date"
splits, _ = prepare_market_data(cfg, target, data_path, date_column)
next_ret = np.asarray(splits["test"][2])


def metrics(pred):
    sliding = calculate_portfolio_returns_sliding(pred, next_ret, k=5, prediction_windows=5)
    m = pd.DataFrame([get_metrics(r) for r in sliding]).mean().to_dict()
    return {k: float(v) for k, v in m.items()}


def load(bias):
    return np.load(f"output/tips_teacher-{bias}_{MARKET}/pred_s{SEED}.npy")


def daily_rank_corr(a, b):
    # mean per-day cross-sectional spearman between two prediction matrices [b, s, 1, 1]
    x = a.squeeze().astype(np.float64)
    y = b.squeeze().astype(np.float64)
    xr = pd.DataFrame(x).rank(axis=1).to_numpy().copy()
    yr = pd.DataFrame(y).rank(axis=1).to_numpy().copy()
    xr -= xr.mean(1, keepdims=True)
    yr -= yr.mean(1, keepdims=True)
    num = (xr * yr).sum(1)
    den = np.sqrt((xr ** 2).sum(1) * (yr ** 2).sum(1)) + 1e-12
    return float(np.mean(num / den))


preds = {b: load(b) for b in OLD + [NEW]}
print(f"== {MARKET} seed {SEED}: single-teacher / ensemble metrics ==")
for b in OLD + [NEW]:
    m = metrics(preds[b])
    print(f"{b:15s} AR={m['AR']:.4f} SR={m['SR']:.4f} MDD={m['MDD']:.4f} CR={m['CR']:.4f}")

ens7 = np.mean([preds[b] for b in OLD], axis=0)
ens8 = np.mean([preds[b] for b in OLD + [NEW]], axis=0)
for name, p in [("ens7", ens7), ("ens8", ens8)]:
    m = metrics(p)
    print(f"{name:15s} AR={m['AR']:.4f} SR={m['SR']:.4f} MDD={m['MDD']:.4f} CR={m['CR']:.4f}")

print("\n== mean daily rank-corr of cs_gate with others ==")
for b in OLD:
    print(f"cs_gate vs {b:15s} {daily_rank_corr(preds[NEW], preds[b]):+.4f}")
print(f"cs_gate vs ens7           {daily_rank_corr(preds[NEW], ens7):+.4f}")

pair = []
for i, a in enumerate(OLD):
    for b in OLD[i + 1:]:
        pair.append(daily_rank_corr(preds[a], preds[b]))
print(f"old-teacher pairwise mean corr: {np.mean(pair):+.4f} (min {np.min(pair):+.4f} max {np.max(pair):+.4f})")
print("\n== prediction std (raw logits, test) ==")
for b in OLD + [NEW]:
    print(f"{b:15s} std={preds[b].std():.4f} mean={preds[b].mean():.4f}")
