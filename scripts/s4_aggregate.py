"""S4: aggregate 5-seed means for TIPS student / 7-teacher ensemble / none teacher.

Evaluates saved test predictions with the repo's eval_utils (k=5, windows=5) and
prints per-seed metrics plus 5-seed means per market and the 4-market average.
"""
import json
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

MARKETS = ["csi300", "csi500", "ni225", "sp500"]
SEEDS = [0, 1, 2, 3, 4]
BIASES = ["none", "causal_past", "causal_future", "alibi", "penguin", "rpb", "patch"]

with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    cfg = compose(config_name="student")


def metrics_from_pred(pred: np.ndarray, next_ret: np.ndarray) -> dict:
    sliding = calculate_portfolio_returns_sliding(
        pred, next_ret, k=5, prediction_windows=5
    )
    m = pd.DataFrame([get_metrics(r) for r in sliding]).mean().to_dict()
    return {k: float(v) for k, v in m.items()}


def main() -> None:
    res = {"student": {}, "ensemble": {}, "none_teacher": {}}
    for market in MARKETS:
        target = f"cumret_{cfg.target_range}"
        data_path = f"data/{market}_stock.pkl"
        date_column = "datetime" if "csi" in market else "date"
        splits, _ = prepare_market_data(cfg, target, data_path, date_column)
        next_ret = np.asarray(splits["test"][2])
        for seed in SEEDS:
            key = f"{market}_s{seed}"
            p = np.load(f"output/tips_student_{market}/pred_s{seed}.npy")
            res["student"][key] = metrics_from_pred(p, next_ret)
            teachers = [
                np.load(f"output/tips_teacher-{b}_{market}/pred_s{seed}.npy")
                for b in BIASES
            ]
            res["ensemble"][key] = metrics_from_pred(np.mean(teachers, axis=0), next_ret)
            pn = np.load(f"output/tips_teacher-none_{market}/pred_s{seed}.npy")
            res["none_teacher"][key] = metrics_from_pred(pn, next_ret)
        print("done", market, flush=True)

    (root / "logs" / "s4_results.json").write_text(
        json.dumps(res, indent=1), encoding="utf-8"
    )

    for kind in ["student", "ensemble", "none_teacher"]:
        print(f"\n=== {kind} ===")
        for market in MARKETS:
            rows = [res[kind][f"{market}_s{s}"] for s in SEEDS]
            df = pd.DataFrame(rows)
            print(market, "per-seed AR:", " ".join(f"{v:.4f}" for v in df["AR"]))
            m = df.mean()
            print(
                f"  mean AR={m['AR']:.4f} SR={m['SR']:.4f} MDD={m['MDD']:.4f} CR={m['CR']:.4f}"
            )
        mkt_means = pd.DataFrame(
            [
                pd.DataFrame([res[kind][f"{m}_s{s}"] for s in SEEDS]).mean()
                for m in MARKETS
            ]
        ).mean()
        print(
            f"4-market mean AR={mkt_means['AR']:.4f} SR={mkt_means['SR']:.4f} "
            f"MDD={mkt_means['MDD']:.4f} CR={mkt_means['CR']:.4f}"
        )


if __name__ == "__main__":
    main()
