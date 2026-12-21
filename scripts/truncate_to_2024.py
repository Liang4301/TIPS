"""把 real-trading-bench 的 raw pkl 截断到 <= 2024-12-30（论文 test_end），再交给 TIPS 预处理。

用法（在 TIPS 仓库根目录、data/ 下已有 4 个 pkl 后执行）:
    python truncate_to_2024.py            # 默认 data/
    python truncate_to_2024.py path/to/data
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

CUTOFF = "2024-12-30"
MARKETS = ["csi300", "csi500", "ni225", "sp500"]


def truncate_market(path: Path) -> str:
    with open(path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for k, df in data.items():
        if df is None or len(df) == 0:
            out[k] = df
            continue
        col = next(c for c in df.columns if str(c).lower() in ("date", "datetime"))
        keep = pd.to_datetime(df[col].astype(str)) <= CUTOFF
        out[k] = df.loc[keep].reset_index(drop=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    n0 = sum(len(v) for v in data.values() if v is not None)
    n1 = sum(len(v) for v in out.values() if v is not None)
    return f"{path.name}: {len(data)} tickers, rows {n0} -> {n1}"


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    for m in MARKETS:
        p = data_dir / f"{m}_stock.pkl"
        if not p.exists():
            print("skip (missing):", p)
            continue
        print(truncate_market(p))


if __name__ == "__main__":
    main()
