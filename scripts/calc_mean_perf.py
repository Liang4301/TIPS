import os
import pandas as pd

from rich import print as print


if __name__ == "__main__":
    out_files = os.listdir("./data/out")

    for out_file in out_files:
        df = pd.read_csv(os.path.join("./data/out", out_file))
        mean_perf = (
            df.groupby("seed")[
                ["annual_return", "sharpe_ratio", "max_drawdown", "calmar_ratio"]
            ]
            .mean()
            .mean()
        )
        print(f"[bold green]Mean performance for {out_file}[/bold green]")
        print(mean_perf)
        print()
