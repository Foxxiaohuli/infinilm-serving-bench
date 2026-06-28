#!/usr/bin/env python3
"""把 summary.csv 画成吞吐曲线（可选，需要 matplotlib/pandas）。

    python analysis/plot_results.py results/run_xxx/summary.csv

为每个 (input_len, output_len) 画一条「output throughput vs batch」曲线。
"""
import argparse
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="parse_results.py 产出的 summary.csv")
    ap.add_argument("--metric", default="output_throughput",
                    help="纵轴指标列名（默认 output_throughput）")
    ap.add_argument("--out", default=None, help="输出图片路径(png)")
    args = ap.parse_args()

    try:
        import pandas as pd
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("需要 pandas + matplotlib:  pip install pandas matplotlib", file=sys.stderr)
        return 1

    df = pd.read_csv(args.csv)
    df = df.dropna(subset=[args.metric])
    fig, ax = plt.subplots(figsize=(8, 5))
    for (in_len, out_len), g in df.groupby(["input_len", "output_len"]):
        g = g.sort_values("batch")
        ax.plot(g["batch"], g[args.metric], marker="o",
                label=f"in={in_len},out={out_len}")
    ax.set_xlabel("并发 batch")
    ax.set_ylabel(args.metric)
    ax.set_title(f"{args.metric} vs batch")
    ax.set_xscale("log", base=2)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    out = args.out or os.path.splitext(args.csv)[0] + f"_{args.metric}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"已保存图片: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
