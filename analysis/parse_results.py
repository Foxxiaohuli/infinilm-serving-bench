#!/usr/bin/env python3
"""把一次 run 目录下所有压测结果汇总成 CSV + Markdown 表。

优先读 vllm `--save-result` 产出的 JSON；若缺失则回退到扫描 .txt 里
`============ Serving Benchmark Result ============` 那段人类可读输出。

用法:
    python analysis/parse_results.py results/run_YYYYmmdd_HHMMSS
    python analysis/parse_results.py results/run_xxx --out summary
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

# 关心的指标 -> 输出列名
NUM_RE = r"([-+]?\d+(?:\.\d+)?)"
TXT_PATTERNS = {
    "completed":            r"Successful requests:\s*" + NUM_RE,
    "duration":             r"Benchmark duration \(s\):\s*" + NUM_RE,
    "total_input_tokens":   r"Total input tokens:\s*" + NUM_RE,
    "total_output_tokens":  r"Total generated tokens:\s*" + NUM_RE,
    "request_throughput":   r"Request throughput \(req/s\):\s*" + NUM_RE,
    "output_throughput":    r"Output token throughput \(tok/s\):\s*" + NUM_RE,
    "total_token_throughput": r"Total Token throughput \(tok/s\):\s*" + NUM_RE,
    "mean_ttft_ms":         r"Mean TTFT \(ms\):\s*" + NUM_RE,
    "median_ttft_ms":       r"Median TTFT \(ms\):\s*" + NUM_RE,
    "p99_ttft_ms":          r"P99 TTFT \(ms\):\s*" + NUM_RE,
    "mean_tpot_ms":         r"Mean TPOT \(ms\):\s*" + NUM_RE,
    "median_tpot_ms":       r"Median TPOT \(ms\):\s*" + NUM_RE,
    "mean_itl_ms":          r"Mean ITL \(ms\):\s*" + NUM_RE,
}

# 输出列顺序
COLUMNS = [
    "batch", "input_len", "output_len",
    "completed", "duration",
    "output_throughput", "total_token_throughput", "request_throughput",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "mean_itl_ms",
    "source",
]

FNAME_RE = re.compile(r"_b(\d+)_in(\d+)_out(\d+)")


def parse_fname(path: str):
    m = FNAME_RE.search(os.path.basename(path))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def from_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    row = {}
    for col in TXT_PATTERNS:  # 同名 key 直接取
        if col in d:
            row[col] = d[col]
    row["source"] = "json"
    return row


def from_txt(path: str) -> dict:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    row = {}
    for col, pat in TXT_PATTERNS.items():
        m = re.search(pat, text)
        if m:
            row[col] = float(m.group(1))
    row["source"] = "txt"
    return row


def fmt(v):
    if isinstance(v, float):
        return f"{v:.2f}"
    return "" if v is None else str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="一次 run 的结果目录")
    ap.add_argument("--out", default=None, help="输出文件名前缀（默认写到 run_dir/summary）")
    args = ap.parse_args()

    run_dir = args.run_dir.rstrip("/")
    out_prefix = args.out or os.path.join(run_dir, "summary")

    rows = []
    # 以 .txt 为基准遍历组合（每个组合一定有 .txt）
    for txt in sorted(glob.glob(os.path.join(run_dir, "*.txt"))):
        if os.path.basename(txt).startswith("_"):
            continue
        combo = parse_fname(txt)
        if not combo:
            continue
        b, in_len, out_len = combo
        json_path = txt[:-4] + ".json"
        if os.path.isfile(json_path):
            try:
                row = from_json(json_path)
            except Exception:
                row = from_txt(txt)
        else:
            row = from_txt(txt)
        row.update(batch=b, input_len=in_len, output_len=out_len)
        rows.append(row)

    if not rows:
        print(f"在 {run_dir} 没找到可解析的结果（*.txt/*.json）", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: (r["batch"], r["input_len"], r["output_len"]))

    # CSV
    csv_path = out_prefix + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})

    # Markdown
    md_path = out_prefix + ".md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(COLUMNS) + " |\n")
        f.write("|" + "|".join(["---"] * len(COLUMNS)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r.get(k)) for k in COLUMNS) + " |\n")

    print(f"已写出:\n  {csv_path}\n  {md_path}\n共 {len(rows)} 组结果")
    # 同时打印到屏幕
    print("\n" + open(md_path, encoding="utf-8").read())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
