#!/usr/bin/env python3
"""汇总 `vllm bench serve` 的压测结果 -> CSV + Markdown 对比表。

比 parse_results.py 更宽松，兼容两种产物：
  1) 仓库 run_bench.sh 的输出：文件名 `..._b1_in32_out256.json`，且用了
     `--save-result`，内容是真 JSON。
  2) 临时客户端脚本的输出：文件名
     `..._batch_size=1_random_input_len=32_random_output_len=256_seed=...json`，
     内容其实是重定向进去的「人类可读」文本块（没用 --save-result）。

策略：先按真 JSON 读；失败再用正则从文本块抓 `==== Serving Benchmark Result ====`。
两种文件名格式都能解析出 (batch, input_len, output_len)。

用法:
    python analysis/parse_client_results.py <目录>
    python analysis/parse_client_results.py . --glob 'infinilm_client_*.json'
    python analysis/parse_client_results.py results/run_xxx --out summary
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

NUM_RE = r"([-+]?\d+(?:\.\d+)?)"

# 文本块里的指标 -> 列名。键名刻意和 vllm --save-result 的 JSON key 对齐，
# 这样真 JSON 路径可以直接同名取值。
TXT_PATTERNS = {
    "completed":              r"Successful requests:\s*" + NUM_RE,
    "duration":               r"Benchmark duration \(s\):\s*" + NUM_RE,
    "total_input_tokens":     r"Total input tokens:\s*" + NUM_RE,
    "total_output_tokens":    r"Total generated tokens:\s*" + NUM_RE,
    "request_throughput":     r"Request throughput \(req/s\):\s*" + NUM_RE,
    "output_throughput":      r"Output token throughput \(tok/s\):\s*" + NUM_RE,
    "total_token_throughput": r"Total Token throughput \(tok/s\):\s*" + NUM_RE,
    "mean_ttft_ms":           r"Mean TTFT \(ms\):\s*" + NUM_RE,
    "median_ttft_ms":         r"Median TTFT \(ms\):\s*" + NUM_RE,
    "p99_ttft_ms":            r"P99 TTFT \(ms\):\s*" + NUM_RE,
    "mean_tpot_ms":           r"Mean TPOT \(ms\):\s*" + NUM_RE,
    "median_tpot_ms":         r"Median TPOT \(ms\):\s*" + NUM_RE,
    "p99_tpot_ms":            r"P99 TPOT \(ms\):\s*" + NUM_RE,
    "mean_itl_ms":            r"Mean ITL \(ms\):\s*" + NUM_RE,
}

COLUMNS = [
    "batch", "input_len", "output_len",
    "completed", "duration",
    "output_throughput", "total_token_throughput", "request_throughput",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms", "mean_itl_ms",
    "source", "file",
]

# 两种文件名格式
FNAME_RES = [
    re.compile(r"batch_size=(\d+).*?random_input_len=(\d+).*?random_output_len=(\d+)"),
    re.compile(r"_b(\d+)_in(\d+)_out(\d+)"),
]


def parse_fname(path: str):
    name = os.path.basename(path)
    for rgx in FNAME_RES:
        m = rgx.search(name)
        if m:
            return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return None


def from_json_obj(d: dict) -> dict:
    row = {col: d[col] for col in TXT_PATTERNS if col in d}
    row["source"] = "json"
    return row


def from_text(text: str) -> dict:
    row = {}
    for col, pat in TXT_PATTERNS.items():
        m = re.search(pat, text)
        if m:
            row[col] = float(m.group(1))
    row["source"] = "text"
    return row


def parse_file(path: str) -> dict:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    # 先试真 JSON
    try:
        d = json.loads(raw)
        if isinstance(d, dict):
            return from_json_obj(d)
    except (json.JSONDecodeError, ValueError):
        pass
    # 回退到文本块抓取
    return from_text(raw)


def fmt(v):
    if isinstance(v, float):
        return f"{v:.2f}"
    return "" if v is None else str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="结果所在目录")
    ap.add_argument("--glob", default="*.json",
                    help="匹配模式（默认 *.json；临时脚本可用 'infinilm_client_*.json'）")
    ap.add_argument("--out", default=None, help="输出前缀（默认 run_dir/summary）")
    args = ap.parse_args()

    run_dir = args.run_dir.rstrip("/")
    out_prefix = args.out or os.path.join(run_dir, "summary")

    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, args.glob))):
        combo = parse_fname(path)
        if not combo:
            print(f"[skip] 文件名无法解析 batch/in/out: {os.path.basename(path)}", file=sys.stderr)
            continue
        b, in_len, out_len = combo
        row = parse_file(path)
        if "output_throughput" not in row and "completed" not in row:
            print(f"[warn] 没抓到任何指标（测试可能失败）: {os.path.basename(path)}", file=sys.stderr)
        row.update(batch=b, input_len=in_len, output_len=out_len,
                   file=os.path.basename(path))
        rows.append(row)

    if not rows:
        print(f"在 {run_dir} 没找到匹配 '{args.glob}' 且可解析的文件", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: (r["batch"], r["input_len"], r["output_len"]))

    csv_path = out_prefix + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})

    md_path = out_prefix + ".md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(COLUMNS) + " |\n")
        f.write("|" + "|".join(["---"] * len(COLUMNS)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r.get(k)) for k in COLUMNS) + " |\n")

    print(f"已写出:\n  {csv_path}\n  {md_path}\n共 {len(rows)} 组结果\n")
    print(open(md_path, encoding="utf-8").read())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
