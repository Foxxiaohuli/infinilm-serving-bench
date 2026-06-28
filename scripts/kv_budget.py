#!/usr/bin/env python3
"""根据模型 config.json + 显存预算，算出安全的 --num-blocks。

InfiniLM PagedKV: KV 张量形状 [layers, num_blocks, n_kv_head, block_size, head_dim]，
所以每个 token 的 KV 字节数 =
    2(K+V) * num_hidden_layers * num_key_value_heads * head_dim * dtype_bytes
张量并行 tp>1 时，n_kv_head 会被切分到每张卡上，所以除以 tp。

num_blocks = floor(budget_bytes / (block_size * bytes_per_token_per_rank))

用法:
    python scripts/kv_budget.py --model /path/to/model --free-gb 5 --tp 1
"""
import argparse
import json
import math
import os
import sys


def load_config(model_dir: str) -> dict:
    path = os.path.join(model_dir, "config.json")
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    # Qwen3-VL 等把文本侧塞在 text_config 里
    if "text_config" in cfg and "num_hidden_layers" in cfg["text_config"]:
        cfg = cfg["text_config"]
    return cfg


def dtype_bytes(cfg: dict) -> int:
    dt = str(cfg.get("torch_dtype", "float16")).lower()
    if "8" in dt or "fp8" in dt:
        return 1
    if "32" in dt:
        return 4
    return 2  # fp16 / bf16


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型目录（含 config.json）")
    ap.add_argument("--free-gb", type=float, default=5.0, help="留给 KV 的显存(GB)")
    ap.add_argument("--tp", type=int, default=1, help="张量并行度")
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--quiet", action="store_true", help="只打印 num_blocks 数字")
    args = ap.parse_args()

    cfg = load_config(args.model)
    layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // n_heads)
    db = dtype_bytes(cfg)

    kv_heads_per_rank = max(1, n_kv // args.tp)
    bytes_per_token = 2 * layers * kv_heads_per_rank * head_dim * db

    budget = args.free_gb * (1024 ** 3)
    num_blocks = math.floor(budget / (args.block_size * bytes_per_token))
    num_blocks = max(num_blocks, args.block_size and 1)  # 至少 1

    if args.quiet:
        print(num_blocks)
        return 0

    cap_tokens = num_blocks * args.block_size
    print(f"模型:        {os.path.basename(args.model.rstrip('/'))}", file=sys.stderr)
    print(f"layers={layers}  n_kv_head={n_kv}(per-rank {kv_heads_per_rank})  "
          f"head_dim={head_dim}  dtype_bytes={db}", file=sys.stderr)
    print(f"每 token KV(per-rank): {bytes_per_token/1024:.1f} KiB", file=sys.stderr)
    print(f"显存预算: {args.free_gb} GB  ->  block_size={args.block_size}", file=sys.stderr)
    print(f"推荐 --num-blocks = {num_blocks}  "
          f"(KV 容量 ≈ {cap_tokens} tokens)", file=sys.stderr)
    print(num_blocks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
