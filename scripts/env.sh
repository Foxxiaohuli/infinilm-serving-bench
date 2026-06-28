# shellcheck shell=bash
# 公共配置 —— 所有脚本都会 source 这个文件。
# 用环境变量覆盖即可，例如:  MODEL=/path/to/model bash scripts/start_server.sh
set -a

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
# InfiniLM 源码根目录（里面有 python/infinilm/server/inference_server.py）
INFINILM_HOME="${INFINILM_HOME:-$HOME/InfiniLM}"
# 模型目录（HuggingFace 风格，含 config.json / tokenizer）
MODEL="${MODEL:-/data/models/9g_8b_thinking_llama}"
# 对外暴露给客户端的「模型名」（vllm bench serve 的 --model）
SERVED_NAME="${SERVED_NAME:-9g_8b_thinking}"

# 结果输出目录
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-$ROOT_DIR/results}"

# ---------------------------------------------------------------------------
# 服务端
# ---------------------------------------------------------------------------
DEVICE="${DEVICE:-nvidia}"
PORT="${PORT:-8102}"
TP="${TP:-1}"                       # 张量并行 world size；单卡 4090 = 1，多卡填卡数
# 选择物理卡：InfiniLM 默认用逻辑 device 0..TP-1，用 CUDA_VISIBLE_DEVICES 映射物理卡。
# 例：8 卡机只用后 4 张做 TP=4 ->  VISIBLE_DEVICES=4,5,6,7
VISIBLE_DEVICES="${VISIBLE_DEVICES:-}"   # 空 = 不限制（用全部可见卡）
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-64}"   # 服务端允许的最大并发批
BLOCK_SIZE="${BLOCK_SIZE:-256}"     # InfiniLM PagedKV 默认 block_size=256，勿改
ATTN="${ATTN:-flash-attn}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-1}"

# KV 显存预算（GB）。4090=24G，扣掉 ~16G 权重(FP16 8B) + ~2G 激活/图，余 ~5G 给 KV。
# 服务端实际 --num-blocks 会由 kv_budget.py 按 config.json 自动算；
# 给 0 表示「自动」，也可手动写死一个值覆盖。
KV_BUDGET_GB="${KV_BUDGET_GB:-5.0}"
NUM_BLOCKS="${NUM_BLOCKS:-0}"        # 0 = 自动计算

# 日志/PID
LOG_DIR="${LOG_DIR:-$ROOT_DIR/results/_server_logs}"
PID_FILE="${PID_FILE:-$ROOT_DIR/results/.server.pid}"

set +a
