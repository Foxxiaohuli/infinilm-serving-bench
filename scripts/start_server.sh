#!/usr/bin/env bash
# 启动 InfiniLM 推理服务（4090 / 单卡 8B 调优版）。
#   bash scripts/start_server.sh            # 前台
#   bash scripts/start_server.sh --daemon   # 后台，PID 写入 $PID_FILE
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SERVER_PY="$INFINILM_HOME/python/infinilm/server/inference_server.py"
[[ -f "$SERVER_PY" ]] || { echo "找不到 $SERVER_PY，请设置 INFINILM_HOME" >&2; exit 1; }
[[ -d "$MODEL" ]]     || { echo "找不到模型目录 $MODEL，请设置 MODEL" >&2; exit 1; }

# --- 自动计算 num-blocks（除非手动指定 NUM_BLOCKS>0）-----------------------
if [[ "${NUM_BLOCKS}" -le 0 ]]; then
  NUM_BLOCKS="$(python "$(dirname "${BASH_SOURCE[0]}")/kv_budget.py" \
      --model "$MODEL" --free-gb "$KV_BUDGET_GB" --tp "$TP" --block-size "$BLOCK_SIZE")"
fi
echo "[server] num-blocks = $NUM_BLOCKS  (KV 预算 ${KV_BUDGET_GB}GB, tp=$TP)"

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server_$(date +%Y%m%d_%H%M%S).log"

ARGS=(
  "$SERVER_PY"
  --device "$DEVICE"
  --model "$MODEL"
  --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K"
  --port "$PORT"
  --tp "$TP"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --num-blocks "$NUM_BLOCKS"
  --max-batch-size "$MAX_BATCH_SIZE"
  --enable-graph
  --enable-paged-attn
  --attn "$ATTN"
  --ignore-eos
)

echo "[server] python ${ARGS[*]}"
echo "[server] 日志: $LOG_FILE"

if [[ "${1:-}" == "--daemon" ]]; then
  nohup python "${ARGS[@]}" >"$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"
  echo "[server] 后台启动，PID=$(cat "$PID_FILE")"
  echo "[server] 用 'bash scripts/wait_for_server.sh' 等待就绪"
else
  exec python "${ARGS[@]}" 2>&1 | tee "$LOG_FILE"
fi
