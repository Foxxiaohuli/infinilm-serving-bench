#!/usr/bin/env bash
# 服务能力压测扫描（T2-1-2）。客户端用 `vllm bench serve` 打 OpenAI 兼容接口。
# 矩阵: batch x input_len x output_len。每个组合一份独立日志 + 一份 JSON。
#
#   bash scripts/run_bench.sh                      # 跑默认 4090 矩阵
#   BATCH="1 4" IN="32 256" OUT="256 1024" bash scripts/run_bench.sh   # 自定义
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

# 必须避免代理拦截本地请求
unset http_proxy https_proxy all_proxy ALL_PROXY HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

# --- 测试矩阵（可用环境变量覆盖）------------------------------------------
# 4090 默认：大 batch 只配短序列，避免 KV OOM（脚本会自动跳过超容量组合）。
BATCH_LIST=(${BATCH:-1 4 16 64})
IN_LIST=(${IN:-32 256 4096})
OUT_LIST=(${OUT:-256 1024 2048 4096})
PROMPTS_MULT="${PROMPTS_MULT:-1}"     # num-prompts = batch * 此倍数
REQUEST_RATE="${REQUEST_RATE:-inf}"   # inf = burst 模式
SEED="${SEED:-42}"                    # 【修复】提供默认 seed，避免空值导致参数解析失败
TEMPERATURE="${TEMPERATURE:-0}"       # 【新增】thinking 模型建议显式指定 temperature=0 保证可复现

command -v vllm >/dev/null 2>&1 || { echo "未找到 vllm（客户端压测工具），先 pip install vllm" >&2; exit 1; }

# KV 总容量（tokens），用于跳过会 OOM 的组合
if [[ "${NUM_BLOCKS}" -le 0 ]]; then
  NUM_BLOCKS="$(python "$(dirname "${BASH_SOURCE[0]}")/kv_budget.py" \
      --model "$MODEL" --free-gb "$KV_BUDGET_GB" --tp "$TP" --block-size "$BLOCK_SIZE")"
fi
CAP_TOKENS=$(( NUM_BLOCKS * BLOCK_SIZE ))
echo "[bench] KV 容量 ≈ ${CAP_TOKENS} tokens (num_blocks=${NUM_BLOCKS} x block_size=${BLOCK_SIZE})"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTDIR="$RESULTS_DIR/run_${STAMP}"
mkdir -p "$OUTDIR"
SKIP_LOG="$OUTDIR/_skipped.txt"
GPU_TAG="${GPU_TAG:-4090}"
echo "[bench] 结果目录: $OUTDIR"

total=0; ran=0; skipped=0
for b in "${BATCH_LIST[@]}"; do
  for in_len in "${IN_LIST[@]}"; do
    for out_len in "${OUT_LIST[@]}"; do
      total=$((total+1))
      peak=$(( b * (in_len + out_len) ))   # 峰值同时驻留的 token 数
      if (( peak > CAP_TOKENS )); then
        msg="SKIP batch=$b in=$in_len out=$out_len  峰值 ${peak} tok > 容量 ${CAP_TOKENS} tok"
        echo "[bench] $msg"
        echo "$msg" >> "$SKIP_LOG"
        skipped=$((skipped+1))
        continue
      fi

      # 【修复】使用带默认值的 SEED，不再依赖外部未定义的环境变量
      seed="${SEED}"
      num_prompts=$(( b * PROMPTS_MULT ))
      base="${GPU_TAG}_${SERVED_NAME}_b${b}_in${in_len}_out${out_len}"
      txt="$OUTDIR/${base}.txt"
      json="$OUTDIR/${base}.json"

      echo "[bench] RUN batch=$b in=$in_len out=$out_len (num_prompts=$num_prompts)"
      {
        echo "=== batch=$b input=$in_len output=$out_len seed=$seed ==="
      } > "$txt"

      vllm bench serve \
        --backend openai-chat \
        --model "$SERVED_NAME" \
        --tokenizer "$MODEL" \
        --trust-remote-code \
        --endpoint /v1/chat/completions \
        --host 127.0.0.1 --port "$PORT" \
        --request-rate "$REQUEST_RATE" \
        --seed "$seed" \
        --temperature "$TEMPERATURE" \
        --num-prompts "$num_prompts" \
        --max-concurrency "$b" \
        --random-input-len "$in_len" \
        --random-output-len "$out_len" \
        --extra-body "{\"max_tokens\": ${out_len}}" \
        --save-result --result-filename "$json" \
        >> "$txt" 2>&1 || echo "[bench] !! 该组合失败，详见 $txt" | tee -a "$txt"

      ran=$((ran+1))
      sleep 1
    done
  done
done

echo "[bench] 完成: 共 $total 组, 跑了 $ran, 跳过 $skipped"
[[ -f "$SKIP_LOG" ]] && echo "[bench] 跳过详情: $SKIP_LOG"
echo "[bench] 解析结果:  python analysis/parse_results.py $OUTDIR"
echo "$OUTDIR"
