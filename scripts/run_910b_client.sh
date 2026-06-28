#!/usr/bin/env bash
# 910B 服务压测客户端。vllm bench serve 只是 HTTP 客户端，打 OpenAI 兼容接口，
# 后端是 NPU 还是 GPU 对它透明。矩阵: batch x input_len x output_len。
#
#   bash scripts/run_910b_client.sh                          # 默认 127.0.0.1:8102
#   PORT=8000 MODEL=qwen2-7b PROMPTS_MULT=20 bash scripts/run_910b_client.sh
unset http_proxy https_proxy all_proxy ALL_PROXY HTTP_PROXY HTTPS_PROXY  # Ascend 本地请求同样要避开代理

# ---- 可被环境变量覆盖的服务参数 ----
GPU_TAG="${GPU_TAG:-910B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8102}"
MODEL="${MODEL:-9g_8b_thinking}"                                  # --model: 服务里注册的名字
TOKENIZER="${TOKENIZER:-/data-aisoft/mechdancer/models/9g_8b_thinking_llama}"
PROMPTS_MULT="${PROMPTS_MULT:-1}"                                 # num-prompts = batch * 此倍数

batch_size_list=(1)              # (1 4 16 64)
random_input_len_list=(32 256 4096)
random_output_len_list=(256 1024 2048 4096)

for batch_size in "${batch_size_list[@]}"; do
    for random_input_len in "${random_input_len_list[@]}"; do
        for random_output_len in "${random_output_len_list[@]}"; do
            sleep 1
            seed=$(date +%s)

            num_prompts=$(( batch_size * PROMPTS_MULT ))
            request_rate=inf      # 爆发模式

            output_file="infinilm_client_${GPU_TAG}_model=9g_8b_thinking_llama_batch_size=${batch_size}_random_input_len=${random_input_len}_random_output_len=${random_output_len}_seed=${seed}.json"

            echo "Running with batch_size=${batch_size}, random_input_len=${random_input_len}, random_output_len=${random_output_len}" | tee -a "$output_file"

            vllm bench serve \
                --backend openai-chat \
                --model "$MODEL" \
                --tokenizer "$TOKENIZER" \
                --endpoint /v1/chat/completions \
                --host "$HOST" \
                --request-rate "$request_rate" \
                --port "$PORT" \
                --seed "$seed" \
                --num-prompts "$num_prompts" \
                --max-concurrency "$batch_size" \
                --random-input-len "$random_input_len" \
                --extra-body "{\"max_tokens\": ${random_output_len}}" \
                --save-result --result-filename "$output_file" \
                >> "$output_file" 2>&1

        done
    done
done
