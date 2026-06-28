#!/usr/bin/env bash
# 轮询 OpenAI 兼容接口 /v1/models，直到服务就绪或超时。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

timeout="${1:-600}"   # 秒
url="http://127.0.0.1:${PORT}/v1/models"
echo "[wait] 等待服务就绪: $url (超时 ${timeout}s)"
start=$(date +%s)
while true; do
  if curl -s -o /dev/null -w '%{http_code}' "$url" 2>/dev/null | grep -q '^2'; then
    echo "[wait] 服务已就绪 ✅"
    exit 0
  fi
  now=$(date +%s)
  if (( now - start > timeout )); then
    echo "[wait] 超时，服务仍未就绪 ❌  （查看 $LOG_DIR 下的日志）" >&2
    exit 1
  fi
  sleep 2
done
