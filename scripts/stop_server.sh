#!/usr/bin/env bash
# 停止后台服务（kill $PID_FILE 里的进程，并清理同端口残留）。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "[stop] kill PID $pid"
    kill "$pid" || true
    sleep 2
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
fi

# 兜底：按端口清理
if command -v lsof >/dev/null 2>&1; then
  leftover="$(lsof -ti tcp:"$PORT" 2>/dev/null || true)"
  if [[ -n "$leftover" ]]; then
    echo "[stop] 清理占用端口 $PORT 的进程: $leftover"
    kill -9 $leftover 2>/dev/null || true
  fi
fi
echo "[stop] done"
