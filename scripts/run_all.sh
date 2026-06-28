#!/usr/bin/env bash
# 一键全流程: 起服务(后台) -> 等就绪 -> 压测扫描 -> 解析 -> 停服务。
set -euo pipefail
HERE="$(dirname "${BASH_SOURCE[0]}")"
source "$HERE/env.sh"

cleanup() { bash "$HERE/stop_server.sh" || true; }
trap cleanup EXIT

echo "==== 1/4 启动服务 ===="
bash "$HERE/start_server.sh" --daemon

echo "==== 2/4 等待就绪 ===="
bash "$HERE/wait_for_server.sh" "${WAIT_TIMEOUT:-600}"

echo "==== 3/4 压测扫描 ===="
OUTDIR="$(bash "$HERE/run_bench.sh" | tail -n1)"

echo "==== 4/4 解析结果 ===="
python "$ROOT_DIR/analysis/parse_results.py" "$OUTDIR" || true

echo "全部完成。结果目录: $OUTDIR"
