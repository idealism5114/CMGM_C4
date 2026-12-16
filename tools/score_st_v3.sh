#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
log="${ST_V3_METRICS_LOG:-st_v3_metrics.log}"
interpreter=$(command -v python || command -v python3)
nohup "$interpreter" -u tools/score_st_v3.py "$@" >> "$log" 2>&1 </dev/null &
echo "评价任务已提交，PID=$!，可见 GPU=$CUDA_VISIBLE_DEVICES。查看进度 tail -f $log"
