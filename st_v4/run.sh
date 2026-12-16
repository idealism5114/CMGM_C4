#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
log="${ST_V4_LOG:-st_v4.log}"
interpreter=$(command -v python || command -v python3)
nohup "$interpreter" -u -m st_v4 --device cuda:0 --test "$@" >> "$log" 2>&1 </dev/null &
echo "已提交 ST V4，PID=$!，GPU=${CUDA_VISIBLE_DEVICES}。查看进度 tail -f $log"
