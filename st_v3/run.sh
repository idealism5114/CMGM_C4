#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
log="${ST_V3_LOG:-st_v3.log}"
interpreter=$(command -v python || command -v python3)
nohup "$interpreter" -u -m st_v3 --device cuda:0 --test "$@" >> "$log" 2>&1 </dev/null &
echo "已提交 ST V3，PID=$!，GPU=${CUDA_VISIBLE_DEVICES}。查看进度 tail -f $log"
