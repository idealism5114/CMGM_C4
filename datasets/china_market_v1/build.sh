#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
dir=datasets/china_market_v1
python=$(command -v python || command -v python3)
"$python" -c 'import torch, numpy, pandas'
nohup "$python" -u "$dir/build.py" "$@" >>"$dir/build.log" 2>&1 </dev/null &
echo "中国面板预处理已提交 PID=$!  查看 tail -f $dir/build.log"
