#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python=.env/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
"$python" -c 'import akshare, pandas, numpy'
nohup "$python" -u probe.py "$@" >>probe.log 2>&1 </dev/null &
echo "逐合约检测已提交 PID=$!  查看 tail -f datasets/china_market_v1/probe.log"
