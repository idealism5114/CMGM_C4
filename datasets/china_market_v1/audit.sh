#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python=.env/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
"$python" -c 'import pandas, numpy'
nohup "$python" -u audit.py "$@" >>audit.log 2>&1 </dev/null &
echo "审计已提交 PID=$!  查看 tail -f datasets/china_market_v1/audit.log"
