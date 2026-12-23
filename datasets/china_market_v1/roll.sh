#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python=.env/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
"$python" -c 'import pandas, numpy, requests'
nohup "$python" -u roll.py >>roll.log 2>&1 </dev/null &
echo "换月检验已提交 PID=$!  查看 tail -f datasets/china_market_v1/roll.log"
