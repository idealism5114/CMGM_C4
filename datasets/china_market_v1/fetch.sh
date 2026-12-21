#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ "${1:-}" != --worker ]]; then
  nohup bash fetch.sh --worker "$@" >>fetch.log 2>&1 </dev/null &
  echo "采集已提交 PID=$!  查看 tail -f datasets/china_market_v1/fetch.log"
  exit
fi
shift
echo "==== $(date) ===="
if [[ ! -x .env/bin/python ]]; then python3 -m venv .env; fi
if ! .env/bin/python -c 'import akshare, baostock, pandas, numpy' 2>/dev/null; then
 .env/bin/python -m pip install --retries 4 --timeout 60 akshare baostock pandas numpy
fi
exec .env/bin/python -u fetch.py "$@"
