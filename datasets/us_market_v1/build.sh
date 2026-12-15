#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=$(command -v python || command -v python3)
export PYTHONPATH="$PWD/datasets/us_market_v1/.deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -d datasets/us_market_v1/processed/v1 ]] && ! "$py" -c 'import duckdb' 2>/dev/null; then
    "$py" -m pip install --only-binary=:all: --no-deps --target datasets/us_market_v1/.deps 'duckdb==1.4.3'
fi
"$py" -u tools/build_us_market_v1.py "$@"
