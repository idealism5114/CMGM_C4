#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export ST_V4_LOG="${ST_V4_LOG:-st_v4_horizons.log}"
exec bash st_v4/run.sh --horizons "$@"
