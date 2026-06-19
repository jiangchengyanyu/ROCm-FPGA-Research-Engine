#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PID_FILE="${PID_FILE:-benchmark/results/8gpu_parallel/vllm_pids.txt}"

if [[ ! -f "$PID_FILE" ]]; then
  echo "PID file not found: $PID_FILE"
  exit 0
fi

while read -r gpu port pid; do
  if [[ -z "${pid:-}" ]]; then
    continue
  fi
  if kill -0 "$pid" >/dev/null 2>&1; then
    echo "Stopping GPU $gpu port $port pid $pid"
    kill "$pid" || true
  else
    echo "Process already stopped: GPU $gpu port $port pid $pid"
  fi
done < "$PID_FILE"

rm -f "$PID_FILE"
