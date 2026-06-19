#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PORTS="${PORTS:-8020,8021,8022,8023,8024,8025,8026,8027,8028,8030,8031,8032,8033,8050,8051,8052,8053,8054,8058,8060,8061,8062,8070,8071,8072,8073,8080,8081}"
PID_DIR="${PID_DIR:-benchmark/results/model_parallel/pids}"

IFS=',' read -ra PORT_VALUES <<< "$PORTS"
for port in "${PORT_VALUES[@]}"; do
  pid_file="$PID_DIR/port_${port}.pid"
  if [[ ! -f "$pid_file" ]]; then
    echo "No PID file for port $port"
    continue
  fi
  pid="$(tr -d '[:space:]' < "$pid_file")"
  if [[ -z "$pid" ]]; then
    echo "Empty PID file: $pid_file"
    continue
  fi
  if kill -0 "$pid" 2>/dev/null; then
    echo "Stopping port $port pid $pid"
    kill "$pid" || true
    sleep 3
    if kill -0 "$pid" 2>/dev/null; then
      echo "Force stopping pid $pid"
      kill -9 "$pid" || true
    fi
  else
    echo "PID $pid for port $port is not running"
  fi
  rm -f "$pid_file"
done
