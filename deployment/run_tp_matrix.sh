#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-${MODEL_14B_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}}"
MODEL_NAME="${MODEL_NAME:-${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}}"
MODEL_KEY="${MODEL_KEY:-qwen14b}"
MODEL_SIZE_LABEL="${MODEL_SIZE_LABEL:-14B}"
TP_SIZES="${TP_SIZES:-2,4,8}"
PORT_BASE="${PORT_BASE:-8030}"
START_SERVERS="${START_SERVERS:-1}"
SERVER_WAIT_SEC="${SERVER_WAIT_SEC:-90}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark/results/model_parallel/tp_matrix}"

mkdir -p "$OUTPUT_DIR"
IFS=',' read -ra TP_VALUES <<< "$TP_SIZES"

idx=0
for tp in "${TP_VALUES[@]}"; do
  port=$((PORT_BASE + idx))
  gpu_list="$(python - "$tp" <<'PY'
import sys
n = int(sys.argv[1])
print(",".join(str(i) for i in range(n)))
PY
)"
  echo "=== TP$tp on GPUs $gpu_list port $port ==="
  if [[ "$START_SERVERS" == "1" ]]; then
    MODEL_PATH="$MODEL_PATH" MODEL_NAME="$MODEL_NAME" MODEL_KEY="$MODEL_KEY" MODEL_SIZE_LABEL="$MODEL_SIZE_LABEL" \
    TP_SIZE="$tp" GPU_LIST="$gpu_list" PORT="$port" \
      bash deployment/start_vllm_tp.sh || true
    sleep "$SERVER_WAIT_SEC"
  fi

  MODEL_NAME="$MODEL_NAME" MODEL_KEY="$MODEL_KEY" MODEL_SIZE_LABEL="$MODEL_SIZE_LABEL" \
  TP_SIZE="$tp" GPU_LIST="$gpu_list" PORT="$port" \
  BASE_URL="http://127.0.0.1:${port}/v1" RUN_NAME="${MODEL_KEY}_tp${tp}_matrix" OUTPUT_DIR="$OUTPUT_DIR" \
    bash deployment/run_tp_single_task.sh || true

  if [[ "$START_SERVERS" == "1" ]]; then
    PORTS="$port" bash deployment/stop_vllm_ports.sh || true
  fi
  idx=$((idx + 1))
done

python scripts/collect_model_parallel_results.py
python scripts/compare_tp_dp.py
python scripts/generate_model_parallel_report.py
