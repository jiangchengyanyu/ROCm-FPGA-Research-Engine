#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

BASE_OUT_DIR="${BASE_OUT_DIR:-benchmark/results/platform_compare/rocm_8gpu_scaling}"
MODEL_PATH="${MODEL_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-14B-Instruct}"
START_PORT="${START_PORT:-8000}"
SCALING_WORKERS="${SCALING_WORKERS:-1,2,4,8}"
START_SERVERS="${START_SERVERS:-1}"
INPUT="${INPUT:-data/benchmark/fpga_hls_tasks.jsonl}"

# ROCm multi-GPU binding note:
# For each isolated vLLM service use ROCR_VISIBLE_DEVICES=$i HIP_VISIBLE_DEVICES=0.
# Do not use HIP_VISIBLE_DEVICES=$i after ROCR remapping.

mkdir -p "$BASE_OUT_DIR"

IFS=',' read -ra WORKER_VALUES <<< "$SCALING_WORKERS"

for workers in "${WORKER_VALUES[@]}"; do
  out_dir="$BASE_OUT_DIR/${workers}gpu"
  mkdir -p "$out_dir"
  if [[ "$START_SERVERS" == "1" ]]; then
    GPUS="$workers" \
    START_PORT="$START_PORT" \
    MODEL_PATH="$MODEL_PATH" \
    MODEL_NAME="$MODEL_NAME" \
    LOG_DIR="$out_dir/logs" \
    PID_FILE="$out_dir/vllm_pids.txt" \
      bash deployment/start_vllm_8gpu.sh
    sleep "${SERVER_WAIT_SEC:-60}"
  fi

  python scripts/run_8gpu_benchmark.py \
    --input "$INPUT" \
    --base-config configs/rocm_platform.yaml \
    --output-dir "$out_dir" \
    --workers "$workers" \
    --start-port "$START_PORT" \
    --model-name "$MODEL_NAME"

  if [[ "$START_SERVERS" == "1" ]]; then
    PID_FILE="$out_dir/vllm_pids.txt" bash deployment/stop_vllm_8gpu.sh
  fi
done

python scripts/compare_rocm_h100.py
python scripts/plot_platform_results.py
