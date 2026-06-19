#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p benchmark/results/model_parallel

python scripts/print_model_parallel_plan.py

echo "=== P0.0 14B single-GPU baseline endpoint ==="
MODEL_PATH="${MODEL_14B_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}" \
MODEL_NAME="${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}" \
MODEL_KEY="qwen14b" MODEL_SIZE_LABEL="14B" \
TP_SIZE="1" GPU_LIST="0" PORT="${PORT_14B_SINGLE:-8020}" \
  bash deployment/start_vllm_tp.sh || true
sleep "${SERVER_WAIT_SEC_SINGLE:-60}"

MODEL_NAME="${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}" \
MODEL_KEY="qwen14b" MODEL_SIZE_LABEL="14B" MODE="single_gpu" \
TP_SIZE="1" GPU_LIST="0" PORT="${PORT_14B_SINGLE:-8020}" \
RUN_NAME="qwen14b_single_gpu_baseline" \
  bash deployment/run_tp_single_task.sh || true
PORTS="${PORT_14B_SINGLE:-8020}" bash deployment/stop_vllm_ports.sh || true

echo "=== P0.1 14B TP8 single-task smoke ==="
MODEL_PATH="${MODEL_14B_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}" \
MODEL_NAME="${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}" \
MODEL_KEY="qwen14b" MODEL_SIZE_LABEL="14B" \
TP_SIZE="${TP_SIZE_14B:-8}" GPU_LIST="${GPU_LIST_14B:-0,1,2,3,4,5,6,7}" PORT="${PORT_14B_TP8:-8028}" \
  bash deployment/start_vllm_tp.sh || true
sleep "${SERVER_WAIT_SEC:-90}"

MODEL_NAME="${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}" \
MODEL_KEY="qwen14b" MODEL_SIZE_LABEL="14B" \
TP_SIZE="${TP_SIZE_14B:-8}" GPU_LIST="${GPU_LIST_14B:-0,1,2,3,4,5,6,7}" PORT="${PORT_14B_TP8:-8028}" \
RUN_NAME="qwen14b_tp8_suite_smoke" \
  bash deployment/run_tp_single_task.sh || true
PORTS="${PORT_14B_TP8:-8028}" bash deployment/stop_vllm_ports.sh || true

echo "=== P1 14B TP2/TP4/TP8 sweep ==="
MODEL_PATH="${MODEL_14B_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}" \
MODEL_NAME="${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}" \
MODEL_KEY="qwen14b" MODEL_SIZE_LABEL="14B" \
TP_SIZES="${TP_SIZES_14B:-2,4,8}" PORT_BASE="${PORT_BASE_14B:-8030}" \
  bash deployment/run_tp_matrix.sh || true

if [[ -n "${LARGE_MODEL_PATH:-}" && -n "${LARGE_MODEL_NAME:-}" ]]; then
  echo "=== P0 larger Qwen single-GPU feasibility ==="
  MODEL_PATH="$LARGE_MODEL_PATH" MODEL_NAME="$LARGE_MODEL_NAME" \
  MODEL_KEY="${LARGE_MODEL_FAMILY:-qwen_large}" MODEL_SIZE_LABEL="large_qwen" \
  TP_SIZE="1" GPU_LIST="0" PORT="${PORT_LARGE_SINGLE:-8050}" \
    bash deployment/start_vllm_tp.sh || true
  sleep "${SERVER_WAIT_SEC_SINGLE:-60}"

  MODEL_NAME="$LARGE_MODEL_NAME" \
  MODEL_KEY="${LARGE_MODEL_FAMILY:-qwen_large}" MODEL_SIZE_LABEL="large_qwen" MODE="single_gpu" \
  TP_SIZE="1" GPU_LIST="0" PORT="${PORT_LARGE_SINGLE:-8050}" \
  RUN_NAME="${LARGE_MODEL_FAMILY:-qwen_large}_single_gpu_feasibility" \
    bash deployment/run_tp_single_task.sh || true
  PORTS="${PORT_LARGE_SINGLE:-8050}" bash deployment/stop_vllm_ports.sh || true

  echo "=== P0 larger Qwen TP4/TP8 feasibility ==="
  MODEL_PATH="$LARGE_MODEL_PATH" MODEL_NAME="$LARGE_MODEL_NAME" \
  MODEL_KEY="${LARGE_MODEL_FAMILY:-qwen_large}" MODEL_SIZE_LABEL="large_qwen" \
  TP_SIZES="${TP_SIZES_LARGE:-4,8}" PORT_BASE="${PORT_BASE_LARGE:-8060}" \
    bash deployment/run_tp_matrix.sh || true

  echo "=== P1 larger Qwen hybrid TP2-DP4 ==="
  HYBRID_MODE=tp2_dp4 MODEL_PATH="$LARGE_MODEL_PATH" MODEL_NAME="$LARGE_MODEL_NAME" \
  MODEL_KEY="${LARGE_MODEL_FAMILY:-qwen_large}" MODEL_SIZE_LABEL="large_qwen" \
    bash deployment/run_hybrid_tp_dp_benchmark.sh || true

  echo "=== P1 larger Qwen hybrid TP4-DP2 ==="
  HYBRID_MODE=tp4_dp2 MODEL_PATH="$LARGE_MODEL_PATH" MODEL_NAME="$LARGE_MODEL_NAME" \
  MODEL_KEY="${LARGE_MODEL_FAMILY:-qwen_large}" MODEL_SIZE_LABEL="large_qwen" \
    bash deployment/run_hybrid_tp_dp_benchmark.sh || true
else
  echo "LARGE_MODEL_PATH/LARGE_MODEL_NAME not set. Skipping large-model suite; collect script will mark missing evidence."
fi

python scripts/collect_model_parallel_results.py
python scripts/compare_tp_dp.py
python scripts/generate_model_parallel_report.py
python scripts/collect_rocm_results.py
