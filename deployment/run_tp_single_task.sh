#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_NAME="${MODEL_NAME:-${MODEL_14B_NAME:-Qwen2.5-14B-Instruct}}"
MODEL_KEY="${MODEL_KEY:-qwen14b}"
MODEL_SIZE_LABEL="${MODEL_SIZE_LABEL:-14B}"
PORT="${PORT:-8028}"
TP_SIZE="${TP_SIZE:-8}"
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"
BASE_URL="${BASE_URL:-http://127.0.0.1:${PORT}/v1}"
RUN_NAME="${RUN_NAME:-${MODEL_KEY}_tp${TP_SIZE}_single_task}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark/results/model_parallel/tp_single_task}"

python scripts/benchmark_tp_parallel.py \
  --base-url "$BASE_URL" \
  --model "$MODEL_NAME" \
  --model-key "$MODEL_KEY" \
  --model-size-label "$MODEL_SIZE_LABEL" \
  --platform rocm_remote \
  --backend vllm_rocm_tp \
  --mode "${MODE:-tensor_parallel}" \
  --tp-size "$TP_SIZE" \
  --gpu-list "$GPU_LIST" \
  --prompt-type "${PROMPT_TYPE:-code_generation}" \
  --max-tokens "${MAX_TOKENS:-256}" \
  --num-requests "${NUM_REQUESTS:-4}" \
  --concurrency "${CONCURRENCY:-1}" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  --timeout "${TIMEOUT:-300}"
