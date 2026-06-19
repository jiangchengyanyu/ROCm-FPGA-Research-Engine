#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

HYBRID_MODE="${HYBRID_MODE:-tp2_dp4}"
MODEL_PATH="${MODEL_PATH:-${LARGE_MODEL_PATH:-}}"
MODEL_NAME="${MODEL_NAME:-${LARGE_MODEL_NAME:-}}"
MODEL_KEY="${MODEL_KEY:-qwen_large}"
MODEL_SIZE_LABEL="${MODEL_SIZE_LABEL:-large_qwen}"
START_SERVERS="${START_SERVERS:-1}"
SERVER_WAIT_SEC="${SERVER_WAIT_SEC:-90}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark/results/model_parallel/hybrid_tp_dp/${HYBRID_MODE}}"
INPUT="${INPUT:-data/benchmark/fpga_hls_tasks.jsonl}"

if [[ -z "$MODEL_PATH" || -z "$MODEL_NAME" ]]; then
  echo "Set LARGE_MODEL_PATH and LARGE_MODEL_NAME, or MODEL_PATH and MODEL_NAME, before hybrid large-model runs." >&2
  exit 2
fi

case "$HYBRID_MODE" in
  tp2_dp4)
    TP_SIZE=2
    DP_GROUPS=4
    PORTS=(8070 8071 8072 8073)
    GPU_LISTS=("0,1" "2,3" "4,5" "6,7")
    ;;
  tp4_dp2)
    TP_SIZE=4
    DP_GROUPS=2
    PORTS=(8080 8081)
    GPU_LISTS=("0,1,2,3" "4,5,6,7")
    ;;
  *)
    echo "Unsupported HYBRID_MODE=$HYBRID_MODE. Use tp2_dp4 or tp4_dp2." >&2
    exit 2
    ;;
esac

mkdir -p "$OUTPUT_DIR"

if [[ "$START_SERVERS" == "1" ]]; then
  for idx in "${!PORTS[@]}"; do
    port="${PORTS[$idx]}"
    gpu_list="${GPU_LISTS[$idx]}"
    echo "Starting hybrid group $idx TP$TP_SIZE GPUs $gpu_list port $port"
    MODEL_PATH="$MODEL_PATH" MODEL_NAME="$MODEL_NAME" MODEL_KEY="$MODEL_KEY" MODEL_SIZE_LABEL="$MODEL_SIZE_LABEL" \
    TP_SIZE="$TP_SIZE" GPU_LIST="$gpu_list" PORT="$port" OUTPUT_DIR="benchmark/results/model_parallel" \
      bash deployment/start_vllm_tp.sh || true
  done
  sleep "$SERVER_WAIT_SEC"
fi

start_port="${PORTS[0]}"
python scripts/run_8gpu_benchmark.py \
  --input "$INPUT" \
  --base-config configs/rocm_platform.yaml \
  --output-dir "$OUTPUT_DIR/task_shards" \
  --workers "$DP_GROUPS" \
  --start-port "$start_port" \
  --model-name "$MODEL_NAME" || true

for idx in "${!PORTS[@]}"; do
  port="${PORTS[$idx]}"
  gpu_list="${GPU_LISTS[$idx]}"
  python scripts/benchmark_tp_parallel.py \
    --base-url "http://127.0.0.1:${port}/v1" \
    --model "$MODEL_NAME" \
    --model-key "$MODEL_KEY" \
    --model-size-label "$MODEL_SIZE_LABEL" \
    --platform rocm_remote \
    --backend vllm_rocm_tp \
    --mode hybrid_tp_dp \
    --tp-size "$TP_SIZE" \
    --dp-groups "$DP_GROUPS" \
    --gpu-list "$gpu_list" \
    --prompt-type "${PROMPT_TYPE:-code_generation}" \
    --max-tokens "${MAX_TOKENS:-256}" \
    --num-requests "${NUM_REQUESTS:-2}" \
    --concurrency "${CONCURRENCY:-1}" \
    --output-dir "$OUTPUT_DIR" \
    --run-name "${MODEL_KEY}_${HYBRID_MODE}_group${idx}" || true
done

if [[ "$START_SERVERS" == "1" ]]; then
  port_csv="$(IFS=','; echo "${PORTS[*]}")"
  PORTS="$port_csv" bash deployment/stop_vllm_ports.sh || true
fi

python scripts/collect_model_parallel_results.py
python scripts/compare_tp_dp.py
python scripts/generate_model_parallel_report.py
