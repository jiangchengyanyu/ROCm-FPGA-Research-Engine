#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPUS="${GPUS:-8}"
START_PORT="${START_PORT:-8000}"
MODEL_PATH="${MODEL_PATH:-/app/agent/models/Qwen2.5-14B-Instruct}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-14B-Instruct}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
DTYPE="${DTYPE:-float16}"
VLLM_SPEED_PROFILE="${VLLM_SPEED_PROFILE:-baseline}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
LOG_DIR="${LOG_DIR:-benchmark/results/8gpu_parallel/logs}"
PID_FILE="${PID_FILE:-benchmark/results/8gpu_parallel/vllm_pids.txt}"

mkdir -p "$LOG_DIR" "$(dirname "$PID_FILE")"
: > "$PID_FILE"

echo "Starting $GPUS vLLM services from port $START_PORT"
echo "MODEL_PATH=$MODEL_PATH"
echo "VLLM_SPEED_PROFILE=$VLLM_SPEED_PROFILE"

for gpu in $(seq 0 $((GPUS - 1))); do
  port=$((START_PORT + gpu))
  log_file="$LOG_DIR/vllm_gpu${gpu}.log"
  meta_file="$LOG_DIR/vllm_gpu${gpu}_startup.json"
  vllm_args=(
    --model "$MODEL_PATH"
    --served-model-name "$MODEL_NAME"
    --host 0.0.0.0
    --port "$port"
    --dtype "$DTYPE"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  )

  case "$VLLM_SPEED_PROFILE" in
    baseline)
      ;;
    prefix|prefix_cache)
      vllm_args+=(--enable-prefix-caching --disable-log-requests)
      ;;
    prefill|prefix_prefill|throughput)
      vllm_args+=(--enable-prefix-caching --enable-chunked-prefill --disable-log-requests)
      vllm_args+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}")
      ;;
    long_context)
      vllm_args+=(--enable-prefix-caching --enable-chunked-prefill --disable-log-requests)
      vllm_args+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-16384}")
      ;;
    fp8_kv|kv_fp8)
      vllm_args+=(--enable-prefix-caching --enable-chunked-prefill --disable-log-requests)
      vllm_args+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}")
      vllm_args+=(--kv-cache-dtype "${KV_CACHE_DTYPE:-fp8}")
      ;;
    *)
      echo "Unknown VLLM_SPEED_PROFILE=$VLLM_SPEED_PROFILE; using EXTRA_VLLM_ARGS only." >&2
      ;;
  esac

  if [[ -n "$EXTRA_VLLM_ARGS" ]]; then
    # shellcheck disable=SC2206
    extra_args=( $EXTRA_VLLM_ARGS )
    vllm_args+=("${extra_args[@]}")
  fi

  python - "$meta_file" "$gpu" "$port" "$MODEL_NAME" "$MODEL_PATH" "$VLLM_SPEED_PROFILE" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$DTYPE" "$GPU_MEMORY_UTILIZATION" "${vllm_args[@]}" <<'PY'
import json
import sys
from pathlib import Path

path, gpu, port, model_name, model_path, speed_profile, max_model_len, max_num_seqs, dtype, gpu_memory_utilization = sys.argv[1:11]
payload = {
    "schema": "vllm_8gpu_worker_startup_v1",
    "gpu": int(gpu),
    "port": int(port),
    "model_name": model_name,
    "model_path": model_path,
    "speed_profile": speed_profile,
    "max_model_len": int(max_model_len),
    "max_num_seqs": int(max_num_seqs),
    "dtype": dtype,
    "gpu_memory_utilization": float(gpu_memory_utilization),
    "rocr_visible_devices": gpu,
    "hip_visible_devices": "0",
    "resolved_vllm_args": sys.argv[11:],
}
Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY

  printf 'GPU %s resolved vLLM args:' "$gpu"
  printf ' %q' "${vllm_args[@]}"
  printf '\n'

  echo "Starting GPU $gpu on port $port, log=$log_file"
  (
    # After ROCR remaps one physical GPU into the process, HIP should see it as device 0.
    export ROCR_VISIBLE_DEVICES="$gpu"
    export HIP_VISIBLE_DEVICES="0"
    exec python -m vllm.entrypoints.openai.api_server "${vllm_args[@]}"
  ) > "$log_file" 2>&1 &
  echo "$gpu $port $!" >> "$PID_FILE"
done

echo "PIDs written to $PID_FILE"
echo "Use deployment/stop_vllm_8gpu.sh to stop these services."
